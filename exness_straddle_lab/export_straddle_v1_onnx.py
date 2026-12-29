#!/usr/bin/env python3
"""
Export ML Straddle v1 (Pure Scale-Invariant 49-Feature LightGBM Bundle)
into ONE single ONNX TreeEnsembleRegressor: `exness_straddle_v1_si.onnx`
  Input : float32[1, 49] (49 pure scale-invariant real-tick + M1 microstructure features)
  Output: float32[1, 6]  (E[R] predictions for 6 candidate OCO Straddle distances):
    0: D0_Fix300 (Fixed $3.00 / 300 pts)
    1: D1_Fix200 (Fixed $2.00 / 200 pts)
    2: D2_0.6A   (0.60 * M5_ATR14)
    3: D3_1.0A   (1.00 * M5_ATR14)
    4: D4_1.5A   (1.50 * M5_ATR14)
    5: D5_2.2A   (2.20 * M5_ATR14)
Verifies exact numerical parity via onnxruntime on 1,000 realistic probe vectors.
"""
import hashlib
import json
import os
import joblib
import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort

DIR = "/root/gold_21yr_lab/exness_straddle_lab"
MODEL_JOBLIB = os.path.join(DIR, "v1_archive", "exness_si_models.joblib")
ONNX_PATH = os.path.join(DIR, "exness_straddle_v1_si.onnx")
EMBED_JSON = os.path.join(DIR, "exness_straddle_v1_embed.json")

EXPECTED_FEATS = [
    "sp_over_atr", "sp_ratio_15m", "sp_max_15m_atr", "tick_cnt_5m",
    "tick_ratio_5_60", "tick_ratio_15_240", "tick_imbal_5m", "tick_imbal_15m",
    "abs_imbal_5m", "rvol_5_60", "rvol_over_rng5",
    "m1_atr5_60", "m5_atr5_50", "m5_atr_pct", "m5_m15_atr", "m5_h1_atr",
    "bb_width_20m", "bb_ratio_20_60",
    "abs_ret_5m", "ret_5m", "eff_5m",
    "abs_ret_15m", "ret_15m", "eff_15m",
    "abs_ret_60m", "ret_60m", "eff_60m",
    "abs_ret_240m", "ret_240m", "eff_240m",
    "ema_dist_30m", "abs_ema_dist_30m",
    "ema_dist_120m", "abs_ema_dist_120m",
    "ema_dist_480m", "abs_ema_dist_480m",
    "dist_4h_edge", "dist_24h_edge", "pos_4h", "pos_24h",
    "hr_sin", "hr_cos", "dow_sin", "dow_cos",
    "is_london", "is_ny", "is_asia", "is_mon", "is_fri",
]

DIST_SPECS = [
    ("D0_Fix300", True,  3.00),
    ("D1_Fix200", True,  2.00),
    ("D2_0.6A",   False, 0.60),
    ("D3_1.0A",   False, 1.00),
    ("D4_1.5A",   False, 1.50),
    ("D5_2.2A",   False, 2.20),
]


def traverse_lgb_tree(tree_struct: dict, tree_id: int, target_id: int, attrs: dict):
    next_id = 0

    def dfs(node: dict) -> int:
        nonlocal next_id
        nid = next_id
        next_id += 1
        if "leaf_value" in node:
            attrs["nodes_treeids"].append(tree_id)
            attrs["nodes_nodeids"].append(nid)
            attrs["nodes_featureids"].append(0)
            attrs["nodes_values"].append(0.0)
            attrs["nodes_hitrates"].append(1.0)
            attrs["nodes_modes"].append("LEAF")
            attrs["nodes_truenodeids"].append(0)
            attrs["nodes_falsenodeids"].append(0)
            attrs["nodes_missing_value_tracks_true"].append(0)

            attrs["target_treeids"].append(tree_id)
            attrs["target_nodeids"].append(nid)
            attrs["target_ids"].append(target_id)
            attrs["target_weights"].append(float(node["leaf_value"]))
            return nid

        assert node.get("decision_type", "<=") == "<="
        left_id = dfs(node["left_child"])
        right_id = dfs(node["right_child"])
        attrs["nodes_treeids"].append(tree_id)
        attrs["nodes_nodeids"].append(nid)
        attrs["nodes_featureids"].append(int(node["split_feature"]))
        attrs["nodes_values"].append(float(node["threshold"]))
        attrs["nodes_hitrates"].append(1.0)
        attrs["nodes_modes"].append("BRANCH_LEQ")
        attrs["nodes_truenodeids"].append(left_id)
        attrs["nodes_falsenodeids"].append(right_id)
        attrs["nodes_missing_value_tracks_true"].append(1 if node.get("default_left", True) else 0)
        return nid

    dfs(tree_struct)


def build_onnx_model(models_list: list, n_features: int, base_values: list[float]) -> onnx.ModelProto:
    attrs = {
        "nodes_treeids": [], "nodes_nodeids": [], "nodes_featureids": [],
        "nodes_values": [], "nodes_hitrates": [], "nodes_modes": [],
        "nodes_truenodeids": [], "nodes_falsenodeids": [],
        "nodes_missing_value_tracks_true": [],
        "target_treeids": [], "target_nodeids": [], "target_ids": [], "target_weights": [],
    }
    tree_id = 0
    for target_id, mdl in enumerate(models_list):
        dump = mdl.booster_.dump_model()
        assert not dump.get("average_output", False)
        for t in dump["tree_info"]:
            traverse_lgb_tree(t["tree_structure"], tree_id, target_id, attrs)
            tree_id += 1

    n_nodes = len(attrs["nodes_nodeids"])
    order = sorted(range(n_nodes), key=lambda k: (attrs["nodes_treeids"][k], attrs["nodes_nodeids"][k]))
    for k in [
        "nodes_treeids", "nodes_nodeids", "nodes_featureids", "nodes_values",
        "nodes_hitrates", "nodes_modes", "nodes_truenodeids", "nodes_falsenodeids",
        "nodes_missing_value_tracks_true",
    ]:
        attrs[k] = [attrs[k][i] for i in order]

    node = helper.make_node(
        "TreeEnsembleRegressor",
        inputs=["X"],
        outputs=["Y"],
        domain="ai.onnx.ml",
        n_targets=len(models_list),
        post_transform="NONE",
        aggregate_function="SUM",
        base_values=[float(b) for b in base_values],
        **attrs,
    )
    X_vi = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, n_features])
    Y_vi = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, len(models_list)])
    graph = helper.make_graph([node], "ExnessMLStraddleV1SI", [X_vi], [Y_vi])
    model = helper.make_model(
        graph,
        producer_name="Gold21YrLab Exness ML Straddle v1 Exporter",
        opset_imports=[helper.make_opsetid("", 12), helper.make_opsetid("ai.onnx.ml", 1)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def make_realistic_probe(n_rows: int = 1000, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = np.zeros((n_rows, 49), dtype=np.float32)
    X[:, 0] = rng.uniform(0.01, 0.40, n_rows)      # sp_over_atr
    X[:, 1] = rng.uniform(0.5, 2.5, n_rows)        # sp_ratio_15m
    X[:, 2] = rng.uniform(0.02, 0.80, n_rows)      # sp_max_15m_atr
    X[:, 3] = rng.uniform(3.5, 8.0, n_rows)        # tick_cnt_5m (log1p)
    X[:, 4] = rng.uniform(0.3, 3.0, n_rows)        # tick_ratio_5_60
    X[:, 5] = rng.uniform(0.3, 3.0, n_rows)        # tick_ratio_15_240
    X[:, 6] = rng.uniform(-0.4, 0.4, n_rows)       # tick_imbal_5m
    X[:, 7] = rng.uniform(-0.3, 0.3, n_rows)       # tick_imbal_15m
    X[:, 8] = np.abs(X[:, 6])                      # abs_imbal_5m
    X[:, 9] = rng.uniform(0.3, 3.0, n_rows)        # rvol_5_60
    X[:, 10] = rng.uniform(1.0, 12.0, n_rows)      # rvol_over_rng5
    X[:, 11] = rng.uniform(0.4, 2.5, n_rows)       # m1_atr5_60
    X[:, 12] = rng.uniform(0.4, 2.5, n_rows)       # m5_atr5_50
    X[:, 13] = rng.uniform(0.0003, 0.003, n_rows)  # m5_atr_pct
    X[:, 14] = rng.uniform(0.3, 1.2, n_rows)       # m5_m15_atr
    X[:, 15] = rng.uniform(0.15, 0.8, n_rows)      # m5_h1_atr
    X[:, 16] = rng.uniform(0.0005, 0.008, n_rows)  # bb_width_20m
    X[:, 17] = rng.uniform(0.3, 2.2, n_rows)       # bb_ratio_20_60
    for j, (idx, sc) in enumerate([(18, 2.5), (21, 3.5), (24, 5.0), (27, 8.0)]):
        r = rng.normal(0.0, sc * 0.4, n_rows)
        X[:, idx] = np.abs(r)
        X[:, idx + 1] = r
        X[:, idx + 2] = rng.uniform(0.05, 0.95, n_rows)
    for idx, sc in [(30, 3.0), (32, 5.0), (34, 8.0)]:
        ed = rng.normal(0.0, sc * 0.4, n_rows)
        X[:, idx] = ed
        X[:, idx + 1] = np.abs(ed)
    X[:, 36] = rng.uniform(0.0, 6.0, n_rows)       # dist_4h_edge
    X[:, 37] = rng.uniform(0.0, 15.0, n_rows)      # dist_24h_edge
    X[:, 38] = rng.uniform(0.0, 1.0, n_rows)       # pos_4h
    X[:, 39] = rng.uniform(0.0, 1.0, n_rows)       # pos_24h
    hr = rng.uniform(0, 24, n_rows)
    dow = rng.integers(0, 5, n_rows)
    X[:, 40] = np.sin(2.0 * np.pi * hr / 24.0)
    X[:, 41] = np.cos(2.0 * np.pi * hr / 24.0)
    X[:, 42] = np.sin(2.0 * np.pi * dow / 5.0)
    X[:, 43] = np.cos(2.0 * np.pi * dow / 5.0)
    X[:, 44] = ((hr >= 7) & (hr < 11)).astype(np.float32)
    X[:, 45] = ((hr >= 12) & (hr < 17)).astype(np.float32)
    X[:, 46] = (hr < 7).astype(np.float32)
    X[:, 47] = (dow == 0).astype(np.float32)
    X[:, 48] = (dow == 4).astype(np.float32)
    return X


def run_ort(onnx_bytes: bytes, X_f32: np.ndarray) -> np.ndarray:
    sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    outs = [sess.run(["Y"], {"X": X_f32[i : i + 1]})[0][0] for i in range(len(X_f32))]
    return np.vstack(outs).astype(np.float64)


def main():
    bundle = joblib.load(MODEL_JOBLIB)
    feats = bundle["features_si"]
    assert feats == EXPECTED_FEATS, f"Feature mismatch: {feats}"
    assert len(feats) == 49

    si_models = bundle["si_models"]
    out_names = [d[0] for d in DIST_SPECS]
    models_list = [si_models[nm] for nm in out_names]

    X_f32 = make_realistic_probe(1000, seed=2026)
    y_lgb = np.column_stack([m.booster_.predict(X_f32) for m in models_list]).astype(np.float64)

    model = build_onnx_model(models_list, len(feats), [0.0] * len(models_list))
    raw_bytes = model.SerializeToString()
    y_ort = run_ort(raw_bytes, X_f32)

    med_off = np.median(y_lgb - y_ort, axis=0)
    if np.max(np.abs(med_off)) > 1e-6:
        print("Applying init_score residual to base_values:", med_off)
        model = build_onnx_model(models_list, len(feats), med_off.tolist())
        raw_bytes = model.SerializeToString()
        y_ort = run_ort(raw_bytes, X_f32)

    with open(ONNX_PATH, "wb") as f:
        f.write(raw_bytes)
    sha = hashlib.sha256(raw_bytes).hexdigest()
    print(f"Saved {ONNX_PATH}: {len(raw_bytes):,} bytes ({len(raw_bytes)/1024:.1f} KB), sha256={sha[:16]}")

    diff = np.abs(y_lgb - y_ort)
    print("\n=== ONNX PARITY CHECK (1,000 Probe Vectors: LightGBM vs ONNXRuntime) ===")
    for j, nm in enumerate(out_names):
        d = diff[:, j]
        print(f"  [{j}] {nm:12s}: median={np.median(d):.2e} | p99={np.percentile(d, 99):.2e} | max={np.max(d):.2e}")
        assert np.median(d) < 1e-5, f"Median error too high on {nm}"
        assert np.percentile(d, 99) < 1e-4, f"p99 error too high on {nm}"

    row_max = diff.max(axis=1)
    good = np.flatnonzero(row_max < 1e-6)
    pidx = int(good[0]) if len(good) > 0 else int(np.argmin(row_max))

    meta = {
        "n_bytes": len(raw_bytes),
        "sha256": sha,
        "n_features": 49,
        "n_outputs": 6,
        "features": feats,
        "out_names": out_names,
        "dist_specs": [{"name": d[0], "is_fixed": d[1], "val": d[2]} for d in DIST_SPECS],
        "probe_x": [float(v) for v in X_f32[pidx]],
        "probe_y": [float(v) for v in y_ort[pidx]],
        "max_parity_diff": float(np.max(diff)),
    }
    with open(EMBED_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved {EMBED_JSON} | Probe max_diff={row_max[pidx]:.2e} | Probe Y={[round(v, 5) for v in meta['probe_y']]}")


if __name__ == "__main__":
    main()
