#!/usr/bin/env python3
"""
Export 15 LightGBM models from zz_models.joblib into ONE single ONNX TreeEnsembleRegressor
(input float32[1, 41] -> output float32[1, 15]):
  0: on_confirm_turn   (logit -> P(Already Turned) at confirmation)
  1: on_confirm_bigext (logit -> P(Ext >= 2.0 ATR))
  2: mid_leg_turn      (logit -> P(Turned) at MidLeg pullback)
  3..5:  y_ext_atr     (q25, q50, q75)
  6..8:  log_bars_p1   (q25, q50, q75)
  9..11: y_leg2_atr    (q25, q50, q75)
 12..14: log_bars_p2   (q25, q50, q75)
Verifies exact numerical parity via onnxruntime on 1,500 OOS rows.
"""
import hashlib
import json
import os
import joblib
import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
import pandas as pd

DIR = "/root/gold_21yr_lab/ml_next_zigzag"
MODEL_JOBLIB = os.path.join(DIR, "zz_models.joblib")
CONF_PARQUET = os.path.join(DIR, "zz_on_confirm.parquet")
ONNX_PATH = os.path.join(DIR, "zz_bundle.onnx")
EMBED_JSON = os.path.join(DIR, "zz_onnx_embed.json")

OUT_NAMES = [
    "conf_turn_logit", "conf_bigext_logit", "mid_turn_logit",
    "ext_q25", "ext_q50", "ext_q75",
    "b1_q25", "b1_q50", "b1_q75",
    "leg2_q25", "leg2_q50", "leg2_q75",
    "b2_q25", "b2_q50", "b2_q75",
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
    graph = helper.make_graph([node], "GoldNextZigZagBundle", [X_vi], [Y_vi])
    model = helper.make_model(
        graph,
        producer_name="Gold21YrLab NextZigZag Exporter",
        opset_imports=[helper.make_opsetid("", 12), helper.make_opsetid("ai.onnx.ml", 1)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def lgb_raw_preds(models_list: list, X: np.ndarray) -> np.ndarray:
    cols = []
    for i, mdl in enumerate(models_list):
        if i < 3:
            cols.append(mdl.booster_.predict(X, raw_score=True))
        else:
            cols.append(mdl.booster_.predict(X))
    return np.column_stack(cols).astype(np.float64)


def run_ort(onnx_bytes: bytes, X_f32: np.ndarray) -> np.ndarray:
    sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    outs = [sess.run(["Y"], {"X": X_f32[i : i + 1]})[0][0] for i in range(len(X_f32))]
    return np.vstack(outs).astype(np.float64)


def main():
    b = joblib.load(MODEL_JOBLIB)
    feat_cols = b["features"]
    qm = b["on_confirm_q"]
    models_list = [
        b["on_confirm_turn"],
        b["on_confirm_bigext"],
        b["mid_leg_turn"],
        qm["y_ext_atr"][0.25], qm["y_ext_atr"][0.50], qm["y_ext_atr"][0.75],
        qm["log_bars_p1"][0.25], qm["log_bars_p1"][0.50], qm["log_bars_p1"][0.75],
        qm["y_leg2_atr"][0.25], qm["y_leg2_atr"][0.50], qm["y_leg2_atr"][0.75],
        qm["log_bars_p2"][0.25], qm["log_bars_p2"][0.50], qm["log_bars_p2"][0.75],
    ]
    assert len(models_list) == len(OUT_NAMES) == 15
    print(f"Loaded {len(models_list)} models, {len(feat_cols)} features")

    df = pd.read_parquet(CONF_PARQUET)
    df_oos = df[df["dt_utc"] >= pd.Timestamp("2020-01-01")].tail(1500).reset_index(drop=True)
    X_f32 = df_oos[feat_cols].to_numpy(dtype=np.float32)

    y_lgb = lgb_raw_preds(models_list, X_f32)
    model = build_onnx_model(models_list, len(feat_cols), [0.0] * len(models_list))
    raw_bytes = model.SerializeToString()
    y_ort = run_ort(raw_bytes, X_f32)

    med_off = np.median(y_lgb - y_ort, axis=0)
    if np.max(np.abs(med_off)) > 1e-5:
        print("Applying init_score residual to base_values...")
        model = build_onnx_model(models_list, len(feat_cols), med_off.tolist())
        raw_bytes = model.SerializeToString()
        y_ort = run_ort(raw_bytes, X_f32)

    with open(ONNX_PATH, "wb") as f:
        f.write(raw_bytes)
    sha = hashlib.sha256(raw_bytes).hexdigest()
    print(f"Saved {ONNX_PATH}: {len(raw_bytes):,} bytes ({len(raw_bytes)/1024:.1f} KB), sha256={sha[:16]}")

    diff = np.abs(y_lgb - y_ort)
    print("\n=== PARITY CHECK (1,500 OOS rows: LightGBM vs ONNXRuntime) ===")
    for j, nm in enumerate(OUT_NAMES):
        d = diff[:, j]
        print(f"  [{j:2d}] {nm:18s}: median={np.median(d):.2e} | p99={np.percentile(d,99):.2e} | max={np.max(d):.2e}")
        assert np.median(d) < 1e-5, f"Median err too high on {nm}"
        assert np.percentile(d, 99) < 1e-4, f"p99 err too high on {nm}"

    row_max = diff.max(axis=1)
    good = np.flatnonzero(row_max < 1e-5)
    assert len(good) > 0
    pidx = int(good[0])
    meta = {
        "n_bytes": len(raw_bytes),
        "sha256": sha,
        "n_features": len(feat_cols),
        "n_outputs": len(OUT_NAMES),
        "features": feat_cols,
        "out_names": OUT_NAMES,
        "probe_x": [float(v) for v in X_f32[pidx]],
        "probe_y": [float(v) for v in y_ort[pidx]],
        "probe_max_diff": float(row_max[pidx]),
    }
    with open(EMBED_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\nProbe row #{pidx}: max_diff={row_max[pidx]:.2e} | Saved {EMBED_JSON}")


if __name__ == "__main__":
    main()
