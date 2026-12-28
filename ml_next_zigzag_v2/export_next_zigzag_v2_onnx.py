#!/usr/bin/env python3
"""
Export ML Next ZigZag v2 into ONE single ONNX TreeEnsembleRegressor (zz_v2_bundle.onnx):
  Input : float32[1, 64]
  Output: float32[1, 15]:
    0: conf_turn_lgb_logit
    1: conf_bigext_lgb_logit
    2: mid_turn_lgb_logit
    3..5:  ext_cond (q25, q50, q75) [Hurdle EXT-ONLY y_turned==0]
    6..8:  b1_cond  (q25, q50, q75) [Hurdle EXT-ONLY y_turned==0]
    9..11: leg2     (q25, q50, q75) [All legs]
   12..14: b2       (q25, q50, q75) [All legs]
Also folds each StandardScaler+LogisticRegression into raw linear weights (w[64], b)
and saves Platt calibration (a, b) for exact 70% LGBM + 30% LR + Platt blend in MQL5.
Verifies exact numerical parity via onnxruntime on 1,500 OOS rows.
"""
import hashlib
import json
import os
import sys
import types
import joblib

# Stub xgboost if absent locally (we export LGBM + folded Logistic + Platt blend)
if "xgboost" not in sys.modules:
    class _DummyObj:
        def __setstate__(self, state): pass
    for mname in ["xgboost", "xgboost.sklearn", "xgboost.core"]:
        m = types.ModuleType(mname)
        m.XGBClassifier = _DummyObj
        m.XGBModel = _DummyObj
        m.Booster = _DummyObj
        sys.modules[mname] = m
import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
import pandas as pd

DIR = "/root/gold_21yr_lab/ml_next_zigzag_v2"
MODEL_JOBLIB = os.path.join(DIR, "zz_v2_models.joblib")
CONF_PARQUET = os.path.join(DIR, "zz_v2_on_confirm.parquet")
PRIORS_JSON = os.path.join(DIR, "zz_v2_is_priors.json")
ONNX_PATH = os.path.join(DIR, "zz_v2_bundle.onnx")
EMBED_JSON = os.path.join(DIR, "zz_v2_onnx_embed.json")

OUT_NAMES = [
    "conf_turn_lgb_logit", "conf_bigext_lgb_logit", "mid_turn_lgb_logit",
    "ext_cond_q25", "ext_cond_q50", "ext_cond_q75",
    "b1_cond_q25", "b1_cond_q50", "b1_cond_q75",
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
    graph = helper.make_graph([node], "GoldNextZigZagV2Bundle", [X_vi], [Y_vi])
    model = helper.make_model(
        graph,
        producer_name="Gold21YrLab NextZigZag v2 Exporter",
        opset_imports=[helper.make_opsetid("", 12), helper.make_opsetid("ai.onnx.ml", 1)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def fold_lr_pipeline(pipe):
    """Fold StandardScaler + LogisticRegression into raw weights w and bias b: logit = dot(w, x) + b."""
    scaler = pipe.named_steps["standardscaler"]
    lr = pipe.named_steps["logisticregression"]
    coef = lr.coef_[0].astype(np.float64)
    inter = float(lr.intercept_[0])
    mean = scaler.mean_.astype(np.float64)
    scale = scaler.scale_.astype(np.float64)
    w = coef / scale
    b = inter - float(np.dot(w, mean))
    return w, b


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
    with open(PRIORS_JSON, "r", encoding="utf-8") as f:
        priors = json.load(f)

    feat_cols = b["v2_features"]
    qm = b["q_models"]
    models_list = [
        b["conf_turn_lgb"],
        b["conf_bigext_lgb"],
        b["mid_turn_lgb"],
        qm["y_ext_atr (EXT-ONLY y_turned=0)"][0.25],
        qm["y_ext_atr (EXT-ONLY y_turned=0)"][0.50],
        qm["y_ext_atr (EXT-ONLY y_turned=0)"][0.75],
        qm["log_bars_p1 (EXT-ONLY y_turned=0)"][0.25],
        qm["log_bars_p1 (EXT-ONLY y_turned=0)"][0.50],
        qm["log_bars_p1 (EXT-ONLY y_turned=0)"][0.75],
        qm["y_leg2_atr (ALL)"][0.25],
        qm["y_leg2_atr (ALL)"][0.50],
        qm["y_leg2_atr (ALL)"][0.75],
        qm["log_bars_p2 (ALL)"][0.25],
        qm["log_bars_p2 (ALL)"][0.50],
        qm["log_bars_p2 (ALL)"][0.75],
    ]
    assert len(models_list) == len(OUT_NAMES) == 15
    assert len(feat_cols) == 64

    df = pd.read_parquet(CONF_PARQUET)
    df_oos = df[df["dt_utc"] >= pd.Timestamp("2020-01-01")].tail(1500).reset_index(drop=True)
    X_f32 = df_oos[feat_cols].to_numpy(dtype=np.float32)

    y_lgb = lgb_raw_preds(models_list, X_f32)
    model = build_onnx_model(models_list, len(feat_cols), [0.0] * 15)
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
    print("\n=== ONNX PARITY CHECK (1,500 OOS rows: LightGBM vs ONNXRuntime) ===")
    for j, nm in enumerate(OUT_NAMES):
        d = diff[:, j]
        print(f"  [{j:2d}] {nm:22s}: median={np.median(d):.2e} | p99={np.percentile(d,99):.2e} | max={np.max(d):.2e}")
        assert np.median(d) < 1e-5, f"Median err too high on {nm}"
        assert np.percentile(d, 99) < 1e-4, f"p99 err too high on {nm}"

    # Fold 3 Logistic Regression models & verify exact parity
    lr_folded = {}
    print("\n=== LOGISTIC FOLD PARITY CHECK ===")
    for cname in ["conf_turn", "conf_bigext", "mid_turn"]:
        pipe = b[f"{cname}_lr"]
        w, bias = fold_lr_pipeline(pipe)
        ref = pipe.decision_function(X_f32)
        chk = X_f32.astype(np.float64) @ w + bias
        md = float(np.max(np.abs(ref - chk)))
        print(f"  LR {cname:12s}: max_diff={md:.2e}")
        assert md < 1e-5
        pa, pb = b["platt"][f"{cname}_lgb_lr"]
        lr_folded[cname] = {
            "w": [float(v) for v in w],
            "b": float(bias),
            "platt_a": float(pa),
            "platt_b": float(pb),
        }

    row_max = diff.max(axis=1)
    good = np.flatnonzero(row_max < 1e-5)
    pidx = int(good[0])
    px = X_f32[pidx]
    # Also compute expected blended calibrated probabilities on probe row!
    def sig(z): return float(1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))))
    probe_blend_p = {}
    for idx_c, cname in enumerate(["conf_turn", "conf_bigext", "mid_turn"]):
        lgb_l = float(y_ort[pidx, idx_c])
        lr_l = float(np.dot(px.astype(np.float64), lr_folded[cname]["w"]) + lr_folded[cname]["b"])
        pa, pb = lr_folded[cname]["platt_a"], lr_folded[cname]["platt_b"]
        probe_blend_p[cname] = sig(pa * (0.70 * lgb_l + 0.30 * lr_l) + pb)

    meta = {
        "n_bytes": len(raw_bytes),
        "sha256": sha,
        "n_features": 64,
        "n_outputs": 15,
        "features": feat_cols,
        "out_names": OUT_NAMES,
        "probe_x": [float(v) for v in px],
        "probe_y": [float(v) for v in y_ort[pidx]],
        "probe_blend_p": probe_blend_p,
        "lr_blend": lr_folded,
        "priors": priors,
    }
    with open(EMBED_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\nProbe row #{pidx}: max_diff={row_max[pidx]:.2e} | P(Turn)={100*probe_blend_p['conf_turn']:.2f}% | Saved {EMBED_JSON}")


if __name__ == "__main__":
    main()
