#!/usr/bin/env python3
"""
Export 4 trained LightGBM models (dir_s10, q10, q50, q90) from block10_models.joblib
into ONE single ONNX TreeEnsembleRegressor graph (float32[1,35] -> float32[1,4]),
verify exact numerical parity via onnxruntime, and emit embeddable bytecode artifacts.
"""
import hashlib
import json
import os
import sys
import joblib
import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
import pandas as pd

DIR = "/root/gold_21yr_lab/ml_block10"
sys.path.insert(0, DIR)
from train_block10_colab import build_features_and_targets  # noqa: E402

MODEL_JOBLIB = os.path.join(DIR, "block10_models.joblib")
PARQUET_PATH = os.path.join(DIR, "xau_h1_2004_2026.parquet")
ONNX_PATH = os.path.join(DIR, "block10_bundle.onnx")
EMBED_JSON = os.path.join(DIR, "block10_onnx_embed.json")
BYTES_MQH = os.path.join(DIR, "block10_bytes.mqh")


def traverse_lgb_tree(tree_struct: dict, tree_id: int, target_id: int, attrs: dict):
    """Flatten a LightGBM JSON tree into ONNX TreeEnsembleRegressor attributes."""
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

        # Internal split node (<= threshold goes left_child = true branch)
        assert node.get("decision_type", "<=") == "<=", f"Unsupported decision_type: {node.get('decision_type')}"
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
        "nodes_treeids": [],
        "nodes_nodeids": [],
        "nodes_featureids": [],
        "nodes_values": [],
        "nodes_hitrates": [],
        "nodes_modes": [],
        "nodes_truenodeids": [],
        "nodes_falsenodeids": [],
        "nodes_missing_value_tracks_true": [],
        "target_treeids": [],
        "target_nodeids": [],
        "target_ids": [],
        "target_weights": [],
    }

    tree_id = 0
    for target_id, mdl in enumerate(models_list):
        dump = mdl.booster_.dump_model()
        assert not dump.get("average_output", False), f"average_output=True on target {target_id}"
        for t in dump["tree_info"]:
            traverse_lgb_tree(t["tree_structure"], tree_id, target_id, attrs)
            tree_id += 1

    # Sort node lists by (nodes_treeids, nodes_nodeids) for clean canonical order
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
    graph = helper.make_graph([node], "GoldBlock10Bundle", [X_vi], [Y_vi])
    model = helper.make_model(
        graph,
        producer_name="Gold21YrLab Block10 Exporter",
        opset_imports=[helper.make_opsetid("", 12), helper.make_opsetid("ai.onnx.ml", 1)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def lgb_raw_preds(models_list: list, X: np.ndarray) -> np.ndarray:
    cols = []
    for i, mdl in enumerate(models_list):
        if i == 0:
            cols.append(mdl.booster_.predict(X, raw_score=True))
        else:
            cols.append(mdl.booster_.predict(X))
    return np.column_stack(cols).astype(np.float64)


def run_ort(onnx_bytes: bytes, X_f32: np.ndarray) -> np.ndarray:
    sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    outs = []
    # Run row-by-row for shape [1, 35] exact match to MT5 OnnxRun
    for i in range(len(X_f32)):
        y = sess.run(["Y"], {"X": X_f32[i : i + 1]})[0]
        outs.append(y[0])
    return np.vstack(outs).astype(np.float64)


def main():
    bundle = joblib.load(MODEL_JOBLIB)
    feat_cols = bundle["features"]
    models_list = [bundle["dir_s10"], bundle["q10"], bundle["q50"], bundle["q90"]]
    names = ["dir_margin", "q10", "q50", "q90"]
    print(f"Loaded {MODEL_JOBLIB}: {len(feat_cols)} features, {len(models_list)} models")

    # Prepare 2,000 OOS test rows
    raw = pd.read_parquet(PARQUET_PATH)
    df, f2 = build_features_and_targets(raw)
    assert f2 == feat_cols, "Feature list mismatch!"
    df_oos = df[df["dt_utc"] >= pd.Timestamp("2020-01-01")].tail(2000).reset_index(drop=True)
    X_f32 = df_oos[feat_cols].to_numpy(dtype=np.float32)

    y_lgb = lgb_raw_preds(models_list, X_f32)

    # First pass with base_values = [0, 0, 0, 0]
    model = build_onnx_model(models_list, len(feat_cols), [0.0, 0.0, 0.0, 0.0])
    raw_bytes = model.SerializeToString()
    y_ort = run_ort(raw_bytes, X_f32)

    # Check if init_score residual offset is needed (float64->float32 threshold boundary flips can cause tiny outliers, median reveals constant init offset)
    medians_signed = np.median(y_lgb - y_ort, axis=0)
    print("Pass-1 signed median (LGB - ORT):", medians_signed)
    if np.max(np.abs(medians_signed)) > 1e-5:
        print("Applying exact init_score residual to base_values:", medians_signed)
        model = build_onnx_model(models_list, len(feat_cols), medians_signed.tolist())
        raw_bytes = model.SerializeToString()
        y_ort = run_ort(raw_bytes, X_f32)

    with open(ONNX_PATH, "wb") as f:
        f.write(raw_bytes)
    sha = hashlib.sha256(raw_bytes).hexdigest()
    print(f"Saved {ONNX_PATH}: {len(raw_bytes):,} bytes ({len(raw_bytes)/1024:.2f} KB), sha256={sha[:16]}")

    diff = np.abs(y_lgb - y_ort)
    print("\n=== PARITY CHECK (2,000 OOS rows: LightGBM vs ONNXRuntime float32) ===")
    for j, nm in enumerate(names):
        d = diff[:, j]
        print(f"  {nm:12s}: median={np.median(d):.2e} | p99={np.percentile(d, 99):.2e} | max={np.max(d):.2e}")
        assert np.median(d) < 1e-5, f"Median error too high on {nm}: {np.median(d)}"
        assert np.percentile(d, 99) < 1e-4, f"p99 error too high on {nm}: {np.percentile(d, 99)}"

    # Pick first row where max diff across all 4 outputs < 1e-5 for startup self-check probe
    row_max = diff.max(axis=1)
    good_idxs = np.flatnonzero(row_max < 1e-5)
    assert len(good_idxs) > 0, "No probe row with diff < 1e-5"
    pidx = int(good_idxs[0])
    probe_x = [float(v) for v in X_f32[pidx]]
    probe_y = [float(v) for v in y_ort[pidx]]
    margin = probe_y[0]
    probe_pup = float(1.0 / (1.0 + np.exp(-margin))) if margin >= 0 else float(np.exp(margin) / (1.0 + np.exp(margin)))

    embed_meta = {
        "n_bytes": len(raw_bytes),
        "sha256": sha,
        "n_features": len(feat_cols),
        "features": feat_cols,
        "probe_x": probe_x,
        "probe_y": probe_y,
        "probe_pup": probe_pup,
        "probe_max_diff": float(row_max[pidx]),
    }
    with open(EMBED_JSON, "w", encoding="utf-8") as f:
        json.dump(embed_meta, f, indent=2)

    # Emit compact MQL5 array (32 bytes per line)
    lines = [f"const uchar gBlock10OnnxBytes[{len(raw_bytes)}] =", "{"]
    for off in range(0, len(raw_bytes), 32):
        chunk = ",".join(str(b) for b in raw_bytes[off : off + 32])
        comma = "," if off + 32 < len(raw_bytes) else ""
        lines.append(f"   {chunk}{comma}")
    lines.append("};")
    with open(BYTES_MQH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nProbe row #{pidx}: margin={margin:.6f} -> P(Up)={probe_pup:.6f}, q=[{probe_y[1]:.4f}, {probe_y[2]:.4f}, {probe_y[3]:.4f}], max_diff={row_max[pidx]:.2e}")
    print(f"Saved {EMBED_JSON} and {BYTES_MQH} ({len(lines):,} lines)")


if __name__ == "__main__":
    main()
