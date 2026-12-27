from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from app.config import BASE_DIR, Settings, get_settings
from app.http_pool import close_shared_async_clients
from app.vision.features import DEFECT_CLASSES
from app.vision.onnx_infer import VisionPrediction, WaferOnnxClassifier
from app.vision.synthetic import generate_synthetic_wafer
from app.vision.vlm_reviewer import review_wafer_with_vlm


def _select_one_wafer_per_class(
    single_wafers: list[tuple[np.ndarray, str]],
    limit: int,
) -> list[tuple[np.ndarray, str]]:
    """Select at most one representative wafer per defect class, safe for unbalanced datasets."""
    if limit <= 0:
        return []
    first_by_class: dict[str, np.ndarray] = {}
    for wm, label in single_wafers:
        if label not in first_by_class:
            first_by_class[label] = wm
    selected: list[tuple[np.ndarray, str]] = []
    for cls in DEFECT_CLASSES:
        if cls in first_by_class:
            selected.append((first_by_class[cls], cls))
            if len(selected) >= limit:
                break
    return selected


def _build_neutral_vlm_prediction() -> VisionPrediction:
    """Construct a neutral placeholder prediction so pure-VLM baseline gets zero ONNX label hints."""
    uniform = round(1.0 / len(DEFECT_CLASSES), 4)
    return VisionPrediction(
        top1_label="Unknown",
        top1_prob=uniform,
        top2_label="Unknown",
        top2_prob=uniform,
        margin=0.0,
        probabilities={cls: uniform for cls in DEFECT_CLASSES},
        needs_vlm_review=True,
        vlm_trigger_reasons=["pure_vlm_ablation_baseline"],
        inference_ms=0.0,
        feature_summary={},
        feature_vector=[],
    )


async def run_vision_ablation(
    samples_per_class: int = 20,
    composite_samples: int = 12,
    vlm_live_sample_size: int = 9,
    seed: int = 999,
    *,
    settings: Settings | None = None,
    write_report: bool = True,
    output_path: Path | None = None,
) -> dict[str, Any]:
    cfg = settings or get_settings()
    clf = WaferOnnxClassifier.get_instance(cfg)
    rng = np.random.default_rng(seed)

    # 1. Load REAL WM-811K held-out test.pkl when available, else fallback to synthetic
    single_wafers: list[tuple[np.ndarray, str]] = []
    wm811k_test_pkl = BASE_DIR / "data" / "raw" / "wm811k" / "test.pkl"
    data_source_label = "synthetic_wm811k"
    if wm811k_test_pkl.exists():
        import pandas as pd

        df = pd.read_pickle(wm811k_test_pkl)
        data_source_label = "real_wm811k_test_pkl"
        for cls in DEFECT_CLASSES:
            sub = df[df["failureType"].astype(str).str.strip() == cls]
            if len(sub) > samples_per_class:
                idx = rng.choice(len(sub), size=samples_per_class, replace=False)
                sub = sub.iloc[idx]
            for wm in sub["waferMap"]:
                arr = np.asarray(wm, dtype=np.uint8)
                if arr.ndim == 2 and (arr > 0).sum() >= 30:
                    single_wafers.append((arr, cls))
    else:
        for cls in DEFECT_CLASSES:
            for _ in range(samples_per_class):
                wm = generate_synthetic_wafer(cls, rng=rng, size=32)
                single_wafers.append((wm, cls))

    # 2. Composite hard test set (Edge-Ring + Scratch / Center)
    composite_wafers: list[tuple[np.ndarray, str, str]] = []
    for i in range(composite_samples):
        sec = "Scratch" if i % 2 == 0 else "Center"
        wm = generate_synthetic_wafer("Edge-Ring", rng=rng, size=32, secondary_pattern=sec)
        composite_wafers.append((wm, "Edge-Ring", sec))

    # --- Strategy A: ONNX-Only ---
    y_true: list[str] = []
    y_pred_onnx: list[str] = []
    onnx_latencies: list[float] = []
    routed_single = 0
    for wm, label in single_wafers:
        pred = clf.predict(wm, settings=cfg)
        y_true.append(label)
        y_pred_onnx.append(pred.top1_label)
        onnx_latencies.append(pred.inference_ms)
        if pred.needs_vlm_review:
            routed_single += 1

    onnx_macro_f1 = float(f1_score(y_true, y_pred_onnx, average="macro"))
    onnx_acc = float(np.mean([a == b for a, b in zip(y_true, y_pred_onnx)]))

    # Check composite routing rate on composite_wafers & pure VLM live sample
    vlm_live_enabled = bool(cfg.vision_vlm_enabled and cfg.vlm_api_key)
    comp_routed = 0
    comp_vlm_attempted = 0
    comp_vlm_checked = 0
    comp_vlm_detected = 0
    comp_vlm_latencies: list[float] = []
    comp_vlm_tokens = 0
    vlm_pure_latencies: list[float] = []
    vlm_pure_correct = 0
    vlm_pure_tokens = 0
    vlm_tested = 0
    try:
        for wm, primary, secondary in composite_wafers:
            pred = clf.predict(wm, settings=cfg)
            if pred.needs_vlm_review:
                comp_routed += 1
                if vlm_live_enabled and comp_vlm_attempted < 4:
                    # Run live VLM review on up to 4 routed composite wafers to keep eval fast and polite to free rate limits
                    comp_vlm_attempted += 1
                    v_res = await review_wafer_with_vlm(wm, pred, settings=cfg)
                    if v_res.get("route") == "vlm_reviewed":
                        comp_vlm_checked += 1
                        comp_vlm_latencies.append(float(v_res.get("latency_ms", 0.0)))
                        comp_vlm_tokens += int((v_res.get("usage") or {}).get("total_tokens") or 0)
                        if v_res.get("is_composite"):
                            comp_vlm_detected += 1
                    await asyncio.sleep(0.5)

        # --- Strategy B: Pure VLM live sample (1 per class = 9 wafers) ---
        if vlm_live_enabled and vlm_live_sample_size > 0:
            neutral_pred = _build_neutral_vlm_prediction()
            for wm, cls in _select_one_wafer_per_class(single_wafers, vlm_live_sample_size):
                v_res = await review_wafer_with_vlm(wm, neutral_pred, settings=cfg)
                if v_res.get("route") == "vlm_reviewed":
                    vlm_tested += 1
                    vlm_pure_latencies.append(float(v_res.get("latency_ms", 0.0)))
                    vlm_pure_tokens += int((v_res.get("usage") or {}).get("total_tokens") or 0)
                    if v_res.get("final_label") == cls:
                        vlm_pure_correct += 1
                await asyncio.sleep(0.5)
    finally:
        await close_shared_async_clients()

    total_wafers = len(single_wafers) + len(composite_wafers)
    overall_routing_rate = (routed_single + comp_routed) / float(total_wafers) if total_wafers else 0.0
    avg_vlm_ms = float(np.mean(vlm_pure_latencies)) if vlm_pure_latencies else 1800.0
    avg_onnx_ms = float(np.mean(onnx_latencies)) if onnx_latencies else 0.0
    hybrid_expected_ms = avg_onnx_ms + overall_routing_rate * avg_vlm_ms
    if vlm_live_enabled:
        pure_vlm_model_label = cfg.vlm_model
    elif cfg.vlm_api_key and not cfg.vision_vlm_enabled:
        pure_vlm_model_label = "disabled"
    else:
        pure_vlm_model_label = "not_configured"

    report = {
        "eval_name": "L1_vision_ablation",
        "dataset": {
            "source": data_source_label,
            "single_defect_wafers": len(single_wafers),
            "composite_wafers": len(composite_wafers),
            "classes": len(DEFECT_CLASSES),
        },
        "onnx_only": {
            "macro_f1": round(onnx_macro_f1, 4),
            "accuracy": round(onnx_acc, 4),
            "p50_latency_ms": round(float(np.percentile(onnx_latencies, 50)), 2) if onnx_latencies else 0.0,
            "p95_latency_ms": round(float(np.percentile(onnx_latencies, 95)), 2) if onnx_latencies else 0.0,
            "vlm_calls_per_100_wafers": 0,
            "composite_detection_capability": "single_label_only",
        },
        "pure_vlm_live_sample": {
            "model": pure_vlm_model_label,
            "tested_wafers": vlm_tested,
            "accuracy": round(vlm_pure_correct / vlm_tested, 4) if vlm_tested else None,
            "avg_latency_ms": round(avg_vlm_ms, 1) if vlm_tested else None,
            "avg_tokens_per_wafer": round(vlm_pure_tokens / vlm_tested, 1) if vlm_tested else None,
            "vlm_calls_per_100_wafers": 100,
        },
        "hybrid_onnx_plus_vlm": {
            "single_defect_routing_rate": round(routed_single / len(single_wafers), 4) if single_wafers else 0.0,
            "composite_trigger_rate": round(comp_routed / len(composite_wafers), 4) if composite_wafers else 0.0,
            "overall_vlm_routing_rate": round(overall_routing_rate, 4),
            "vlm_call_reduction_pct": round((1.0 - overall_routing_rate) * 100.0, 1),
            "expected_avg_latency_ms": round(hybrid_expected_ms, 1),
            "latency_reduction_vs_pure_vlm_pct": round((1.0 - hybrid_expected_ms / max(avg_vlm_ms, 1.0)) * 100.0, 1),
            "composite_live_vlm_checked": comp_vlm_checked,
            "composite_live_vlm_confirmed": comp_vlm_detected,
        },
    }

    if write_report:
        out_path = output_path or (BASE_DIR / "reports" / "eval_vision_ablation.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    res = asyncio.run(run_vision_ablation())
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
