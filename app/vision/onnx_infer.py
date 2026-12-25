from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from app.config import Settings, get_settings
from app.vision.features import DEFECT_CLASSES, extract_wafer_features


@dataclass
class VisionPrediction:
    top1_label: str
    top1_prob: float
    top2_label: str
    top2_prob: float
    margin: float
    probabilities: dict[str, float]
    needs_vlm_review: bool
    vlm_trigger_reasons: list[str]
    inference_ms: float
    feature_summary: dict[str, Any]
    feature_vector: list[float]


class WaferOnnxClassifier:
    """Singleton CPU ONNX Runtime classifier for fast wafer map pattern triage."""

    _instance: WaferOnnxClassifier | None = None
    _lock = threading.Lock()

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self.classes: list[str] = list(DEFECT_CLASSES)
        meta_path = model_path.with_suffix(".meta.json")
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(meta, dict) and isinstance(meta.get("classes"), list) and meta["classes"]:
                    self.classes = [str(c) for c in meta["classes"]]
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                self.classes = list(DEFECT_CLASSES)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        try:
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        except Exception:
            pass
        self.session_options = opts
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    @classmethod
    def get_instance(cls, settings: Settings | None = None) -> WaferOnnxClassifier:
        cfg = settings or get_settings()
        with cls._lock:
            if cls._instance is None or cls._instance.model_path != cfg.onnx_model_path:
                if not cfg.onnx_model_path.exists():
                    raise FileNotFoundError(
                        f"ONNX model not found at {cfg.onnx_model_path}. Run `python -m scripts.train_wafer_model` first."
                    )
                cls._instance = cls(cfg.onnx_model_path)
            return cls._instance

    def predict(
        self,
        wafer_map: np.ndarray,
        settings: Settings | None = None,
    ) -> VisionPrediction:
        cfg = settings or get_settings()
        t0 = time.perf_counter()
        feat_vec, summary = extract_wafer_features(wafer_map)
        inp = feat_vec.reshape(1, -1).astype(np.float32)

        outputs = self.session.run(self.output_names, {self.input_name: inp})
        probs_map = self._parse_probabilities(outputs)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        ranked = sorted(probs_map.items(), key=lambda kv: kv[1], reverse=True)
        top1_label, top1_prob = ranked[0]
        top2_label, top2_prob = ranked[1] if len(ranked) > 1 else ("none", 0.0)
        margin = round(top1_prob - top2_prob, 4)

        reasons: list[str] = []
        if top1_prob < cfg.vision_vlm_confidence_threshold:
            reasons.append(f"low_confidence({top1_prob:.2f}<{cfg.vision_vlm_confidence_threshold:.2f})")
        if margin < cfg.vision_vlm_margin_threshold:
            reasons.append(f"small_margin({margin:.2f}<{cfg.vision_vlm_margin_threshold:.2f})")
        if summary.get("composite_score", 0.0) >= 0.5:
            reasons.append(f"composite_pattern(score={summary['composite_score']:.2f})")

        return VisionPrediction(
            top1_label=top1_label,
            top1_prob=round(top1_prob, 4),
            top2_label=top2_label,
            top2_prob=round(top2_prob, 4),
            margin=margin,
            probabilities={k: round(v, 4) for k, v in ranked},
            needs_vlm_review=len(reasons) > 0,
            vlm_trigger_reasons=reasons,
            inference_ms=elapsed_ms,
            feature_summary=summary,
            feature_vector=[round(float(x), 5) for x in feat_vec.tolist()],
        )

    def _parse_probabilities(self, outputs: list[Any]) -> dict[str, float]:
        def _clean_prob(raw_v: Any) -> float:
            if isinstance(raw_v, bool):
                return 0.0
            try:
                fval = float(raw_v)
            except (TypeError, ValueError, OverflowError):
                return 0.0
            if not math.isfinite(fval):
                return 0.0
            return max(0.0, min(1.0, fval))

        # skl2onnx zipmap=False outputs [label_array, prob_2d_array]; zipmap=True outputs [label_array, list[dict]]
        if len(outputs) >= 2:
            raw_probs = outputs[1]
            if isinstance(raw_probs, list) and raw_probs and isinstance(raw_probs[0], dict):
                cleaned = {str(k): _clean_prob(v) for k, v in raw_probs[0].items() if str(k).strip()}
                if cleaned:
                    return cleaned
            try:
                arr = np.asarray(raw_probs, dtype=np.float64).ravel()
                if len(arr) == len(self.classes) and len(arr) > 0:
                    return {self.classes[i]: _clean_prob(arr[i]) for i in range(len(self.classes))}
            except (TypeError, ValueError):
                pass
        pred_label = ""
        if outputs:
            flat = np.asarray(outputs[0]).ravel()
            if flat.size > 0:
                pred_label = str(flat[0])
        if pred_label not in self.classes:
            pred_label = "none" if "none" in self.classes else self.classes[0]
        return {c: (1.0 if c == pred_label else 0.0) for c in self.classes}
