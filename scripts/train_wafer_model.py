from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from app.config import BASE_DIR
from app.vision.features import DEFECT_CLASSES, FEATURE_NAMES, extract_wafer_features
from app.vision.synthetic import generate_synthetic_wafer


def _norm_wm811k_label(val: Any) -> str | None:
    if isinstance(val, str):
        s = val.strip()
        return s if s in DEFECT_CLASSES else None
    if isinstance(val, (list, np.ndarray)) and len(val) > 0:
        v = val[0]
        if isinstance(v, (list, np.ndarray)) and len(v) > 0:
            v = v[0]
        s = str(v).strip()
        return s if s in DEFECT_CLASSES else None
    return None


def load_wm811k_pickle(
    pkl_path: Path,
    max_per_class: int = 1200,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Load real WM-811K pickle (LSWMD.pkl or train/valid/test.pkl) and extract 28-D spatial features."""
    import pandas as pd

    df = pd.read_pickle(pkl_path)
    rng = np.random.default_rng(seed)
    X_list: list[np.ndarray] = []
    y_list: list[str] = []

    df = df.copy()
    df["clean_label"] = df["failureType"].apply(_norm_wm811k_label)
    df = df[df["clean_label"].notna()]

    for cls in DEFECT_CLASSES:
        sub = df[df["clean_label"] == cls]
        if len(sub) > max_per_class:
            idx = rng.choice(len(sub), size=max_per_class, replace=False)
            sub = sub.iloc[idx]
        for wm in sub["waferMap"]:
            arr = np.asarray(wm, dtype=np.uint8)
            if arr.ndim == 2 and (arr > 0).sum() >= 30:
                vec, _ = extract_wafer_features(arr)
                X_list.append(vec)
                y_list.append(cls)

    if not X_list:
        raise ValueError(f"No valid wafer maps found in WM-811K pickle: {pkl_path}")
    return np.vstack(X_list).astype(np.float32), np.array(y_list)


def build_synthetic_dataset(samples_per_class: int = 500, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_list: list[np.ndarray] = []
    y_list: list[str] = []
    sizes = [26, 30, 32, 36, 40]
    for cls in DEFECT_CLASSES:
        for _ in range(samples_per_class):
            wm = generate_synthetic_wafer(cls, rng=rng, size=int(rng.choice(sizes)))
            vec, _ = extract_wafer_features(wm)
            X_list.append(vec)
            y_list.append(cls)
    if not X_list:
        raise ValueError(f"No valid wafer maps found in WM-811K pickle: {pkl_path}")
    return np.vstack(X_list).astype(np.float32), np.array(y_list)


def train_and_export(
    output_path: Path,
    wm811k_dir: Path | None = None,
    wm811k_path: Path | None = None,
    samples_per_class: int = 1200,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()

    if wm811k_path is not None:
        if not wm811k_path.is_file():
            raise FileNotFoundError(f"WM-811K pickle file not found: {wm811k_path}")
        data_source = f"real_wm811k:{wm811k_path.name}"
        X, y = load_wm811k_pickle(wm811k_path, max_per_class=samples_per_class, seed=seed)
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    elif wm811k_dir and (wm811k_dir / "train.pkl").is_file() and (wm811k_dir / "test.pkl").is_file():
        data_source = "real_wm811k(train.pkl->test.pkl)"
        X_train, y_train = load_wm811k_pickle(wm811k_dir / "train.pkl", max_per_class=samples_per_class, seed=seed)
        X_val, y_val = load_wm811k_pickle(wm811k_dir / "test.pkl", max_per_class=400, seed=seed + 1)
    else:
        data_source = f"synthetic_wm811k_v1({samples_per_class}/class)"
        X, y = build_synthetic_dataset(samples_per_class=min(samples_per_class, 500), seed=seed)
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)

    clf = RandomForestClassifier(
        n_estimators=120,
        max_depth=14,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_val)
    macro_f1 = float(f1_score(y_val, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_val, y_pred, average="weighted"))
    acc = float(np.mean(y_val == y_pred))
    report = classification_report(y_val, y_pred, output_dict=True, zero_division=0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    initial_type = [("float_input", FloatTensorType([None, X_train.shape[1]]))]
    onnx_model = convert_sklearn(
        clf,
        initial_types=initial_type,
        options={id(clf): {"zipmap": False}},
        target_opset=15,
    )
    output_path.write_bytes(onnx_model.SerializeToString())

    meta = {
        "data_source": data_source,
        "classes": [str(c) for c in clf.classes_.tolist()],
        "feature_names": FEATURE_NAMES,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "val_accuracy": round(acc, 4),
        "val_macro_f1": round(macro_f1, 4),
        "val_weighted_f1": round(weighted_f1, 4),
        "model_size_kb": round(output_path.stat().st_size / 1024.0, 1),
        "train_seconds": round(time.perf_counter() - t0, 2),
        "per_class_f1": {
            cls: round(float(report[cls]["f1-score"]), 4)
            for cls in DEFECT_CLASSES
            if cls in report
        },
        "per_class_support": {
            cls: int(report[cls]["support"])
            for cls in DEFECT_CLASSES
            if cls in report
        },
    }
    output_path.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Train and export Wafer Map ONNX classifier.")
    parser.add_argument(
        "--wm811k-dir",
        type=str,
        default=None,
        help="Directory containing train.pkl and test.pkl (defaults to data/raw/wm811k when --wm811k-path is omitted; pass '' to force synthetic).",
    )
    parser.add_argument("--wm811k-path", type=str, default=None)
    parser.add_argument("--samples-per-class", type=int, default=1500)
    parser.add_argument("--output", type=str, default=str(BASE_DIR / "models" / "wafer_classifier.onnx"))
    args = parser.parse_args(argv)

    raw_path = (args.wm811k_path or "").strip()
    resolved_path = Path(raw_path) if raw_path else None
    if args.wm811k_dir is None:
        resolved_dir = None if resolved_path is not None else (BASE_DIR / "data" / "raw" / "wm811k")
    else:
        resolved_dir = Path(args.wm811k_dir) if args.wm811k_dir.strip() else None

    meta = train_and_export(
        output_path=Path(args.output),
        wm811k_dir=resolved_dir,
        wm811k_path=resolved_path,
        samples_per_class=args.samples_per_class,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return meta


if __name__ == "__main__":
    main()
