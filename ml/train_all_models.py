"""Phase 1 Training Pipeline: Trains & evaluates Engines A, B, and C."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.grievance_nlp import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEPARTMENT_ROOT_CAUSES,
    OOD_LABEL,
    clean_grievance_text,
    predict_grievance,
)
from ml.media_guard import (
    CIVIC_FEATURE_NAMES,
    CIVIC_VISION_CLASSES,
    DAMAGE_FEATURE_NAMES,
    FORENSIC_FEATURE_NAMES,
    VISION_CLASS_METADATA,
    extract_multiscale_vision_features,
    verify_officer_resolution_media,
)

DATASETS_DIR = ROOT_DIR / "ml" / "datasets"
MODELS_DIR = ROOT_DIR / "ml" / "models"
RAW_KAGGLE_DIR = ROOT_DIR / "ml" / "raw_kaggle"


def _make_bilingual_vectorizer() -> FeatureUnion:
    """Build Devanagari-safe bilingual word + char_wb TF-IDF feature extractor."""
    return FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 1),
                    sublinear_tf=True,
                    min_df=2,
                    max_features=35000,
                    token_pattern=r"(?u)[A-Za-z0-9\u0900-\u097F_]{2,}",
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(4, 5),
                    sublinear_tf=True,
                    min_df=3,
                    max_features=50000,
                ),
            ),
        ],
        transformer_weights={"word_tfidf": 1.6, "char_tfidf": 0.6},
    )


def train_engine_a() -> dict[str, Any]:
    """Train & evaluate Engine A: Bilingual Grievance NLP + OOD Rejector."""
    train_df = pd.read_csv(DATASETS_DIR / "grievances_train.csv")
    holdout_df = pd.read_csv(DATASETS_DIR / "grievances_holdout.csv")
    ood_eval_df = pd.read_csv(DATASETS_DIR / "grievances_ood_eval.csv")

    train_df = train_df.dropna(subset=["text", "department"])
    holdout_df = holdout_df.dropna(subset=["text", "department"])

    cleaned_train = train_df["text"].astype(str).map(clean_grievance_text)

    # 1. Calibrated OOD vs Valid-Grievance Gate: P(valid | text)
    y_is_valid = (train_df["department"].astype(str) != OOD_LABEL).astype(int)
    ood_gate_pipeline = Pipeline(
        [
            ("features", _make_bilingual_vectorizer()),
            (
                "classifier",
                CalibratedClassifierCV(
                    estimator=LinearSVC(C=0.5, class_weight="balanced", random_state=42),
                    cv=5,
                    method="sigmoid",
                ),
            ),
        ]
    )
    ood_gate_pipeline.fit(cleaned_train, y_is_valid)

    # 2. Department classifier on valid grievances: P(department | text, valid)
    valid_mask = train_df["department"].astype(str) != OOD_LABEL
    dept_pipeline = Pipeline(
        [
            ("features", _make_bilingual_vectorizer()),
            ("classifier", ComplementNB(alpha=1.0)),
        ]
    )
    dept_pipeline.fit(cleaned_train[valid_mask], train_df.loc[valid_mask, "department"].astype(str))

    bundle = {
        "ood_gate_pipeline": ood_gate_pipeline,
        "dept_pipeline": dept_pipeline,
        "classes": list(dept_pipeline.classes_),
        "temperature": 0.35,
        "ood_label": OOD_LABEL,
        "confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
        "root_cause_map": DEPARTMENT_ROOT_CAUSES,
        "version": "1.0.0",
    }
    model_path = MODELS_DIR / "grievance_nlp_model.joblib"
    joblib.dump(bundle, model_path)

    # Evaluate on grievances_holdout_templates.csv
    y_true = holdout_df["department"].astype(str).tolist()
    preds = [predict_grievance(text, model_bundle=bundle) for text in holdout_df["text"].astype(str)]
    y_pred = [p["department"] for p in preds]
    valid_rate = float(np.mean([p["is_valid_grievance"] for p in preds]))

    macro_f1 = float(f1_score(y_true, y_pred, labels=sorted(set(y_true)), average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=sorted(set(y_true)), average="weighted", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))

    # Evaluate OOD rejection on unseen OOD eval set
    ood_preds = [predict_grievance(t, model_bundle=bundle) for t in ood_eval_df["text"].astype(str)]
    ood_rejection_rate = float(np.mean([not p["is_valid_grievance"] for p in ood_preds]))

    print(f"\n[Engine A] Holdout Templates Accuracy: {acc:.4f}")
    print(f"[Engine A] Holdout Templates Macro F1-Score: {macro_f1:.4f}")
    print(f"[Engine A] Holdout Templates Weighted F1-Score: {weighted_f1:.4f}")
    print(f"[Engine A] Holdout Valid Acceptance Rate: {valid_rate:.4f}")
    print(f"[Engine A] Unseen OOD Rejection Rate: {ood_rejection_rate:.4f}")
    print(classification_report(y_true, y_pred, zero_division=0))

    return {
        "train_samples": int(len(train_df)),
        "holdout_samples": int(len(holdout_df)),
        "holdout_accuracy": round(acc, 4),
        "holdout_macro_f1": round(macro_f1, 4),
        "holdout_weighted_f1": round(weighted_f1, 4),
        "holdout_valid_acceptance_rate": round(valid_rate, 4),
        "unseen_ood_rejection_rate": round(ood_rejection_rate, 4),
        "model_path": str(model_path.relative_to(ROOT_DIR)),
    }


def train_engine_b() -> dict[str, Any]:
    """Train & evaluate Engine B: CIFAKE Forensics + Civic Relevance Classifiers."""
    forensics_df = pd.read_csv(DATASETS_DIR / "cifake_forensics_features.csv")
    civic_df = pd.read_csv(DATASETS_DIR / "civic_relevance_features.csv")

    # 1. Forensics classifier (0 = REAL, 1 = FAKE)
    x_f = forensics_df[FORENSIC_FEATURE_NAMES].to_numpy(dtype=np.float32)
    y_f = forensics_df["label"].to_numpy(dtype=int)
    src_f = forensics_df["source"].astype(str).to_numpy()

    x_f_tr, x_f_te, y_f_tr, y_f_te, _, src_f_te = train_test_split(
        x_f, y_f, src_f, test_size=0.20, random_state=42, stratify=y_f
    )

    forensics_clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=300,
                    max_depth=8,
                    learning_rate=0.06,
                    random_state=42,
                ),
            ),
        ]
    )
    forensics_clf.fit(x_f_tr, y_f_tr)

    f_probs = forensics_clf.predict_proba(x_f_te)[:, 1]
    fake_threshold = 0.60
    f_pred = (f_probs >= fake_threshold).astype(int)

    f_acc = float(accuracy_score(y_f_te, f_pred))
    f_f1 = float(f1_score(y_f_te, f_pred, zero_division=0))
    f_auc = float(roc_auc_score(y_f_te, f_probs))

    civic_mask = src_f_te == "civic_infra_real"
    civic_real_fp_rate = float(np.mean(f_pred[civic_mask] == 1)) if civic_mask.any() else 0.0

    # 2. Civic relevance classifier (1 = civic infra, 0 = non-civic)
    x_c = civic_df[CIVIC_FEATURE_NAMES].to_numpy(dtype=np.float32)
    y_c = civic_df["label"].to_numpy(dtype=int)
    x_c_tr, x_c_te, y_c_tr, y_c_te = train_test_split(
        x_c, y_c, test_size=0.20, random_state=42, stratify=y_c
    )

    civic_clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=250,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    civic_clf.fit(x_c_tr, y_c_tr)

    c_probs = civic_clf.predict_proba(x_c_te)[:, 1]
    civic_threshold = 0.40
    c_pred = (c_probs >= civic_threshold).astype(int)
    c_acc = float(accuracy_score(y_c_te, c_pred))
    c_f1 = float(f1_score(y_c_te, c_pred, zero_division=0))
    c_auc = float(roc_auc_score(y_c_te, c_probs))

    bundle = {
        "forensics_classifier": forensics_clf,
        "civic_classifier": civic_clf,
        "fake_threshold": fake_threshold,
        "civic_threshold": civic_threshold,
        "forensic_feature_names": FORENSIC_FEATURE_NAMES,
        "civic_feature_names": CIVIC_FEATURE_NAMES,
        "version": "1.0.0",
    }
    model_path = MODELS_DIR / "media_forensics_model.joblib"
    joblib.dump(bundle, model_path)

    print(f"\n[Engine B - Forensics] Test Accuracy: {f_acc:.4f}, F1: {f_f1:.4f}, ROC-AUC: {f_auc:.4f}")
    print(f"[Engine B - Forensics] Real Civic Photo False-Positive Fake Rate: {civic_real_fp_rate:.4f}")
    print(f"[Engine B - Civic Relevance] Test Accuracy: {c_acc:.4f}, F1: {c_f1:.4f}, ROC-AUC: {c_auc:.4f}")

    return {
        "forensics_test_accuracy": round(f_acc, 4),
        "forensics_test_f1": round(f_f1, 4),
        "forensics_roc_auc": round(f_auc, 4),
        "civic_real_false_positive_fake_rate": round(civic_real_fp_rate, 4),
        "civic_relevance_test_accuracy": round(c_acc, 4),
        "civic_relevance_test_f1": round(c_f1, 4),
        "civic_relevance_roc_auc": round(c_auc, 4),
        "model_path": str(model_path.relative_to(ROOT_DIR)),
    }


def _collect_image_files(folder: Path, max_items: int | None = None, seed: int = 42) -> list[Path]:
    """Recursively collect image files under a folder with optional deterministic subsampling."""
    if not folder.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    if max_items is not None and len(files) > max_items:
        rng = np.random.default_rng(seed)
        idx = sorted(rng.choice(len(files), size=max_items, replace=False).tolist())
        files = [files[i] for i in idx]
    return files


def _augment_bgr_image(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply horizontal flip, brightness/contrast jitter, and random crop augmentation."""
    out = img.copy()
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)

    h, w = out.shape[:2]
    if min(h, w) >= 48 and rng.random() < 0.7:
        scale = float(rng.uniform(0.80, 0.94))
        nh, nw = max(int(h * scale), 32), max(int(w * scale), 32)
        y0 = int(rng.integers(0, max(h - nh, 1)))
        x0 = int(rng.integers(0, max(w - nw, 1)))
        out = cv2.resize(out[y0 : y0 + nh, x0 : x0 + nw], (w, h), interpolation=cv2.INTER_AREA)

    alpha = float(rng.uniform(0.82, 1.18))
    beta = float(rng.uniform(-18.0, 18.0))
    out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
    return out


def _make_irrelevant_distractor(mode: int, rng: np.random.Generator) -> np.ndarray:
    """Generate non-civic solid/selfie-skin/foliage distractor image."""
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    if mode == 0:
        color = rng.integers(20, 245, size=3, dtype=np.uint8)
        img[:] = color
        cv2.putText(img, "SELFIE", (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255 - int(color[0]), 40, 40), 2)
    elif mode == 1:
        img[:, :, 0] = rng.integers(110, 145, size=(128, 128), dtype=np.uint8)
        img[:, :, 1] = rng.integers(135, 175, size=(128, 128), dtype=np.uint8)
        img[:, :, 2] = rng.integers(185, 235, size=(128, 128), dtype=np.uint8)
        img = cv2.GaussianBlur(img, (15, 15), 5.0)
    else:
        img[:, :, 0] = rng.integers(20, 60, size=(128, 128), dtype=np.uint8)
        img[:, :, 1] = rng.integers(140, 220, size=(128, 128), dtype=np.uint8)
        img[:, :, 2] = rng.integers(30, 80, size=(128, 128), dtype=np.uint8)
        cv2.circle(img, (64, 64), 24, (140, 180, 220), -1)
    return img


def train_civic_vision_classifier(target_train_per_class: int = 380) -> dict[str, Any]:
    """Train multi-class Civic Visual Category Classifier on ml/raw_kaggle/civic_categories/."""
    cat_root = RAW_KAGGLE_DIR / "civic_categories"

    fire_dir = cat_root / "fire_electrical"
    if not fire_dir.exists():
        fire_dir = cat_root / "fire" / "fire_images"

    irrel_dir = cat_root / "irrelevant"
    irrel_paths = _collect_image_files(irrel_dir, max_items=400, seed=42)
    if not irrel_paths:
        irrel_paths = _collect_image_files(RAW_KAGGLE_DIR / "cifake" / "REAL", max_items=280, seed=77)

    road_paths = _collect_image_files(cat_root / "road_pothole", max_items=250, seed=42) + _collect_image_files(
        RAW_KAGGLE_DIR / "civic_infra" / "potholes", max_items=200, seed=42
    )

    class_sources: dict[str, list[Path]] = {
        "road_pothole": road_paths,
        "water_leak": _collect_image_files(cat_root / "water_leak", max_items=400, seed=42),
        "fire_electrical": _collect_image_files(fire_dir, max_items=400, seed=42),
        "garbage": _collect_image_files(cat_root / "garbage", max_items=400, seed=42),
        "irrelevant": irrel_paths,
    }

    rng = np.random.default_rng(42)
    train_items: list[tuple[np.ndarray, str]] = []
    val_features: list[np.ndarray] = []
    val_labels: list[str] = []
    raw_counts: dict[str, int] = {}

    # 1. Load images per class & split 80/20 BEFORE augmentation (zero validation leakage)
    for cls_name in CIVIC_VISION_CLASSES:
        paths = class_sources[cls_name]
        loaded_imgs: list[np.ndarray] = []
        for p in paths:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is not None and img.size > 0:
                loaded_imgs.append(cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA))

        if cls_name == "irrelevant":
            for i in range(160):
                loaded_imgs.append(_make_irrelevant_distractor(i % 3, rng))

        raw_counts[cls_name] = len(loaded_imgs)
        if len(loaded_imgs) < 5:
            raise RuntimeError(f"Insufficient real images for civic vision class '{cls_name}': {len(loaded_imgs)}")

        perm = rng.permutation(len(loaded_imgs))
        n_val = max(1, int(round(0.20 * len(loaded_imgs))))
        val_idx = set(perm[:n_val].tolist())
        cls_train = [loaded_imgs[i] for i in range(len(loaded_imgs)) if i not in val_idx]
        cls_val = [loaded_imgs[i] for i in range(len(loaded_imgs)) if i in val_idx]

        for v_img in cls_val:
            val_features.append(extract_multiscale_vision_features(v_img))
            val_labels.append(cls_name)

        # Balance training set per class with augmentation on training split ONLY
        for t_img in cls_train[:target_train_per_class]:
            train_items.append((t_img, cls_name))
        needed = max(0, target_train_per_class - len(cls_train))
        for k in range(needed):
            base_img = cls_train[k % len(cls_train)]
            train_items.append((_augment_bgr_image(base_img, rng), cls_name))

    x_tr = np.vstack([extract_multiscale_vision_features(img) for img, _ in train_items])
    y_tr = np.array([lbl for _, lbl in train_items])
    x_val = np.vstack(val_features)
    y_val = np.array(val_labels)

    vision_clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=300,
                    max_depth=7,
                    learning_rate=0.06,
                    l2_regularization=0.4,
                    random_state=42,
                ),
            ),
        ]
    )
    vision_clf.fit(x_tr, y_tr)

    y_pred = vision_clf.predict(x_val)
    val_acc = float(accuracy_score(y_val, y_pred))
    val_macro_f1 = float(f1_score(y_val, y_pred, average="macro", zero_division=0))
    val_weighted_f1 = float(f1_score(y_val, y_pred, average="weighted", zero_division=0))

    bundle = {
        "classifier": vision_clf,
        "classes": list(vision_clf.classes_),
        "class_metadata": VISION_CLASS_METADATA,
        "feature_dims": int(x_tr.shape[1]),
        "version": "1.0.0",
    }
    model_path = MODELS_DIR / "civic_vision_classifier.joblib"
    joblib.dump(bundle, model_path)

    print(f"\n[Engine B - Multi-Class Civic Vision] Raw counts: {raw_counts}")
    print(f"[Engine B - Multi-Class Civic Vision] Balanced train samples: {len(x_tr)} ({target_train_per_class}/class), Val samples: {len(x_val)}")
    print(f"[Engine B - Multi-Class Civic Vision] Validation Accuracy: {val_acc:.4f}, Macro F1: {val_macro_f1:.4f}, Weighted F1: {val_weighted_f1:.4f}")
    print(classification_report(y_val, y_pred, zero_division=0))

    return {
        "raw_class_counts": raw_counts,
        "train_samples_balanced": int(len(x_tr)),
        "validation_samples": int(len(x_val)),
        "validation_accuracy": round(val_acc, 4),
        "validation_macro_f1": round(val_macro_f1, 4),
        "validation_weighted_f1": round(val_weighted_f1, 4),
        "classes": list(vision_clf.classes_),
        "model_path": str(model_path.relative_to(ROOT_DIR)),
    }


def _create_synthetic_pothole_before(normal_img: np.ndarray, seed: int) -> np.ndarray:
    """Create a realistic before-repair damaged version of a real normal road image."""
    rng = np.random.default_rng(seed)
    h, w = normal_img.shape[:2]
    damaged = normal_img.copy()
    cy, cx = int(h * 0.68), int(w * 0.50)
    rx, ry = max(int(w * 0.16), 18), max(int(h * 0.12), 14)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)

    # Jagged dark asphalt cavity with rough gravel texture inside the ellipse
    noise = rng.integers(15, 75, size=(h, w, 3), dtype=np.uint8)
    edge_ring = cv2.dilate(mask, np.ones((7, 7), np.uint8)) - mask
    damaged[mask > 0] = np.clip(noise[mask > 0] * 0.75 + 15, 0, 255).astype(np.uint8)
    damaged[edge_ring > 0] = np.clip(damaged[edge_ring > 0].astype(np.int32) - 45, 0, 255).astype(np.uint8)
    return damaged


def train_engine_c() -> dict[str, Any]:
    """Train & evaluate Engine C: Officer Before-vs-After Resolution Proof Verifier."""
    damage_df = pd.read_csv(DATASETS_DIR / "surface_damage_features.csv")
    x_d = damage_df[DAMAGE_FEATURE_NAMES].to_numpy(dtype=np.float32)
    y_d = damage_df["label"].to_numpy(dtype=int)

    x_tr, x_te, y_tr, y_te = train_test_split(
        x_d, y_d, test_size=0.20, random_state=42, stratify=y_d
    )

    surface_clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    surface_clf.fit(x_tr, y_tr)

    d_probs = surface_clf.predict_proba(x_te)[:, 1]
    d_pred = (d_probs >= 0.50).astype(int)
    d_acc = float(accuracy_score(y_te, d_pred))
    d_f1 = float(f1_score(y_te, d_pred, zero_division=0))
    d_prec = float(precision_score(y_te, d_pred, zero_division=0))
    d_rec = float(recall_score(y_te, d_pred, zero_division=0))
    d_auc = float(roc_auc_score(y_te, d_probs))

    bundle = {
        "surface_classifier": surface_clf,
        "repaired_threshold": 0.50,
        "scene_similarity_threshold": 0.30,
        "damage_feature_names": DAMAGE_FEATURE_NAMES,
        "version": "1.0.0",
    }
    model_path = MODELS_DIR / "resolution_verifier_model.joblib"
    joblib.dump(bundle, model_path)

    # Pairwise verification evaluation using real civic_infra images when present
    normal_paths = sorted((RAW_KAGGLE_DIR / "civic_infra" / "normal").glob("*.jpg"))
    pothole_paths = sorted((RAW_KAGGLE_DIR / "civic_infra" / "potholes").glob("*.jpg"))

    pair_eval = {"repaired_pass_rate": None, "unfixed_reject_rate": None, "unrelated_reject_rate": None}
    if len(normal_paths) >= 15 and len(pothole_paths) >= 15:
        repaired_ok, unfixed_rej, unrelated_rej = [], [], []
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for idx in range(15):
                norm_p = normal_paths[idx]
                pot_p = pothole_paths[idx]
                other_norm_p = normal_paths[(idx + 7) % len(normal_paths)]

                norm_img = cv2.imread(str(norm_p))
                if norm_img is None:
                    continue
                before_syn = _create_synthetic_pothole_before(norm_img, seed=100 + idx)
                before_syn_path = tmp / f"before_{idx}.jpg"
                cv2.imwrite(str(before_syn_path), before_syn)

                res_repaired = verify_officer_resolution_media(before_syn_path, norm_p, resolution_bundle=bundle)
                repaired_ok.append(res_repaired["is_verified"])

                res_unfixed = verify_officer_resolution_media(pot_p, pot_p, resolution_bundle=bundle)
                unfixed_rej.append(not res_unfixed["is_verified"])

                res_unrelated = verify_officer_resolution_media(pot_p, other_norm_p, resolution_bundle=bundle)
                unrelated_rej.append(not res_unrelated["is_verified"])

        pair_eval = {
            "repaired_pass_rate": round(float(np.mean(repaired_ok)), 4),
            "unfixed_reject_rate": round(float(np.mean(unfixed_rej)), 4),
            "unrelated_reject_rate": round(float(np.mean(unrelated_rej)), 4),
        }

    print(f"\n[Engine C - Surface Damage] Test Accuracy: {d_acc:.4f}, F1: {d_f1:.4f}, ROC-AUC: {d_auc:.4f}")
    print(f"[Engine C - Pair Verification] {pair_eval}")

    return {
        "surface_test_accuracy": round(d_acc, 4),
        "surface_test_precision": round(d_prec, 4),
        "surface_test_recall": round(d_rec, 4),
        "surface_test_f1": round(d_f1, 4),
        "surface_roc_auc": round(d_auc, 4),
        "pairwise_verification": pair_eval,
        "model_path": str(model_path.relative_to(ROOT_DIR)),
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Training Engine A (Bilingual Grievance NLP) ===")
    metrics_a = train_engine_a()

    print("\n=== Training Engine B (Media Forensics & Civic Relevance) ===")
    metrics_b = train_engine_b()

    print("\n=== Training Engine B-Vision (5-Class Civic Visual Category Classifier) ===")
    metrics_b_vision = train_civic_vision_classifier()

    print("\n=== Training Engine C (Officer Resolution Verifier) ===")
    metrics_c = train_engine_c()

    all_metrics = {
        "engine_a_grievance_nlp": metrics_a,
        "engine_b_media_forensics": metrics_b,
        "engine_b_civic_vision_classifier": metrics_b_vision,
        "engine_c_resolution_verifier": metrics_c,
    }
    metrics_path = MODELS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation metrics to {metrics_path}")


if __name__ == "__main__":
    main()
