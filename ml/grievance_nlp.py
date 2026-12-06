"""Engine A inference utilities for bilingual MP CM Helpline 181 grievances."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.special import softmax

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_NLP_MODEL_PATH = ROOT_DIR / "ml" / "models" / "grievance_nlp_model.joblib"
OOD_LABEL = "OOD_INVALID"
DEFAULT_CONFIDENCE_THRESHOLD = 0.40

CATEGORY_TO_DEPARTMENT: dict[str, str] = {
    "Water Supply": "PHE - Water Supply",
    "Electricity": "Energy / DISCOM",
    "Roads & Infrastructure": "Urban Administration & Roads",
    "Ration & Public Distribution System": "Food & Civil Supplies",
    "Sanitation & Garbage": "Urban Administration & Sanitation",
    "Healthcare & Hospitals": "Public Health & Family Welfare",
    "Education & Schools": "School Education Department",
    "Police & Law and Order": "Home (Police)",
    "Land Records & Revenue": "Revenue Department",
    "Pension & Provident Fund": "Social Justice & Pension",
    "Banking & Financial Services": "Institutional Finance & Banking",
    "Employment & Labour": "Labour & Employment",
    "Municipal Certificates": "Urban Administration & Municipal Services",
    "Corruption & Bribery": "Vigilance & Anti-Corruption",
}

DEPARTMENT_ROOT_CAUSES: dict[str, str] = {
    "PHE - Water Supply": "Pipeline Leakage / Supply Disruption / Contaminated Water",
    "Energy / DISCOM": "Transformer Fault / Feeder Outage / Billing Anomaly",
    "Urban Administration & Roads": "Road Potholes / Damaged Surface / Unbarricaded Excavation",
    "Food & Civil Supplies": "PDS Shop Delay / Ration Denial / e-KYC & Card Pending",
    "Urban Administration & Sanitation": "Blocked Drain / Uncollected Municipal Waste",
    "Public Health & Family Welfare": "Doctor Absence / Medicine Shortage / Scheme Refusal",
    "School Education Department": "Teacher Vacancy / Scholarship & Book Delay",
    "Home (Police)": "Delayed FIR / Street Safety & Encroachment",
    "Revenue Department": "Land Demarcation / Khasra Mutation Pending",
    "Social Justice & Pension": "Pension Disbursement Hold / Bank Account Mismatch",
    "Institutional Finance & Banking": "KYC Block / Fraud Transaction / Passbook Delay",
    "Labour & Employment": "Minimum Wage Violation / PF-ESI Non-Compliance",
    "Urban Administration & Municipal Services": "Birth-Death-Income Certificate Issuance Delay",
    "Vigilance & Anti-Corruption": "Bribery Demand / Commission Extortion",
}

_WORD_RE = re.compile(r"[A-Za-z\u0900-\u097F]{2,}")
_REPEATED_CHAR_RE = re.compile(r"(.)\1{4,}")
_BOILERPLATE_RE = re.compile(
    r"\b(namaste sir|sir/madam|respected sir|dear officer|sadar naman|thank you|"
    r"please take urgent action|otherwise we will protest|kripya jald samadhan karein|"
    r"bahut pareshaan hain hum log|कृपया जल्द कार्रवाई करें|महोदय)\b",
    re.IGNORECASE,
)
_LOCATION_DURATION_RE = re.compile(
    r"\b(patna|lucknow|kanpur|raipur|varanasi|jaipur|nagpur|ranchi|"
    r"adhartal|madan mahal|wright town|napier town|civil lines|model town|"
    r"kotwali|gandhi nagar|shastri colony|sector \d+|ward \d+|"
    r"a month|one week|two weeks|1 hafta|2 hafte|\d+ din|\d+ days)\b",
    re.IGNORECASE,
)


def normalize_department(raw_category: str) -> str:
    """Map raw dataset category strings to canonical MP CM Helpline 181 departments."""
    cleaned = (raw_category or "").strip()
    return CATEGORY_TO_DEPARTMENT.get(cleaned, cleaned)


def clean_grievance_text(text: str) -> str:
    """Strip greeting/sign-off boilerplate and generic template duration/locality noise."""
    cleaned = _BOILERPLATE_RE.sub(" ", str(text or ""))
    cleaned = _LOCATION_DURATION_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned if cleaned else str(text or "").strip()


def _is_obviously_gibberish(text: str) -> bool:
    """Catch empty, punctuation-only, or keyboard-mash text before scoring."""
    stripped = (text or "").strip()
    if len(stripped) < 8:
        return True
    if _REPEATED_CHAR_RE.search(stripped):
        return True
    tokens = _WORD_RE.findall(stripped)
    if len(tokens) < 2:
        return True
    alpha_chars = sum(1 for ch in stripped if ch.isalpha() or ("\u0900" <= ch <= "\u097F"))
    if alpha_chars < 6 or (alpha_chars / max(len(stripped), 1)) < 0.35:
        return True
    latin_tokens = [t.lower() for t in tokens if t.isascii()]
    if latin_tokens and len(latin_tokens) == len(tokens):
        vowel_tokens = sum(1 for t in latin_tokens if any(v in t for v in "aeiouy"))
        if vowel_tokens == 0:
            return True
    return False


@lru_cache(maxsize=2)
def load_grievance_model(model_path: str | Path = DEFAULT_NLP_MODEL_PATH) -> dict[str, Any]:
    """Load and cache the calibrated bilingual grievance NLP model bundle."""
    return joblib.load(Path(model_path))


def predict_grievance(
    text: str,
    model_bundle: dict[str, Any] | None = None,
    confidence_threshold: float | None = None,
) -> dict[str, Any]:
    """Classify a Hindi/Hinglish/English grievance and reject OOD/gibberish input."""
    bundle = model_bundle or load_grievance_model()
    threshold = (
        confidence_threshold
        if confidence_threshold is not None
        else float(bundle.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD))
    )
    ood_label = bundle.get("ood_label", OOD_LABEL)

    if _is_obviously_gibberish(text):
        return {
            "is_valid_grievance": False,
            "department": ood_label,
            "root_cause": "Invalid / Gibberish Input",
            "confidence": 0.0,
            "ood_probability": 1.0,
            "rejection_reason": "Input is too short, non-linguistic, or gibberish.",
        }

    cleaned = clean_grievance_text(text)
    ood_gate = bundle["ood_gate_pipeline"]
    dept_pipeline = bundle["dept_pipeline"]
    temperature = float(bundle.get("temperature", 0.35))

    # P(valid_grievance | text) from calibrated OOD classifier
    valid_prob = float(ood_gate.predict_proba([cleaned])[0][1])
    ood_prob = 1.0 - valid_prob

    # Conditional P(department | text, valid_grievance) via temperature-scaled ComplementNB
    dept_classes = list(bundle.get("classes", dept_pipeline.classes_))
    dept_logp = dept_pipeline.predict_log_proba([cleaned])[0]
    dept_cond_probs = softmax(dept_logp / temperature)
    best_idx = int(np.argmax(dept_cond_probs))
    best_dept = dept_classes[best_idx]
    joint_confidence = float(valid_prob * dept_cond_probs[best_idx])

    if valid_prob < threshold or joint_confidence < threshold:
        reason = (
            f"Detected out-of-domain / non-grievance content (valid_prob={valid_prob:.3f})."
            if valid_prob < threshold
            else f"Confidence {joint_confidence:.3f} below threshold {threshold:.2f}."
        )
        return {
            "is_valid_grievance": False,
            "department": ood_label,
            "root_cause": "Out-of-Domain / Non-Civic Query",
            "confidence": round(joint_confidence, 4),
            "ood_probability": round(ood_prob, 4),
            "rejection_reason": reason,
        }

    root_cause_map = bundle.get("root_cause_map", DEPARTMENT_ROOT_CAUSES)
    return {
        "is_valid_grievance": True,
        "department": best_dept,
        "root_cause": root_cause_map.get(best_dept, "General Civic Grievance"),
        "confidence": round(joint_confidence, 4),
        "ood_probability": round(ood_prob, 4),
        "rejection_reason": None,
    }
