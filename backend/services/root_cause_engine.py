"""Root-cause clustering, PII-safe ML ingestion, Ping-Pong tracker & SLA escalation engine."""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy.orm import Session

from backend.models import GrievanceTicket, RootCauseCluster
from backend.services.privacy_guardrails import append_audit_log, redact_pii, sanitize_and_validate_text
from ml.grievance_nlp import _is_obviously_gibberish, predict_grievance
from ml.media_guard import haversine_km, verify_citizen_media

ROOT_DIR = Path(__file__).resolve().parent.parent.parent

MP_DISTRICT_COORDS: dict[str, tuple[float, float]] = {
    "Bhopal": (23.2599, 77.4126),
    "Indore": (22.7196, 75.8577),
    "Jabalpur": (23.1815, 79.9864),
    "Gwalior": (26.2183, 78.1828),
    "Ujjain": (23.1765, 75.7885),
    "Rewa": (24.5362, 81.3037),
    "Sagar": (23.8388, 78.7378),
    "Satna": (24.6005, 80.8322),
}

MP_DISTRICT_OFFICERS: dict[str, dict[str, tuple[str, str]]] = {
    "Bhopal": {
        "PHE - Water Supply": ("Er. Rajesh Shrivastava", "Executive Engineer (PHE Bhopal)"),
        "Energy / DISCOM": ("Er. Neha Tiwari", "DGM Operations (MPMKVVCL Bhopal)"),
        "Urban Administration & Roads": ("Er. Amitabh Verma", "City Engineer (BMC Bhopal)"),
        "Food & Civil Supplies": ("Smt. Kavita Joshi", "District Food Controller (Bhopal)"),
    },
    "Indore": {
        "PHE - Water Supply": ("Er. Saurabh Patidar", "Superintending Engineer (Narmada Project IMC)"),
        "Energy / DISCOM": ("Er. Pradeep Malviya", "Executive Engineer (MPPKVVCL Indore)"),
        "Urban Administration & Roads": ("Er. Anjali Kulkarni", "Chief Engineer Roads (IMC Indore)"),
        "Food & Civil Supplies": ("Shri Vivek Solanki", "District Supply Officer (Indore)"),
    },
    "Jabalpur": {
        "PHE - Water Supply": ("Er. Manish Dubey", "Executive Engineer (PHE Jabalpur)"),
        "Energy / DISCOM": ("Er. Ritu Thakur", "DGM (MPPoKVVCL Jabalpur)"),
        "Urban Administration & Roads": ("Er. Deepak Chouhan", "Executive Engineer (JMC Roads)"),
        "Food & Civil Supplies": ("Smt. Sunita Baghel", "Assistant Food Officer (Jabalpur)"),
    },
    "Gwalior": {
        "PHE - Water Supply": ("Er. Harish Tomar", "Executive Engineer (PHE Gwalior)"),
        "Energy / DISCOM": ("Er. Pankaj Bhadoriya", "DGM (MPMKVVCL Gwalior)"),
        "Urban Administration & Roads": ("Er. Shalini Saxena", "City Engineer (GMC Gwalior)"),
        "Food & Civil Supplies": ("Shri Arvind Kushwah", "District Supply Officer (Gwalior)"),
    },
    "Ujjain": {
        "PHE - Water Supply": ("Er. Lokesh Sharma", "Executive Engineer (PHE Ujjain)"),
        "Energy / DISCOM": ("Er. Meenakshi Parmar", "EE (MPPKVVCL Ujjain)"),
        "Urban Administration & Roads": ("Er. Vikram Rathore", "Executive Engineer (UMC Ujjain)"),
        "Food & Civil Supplies": ("Smt. Pooja Chouhan", "District Food Officer (Ujjain)"),
    },
}

_STOPWORDS = {
    "the", "and", "for", "with", "this", "that", "from", "have", "been", "not", "are", "was",
    "mein", "hai", "hain", "nahi", "nhi", "se", "ke", "ki", "ka", "ko", "par", "aur", "bhi",
    "rah", "raha", "rahi", "rahe", "ho", "gaya", "gayi", "din", "days", "week", "month",
    "sir", "madam", "please", "urgent", "action", "area", "ward", "kya", "kar", "karwaye",
    "हैं", "है", "नहीं", "में", "से", "के", "की", "का", "को", "पर", "और", "भी", "रहा", "रही", "रहे",
    "गया", "गई", "कृपया", "महोदय", "दिन", "पिछले", "हमारे", "इलाके", "जल्दी", "कार्रवाई", "करें",
}

_HINGLISH_MARKERS = {
    "mein", "hai", "hain", "nahi", "paani", "pani", "bijli", "sadak", "gaddha", "gaddhe",
    "ration", "dukan", "kharab", "band", "kripya", "jald", "samadhan", "pareshaan", "din", "hafta",
}

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_TOKEN_RE = re.compile(r"[A-Za-z0-9\u0900-\u097F]{3,}")

_TAXONOMY_RULES: dict[str, list[tuple[tuple[str, ...], str, str]]] = {
    "PHE - Water Supply": [
        (("leak", "फूटी", "burst", "pipe", "पाइपलाइन", "ganda", "dirty", "contaminated", "बदबूदार", "sewage"),
         "Pipeline Leakage & Water Contamination",
         "Deploy PHE mobile leak-repair squad, isolate contaminated feeder branch, and conduct chlorine residual testing."),
        (("handpump", "हैंडपंप", "borewell", "बोरवेल", "motor", "मोटर"),
         "Handpump / Borewell Mechanical Failure",
         "Dispatch rural/urban PHE mechanical riser unit for motor rewinding or cylinder replacement within 48 hours."),
        (("pressure", "tank", "टंकी", "tanker", "टैंकर", "shortage", "किल्लत", "supply"),
         "Distribution Pressure & Supply Deficit",
         "Audit zonal valve scheduling, deploy emergency water tankers, and balance overhead tank pumping hours."),
    ],
    "Energy / DISCOM": [
        (("transformer", "ट्रांसफार्मर", "blast", "burnt", "जला", "blackout", "gul", "outage"),
         "Distribution Transformer Failure & Outage",
         "Dispatch DISCOM sub-division crane for transformer replacement and perform feeder load-balancing audit."),
        (("wire", "तार", "pole", "खंभा", "spark", "loose", "current", "करंट"),
         "Overhead Line Hazard & Loose Conductors",
         "Schedule immediate safety shutdown, tighten sagging LT/11kV conductors, and replace damaged insulators."),
        (("bill", "बिल", "meter", "मीटर", "reading", "fluctuation", "voltage"),
         "Metering Anomaly & Voltage Fluctuation",
         "Inspect smart meter calibration, issue provisional bill hold, and stabilize distribution tap changer."),
    ],
    "Urban Administration & Roads": [
        (("pothole", "gaddha", "gaddhe", "गड्ढे", "गड्ढा", "asphalt", "डामर", "ukhad", "उखड़", "resurfacing", "surface", "collapsed", "collapse", "sadak", "सड़क"),
         "Carriageway Potholes & Asphalt Deterioration",
         "Deploy hot-mix patching crew, mark hazard barricades, and inspect contractor bitumen quality compliance."),
        (("drain", "नाली", "culvert", "पुलिया", "waterlogging", "जलभराव", "divider"),
         "Stormwater Drain / Culvert Collapse",
         "Desilt blocked storm drains, reconstruct damaged culvert slab, and clear road carriageway stagnation."),
        (("streetlight", "लाइट", "स्ट्रीट", "footpath", "encroachment"),
         "Streetlight Outage & Corridor Safety",
         "Replace faulty LED streetlight drivers and clear pedestrian right-of-way obstructions."),
    ],
    "Food & Civil Supplies": [
        (("ekyc", "e-kyc", "ई-केवाईसी", "card", "कार्ड", "pending", "samagra", "bpl", "nfsa"),
         "Ration Card / e-KYC Beneficiary Pendency",
         "Organize ward-level e-KYC & Samagra verification camp and clear pending NFSA inclusion queue."),
        (("dealer", "डीलर", "कोटेदार", "कम", "weigh", "तौल", "black", "mpos", "अंगूठा", "closed", "खुलती"),
         "Fair Price Shop Irregularity & Weighing Dispute",
         "Conduct surprise Food Inspector MPOS stock audit, verify electronic weighing logs, and restore ration distribution."),
    ],
}


def resolve_upload_dir(subdir: str = "citizen") -> Path:
    """Resolve media upload folder, using /tmp when running on Vercel."""
    base = Path("/tmp/samadhansetu_uploads") if os.getenv("VERCEL") == "1" else (ROOT_DIR / "uploads")
    target = base / subdir
    target.mkdir(parents=True, exist_ok=True)
    return target


def detect_language(text: str) -> str:
    """Detect Devanagari Hindi ('hi'), Hinglish ('hi-Latn'), or English ('en')."""
    dev_chars = len(_DEVANAGARI_RE.findall(text or ""))
    if dev_chars >= 5:
        return "hi"
    tokens = {tok.lower() for tok in _TOKEN_RE.findall(text or "")}
    if len(tokens & _HINGLISH_MARKERS) >= 2:
        return "hi-Latn"
    return "en"


def extract_keywords(texts: list[str], top_k: int = 6) -> list[str]:
    """Extract top explainable keywords across a cluster's grievances."""
    counts: dict[str, int] = {}
    for text in texts:
        for tok in _TOKEN_RE.findall(text):
            low = tok.lower()
            if low in _STOPWORDS or low.isdigit():
                continue
            counts[low] = counts.get(low, 0) + 1
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [kw for kw, _ in ranked[:top_k]]


def infer_taxonomy_and_recommendation(department: str, text: str, default_root_cause: str) -> tuple[str, str]:
    """Infer granular root-cause taxonomy and preventive recommendation for MP 181."""
    lower = (text or "").lower()
    for keywords, taxonomy, recommendation in _TAXONOMY_RULES.get(department, []):
        if any(kw in lower for kw in keywords):
            return taxonomy, recommendation
    return (
        default_root_cause,
        f"Conduct field inspection in affected ward by {department} nodal engineer and implement preventive remediation.",
    )


_VISUAL_TO_CANONICAL_DEPT: dict[str, str] = {
    "Nagar Nigam (Urban Admin)": "Urban Administration & Roads",
    "PHE - Water Supply": "PHE - Water Supply",
    "Energy / DISCOM": "Energy / DISCOM",
    "Food & Civil Supplies": "Food & Civil Supplies",
}

_EXPLICIT_SPAM_KEYWORDS = ("bitcoin", "lottery", "crypto", "telegram", "ipl", "recipe", "movie", "iphone")


def nearest_mp_district_ward(lat: float | None, lon: float | None, fallback_district: str, fallback_ward: str) -> tuple[str, str]:
    """Resolve nearest MP pilot district and ward label from GPS coordinates."""
    if lat is None or lon is None:
        return fallback_district, f"{fallback_ward}, {fallback_district}"
    best_dist = fallback_district
    best_km = float("inf")
    for dist_name, (dlat, dlon) in MP_DISTRICT_COORDS.items():
        km = haversine_km(lat, lon, dlat, dlon)
        if km < best_km:
            best_km = km
            best_dist = dist_name
    resolved_district = best_dist if (fallback_district == "AUTO" or best_km <= 35.0) else fallback_district
    return resolved_district, f"{fallback_ward}, {resolved_district} (GPS {lat:.4f}, {lon:.4f})"


def resolve_ward_coords(district: str, ward_lat: float | None, ward_lon: float | None) -> tuple[float, float]:
    """Return explicit ward coordinates or fall back to MP pilot district centroid."""
    if ward_lat is not None and ward_lon is not None:
        return float(ward_lat), float(ward_lon)
    return MP_DISTRICT_COORDS.get(district, (23.2599, 77.4126))


_SEEDED_OFFICER_IDS: dict[tuple[str, str], str] = {
    ("Bhopal", "Urban Administration & Roads"): "OFF-NN-BHO",
    ("Bhopal", "PHE - Water Supply"): "OFF-PHE-BHO",
    ("Indore", "Urban Administration & Roads"): "OFF-NN-IND",
    ("Jabalpur", "Energy / DISCOM"): "OFF-DIS-JAB",
    ("Gwalior", "Food & Civil Supplies"): "OFF-FCS-GWA",
    ("Ujjain", "Urban Administration & Roads"): "OFF-NN-UJJ",
}


def assign_officer(district: str, department: str) -> tuple[str, str]:
    """Look up district-department field officer or generate a default MP nodal assignment."""
    dept_map = MP_DISTRICT_OFFICERS.get(district, {})
    if department in dept_map:
        return dept_map[department]
    return (f"Nodal Officer ({district})", f"District Grievance Officer - {department}")


def resolve_officer_id(district: str, department: str) -> str:
    """Resolve official seeded MP Officer ID or deterministic district-department code."""
    return _SEEDED_OFFICER_IDS.get((district, department), f"OFF-{department[:3].upper()}-{district[:3].upper()}")


def default_sla_hours(department: str) -> int:
    """Return 72h SLA for essential utilities/safety and 96h SLA for general civic infrastructure."""
    if department in {"PHE - Water Supply", "Energy / DISCOM", "Public Health & Family Welfare", "Home (Police)"}:
        return 72
    return 96


def _build_reconstruction_recommendation(department: str) -> str:
    """Return full-stretch capital reconstruction directive for high-density hotspot clusters."""
    if department == "Urban Administration & Roads":
        return (
            "HIGH ALERT: Recurring road failures detected across stretch — escalate directly to "
            "Senior Govt / PWD & CM Helpline 181 State Cell for full-road reconstruction instead of temporary patchwork."
        )
    if department == "PHE - Water Supply":
        return (
            "HIGH ALERT: Recurring main pipeline failures detected across stretch — escalate directly to "
            "Senior Govt / PHE Chief Engineer & CM Helpline 181 State Cell for full main-line replacement instead of temporary patch clamping."
        )
    return (
        "HIGH ALERT: Recurring systemic infrastructure failures detected across stretch — escalate directly to "
        "Senior State Govt & CM Helpline 181 Monitoring Queue for capital infrastructure overhaul instead of temporary patchwork."
    )


def evaluate_high_alert_hotspot(
    db: Session,
    cluster: RootCauseCluster,
    actor_role: str = "HOTSPOT_MONITOR",
) -> bool:
    """Promote dense repeat clusters (>= 5 tickets or >= 4 repeats) to Direct State Govt High Alert."""
    if cluster.ticket_count < 5 and cluster.repeat_count < 4:
        return False

    newly_promoted = not bool(cluster.high_alert_hotspot)
    cluster.high_alert_hotspot = True
    cluster.govt_fast_track_tier = "DIRECT_STATE_GOVT_HIGH_ALERT"
    cluster.preventive_recommendation = _build_reconstruction_recommendation(cluster.department)
    cluster.assigned_officer_role = "Senior State Govt / PWD & CM-181 Monitoring Cell"

    if newly_promoted:
        notice = (
            f"[{datetime.now(timezone.utc).isoformat()}] HIGH-DENSITY HOTSPOT ({cluster.ticket_count} tickets, "
            f"{cluster.repeat_count} repeats): Dispatched direct advisory alert to Senior State Govt & "
            f"CM Helpline 181 Monitoring Queue for full-stretch capital reconstruction."
        )
        cluster.escalation_log = f"{cluster.escalation_log}\n{notice}".strip() if cluster.escalation_log else notice
        db.commit()
        db.refresh(cluster)
        append_audit_log(
            db=db,
            actor_role=actor_role,
            action_type="HIGH_ALERT_CAPITAL_RECONSTRUCTION",
            target_uid=cluster.cluster_uid,
            payload_dict={
                "district": cluster.district,
                "block_ward": cluster.block_ward,
                "department": cluster.department,
                "ticket_count": cluster.ticket_count,
                "repeat_count": cluster.repeat_count,
                "govt_fast_track_tier": cluster.govt_fast_track_tier,
                "advisory_only": True,
                "automated_punitive_action": False,
            },
        )
    return newly_promoted


def _compute_cluster_similarity(incoming_text: str, cluster_texts: list[str]) -> float:
    """Compute max TF-IDF cosine similarity between incoming grievance and cluster texts."""
    if not cluster_texts:
        return 0.0
    combined_cluster_doc = " ".join(cluster_texts)
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        token_pattern=r"(?u)[A-Za-z0-9\u0900-\u097F_]{2,}",
    )
    try:
        mat = vectorizer.fit_transform([incoming_text, combined_cluster_doc])
        sim = float(cosine_similarity(mat[0:1], mat[1:2])[0, 0])
        return sim
    except ValueError:
        return 0.0


def ingest_grievance(
    db: Session,
    text: str,
    district: str = "Bhopal",
    block_ward: str = "Ward 12",
    ward_lat: float | None = None,
    ward_lon: float | None = None,
    claimed_lat: float | None = None,
    claimed_lon: float | None = None,
    captured_at: str | datetime | None = None,
    media_file_path: str | Path | None = None,
    keyframe_file_path: str | Path | None = None,
    reopen_count: int = 0,
    actor_role: str = "CITIZEN_PORTAL",
    require_live_video: bool = False,
) -> dict[str, Any]:
    """Ingest, sanitize XSS, redact PII, validate via Engines A & B, and cluster a citizen grievance."""
    district = sanitize_and_validate_text(district, max_length=128, field_name="district")
    block_ward = sanitize_and_validate_text(block_ward, max_length=128, field_name="block_ward")
    district, gps_locked_ward = nearest_mp_district_ward(claimed_lat, claimed_lon, district, block_ward)

    if require_live_video and media_file_path is None:
        raise HTTPException(
            status_code=422,
            detail="A 5–10 second live video of the issue is required",
        )

    # Engine B Media Verification runs FIRST when media is attached:
    # never allow valid citizen text to bypass rejected selfie / non-civic / synthetic media.
    resolved_wlat, resolved_wlon = resolve_ward_coords(district, ward_lat, ward_lon)
    media_status = "NO_MEDIA"
    media_phash: str | None = None
    media_evidence_path: str | None = None
    media_report: dict[str, Any] | None = None

    if media_file_path is not None:
        existing_phashes = [
            row[0]
            for row in db.query(GrievanceTicket.media_phash)
            .filter(GrievanceTicket.media_phash.isnot(None))
            .all()
        ]
        media_report = verify_citizen_media(
            media_path=media_file_path,
            ward_lat=resolved_wlat,
            ward_lon=resolved_wlon,
            claimed_lat=claimed_lat if claimed_lat is not None else resolved_wlat,
            claimed_lon=claimed_lon if claimed_lon is not None else resolved_wlon,
            captured_at=captured_at,
            existing_phashes=existing_phashes,
            keyframe_image=keyframe_file_path,
        )
        if not media_report["is_valid"]:
            raise HTTPException(
                status_code=422,
                detail={
                    "error": media_report["status"],
                    "message": media_report["reason"],
                    "media_verification": media_report,
                },
            )
        if require_live_video and media_report.get("media_type") != "video":
            raise HTTPException(
                status_code=422,
                detail="A 5–10 second live video of the issue is required",
            )
        media_status = media_report["status"]
        media_phash = media_report["phash"]
        media_evidence_path = str(media_file_path)

    sanitized_text = sanitize_and_validate_text(
        text, allow_empty=(media_file_path is not None), field_name="text"
    )
    redacted_text, masked_entities = redact_pii(sanitized_text)

    nlp_result = predict_grievance(redacted_text) if redacted_text else {"is_valid_grievance": False, "rejection_reason": "No text provided."}
    low_text = redacted_text.lower()
    explicit_spam = bool(redacted_text) and (
        _is_obviously_gibberish(redacted_text) or any(k in low_text for k in _EXPLICIT_SPAM_KEYWORDS)
    )

    if not nlp_result["is_valid_grievance"]:
        # Allow verified citizen media with empty/minimal caption to route via Engine B visual detector
        if media_report is not None and not explicit_spam and media_report.get("suggested_department"):
            vis_dept = media_report["suggested_department"]
            department = _VISUAL_TO_CANONICAL_DEPT.get(vis_dept, vis_dept)
            auto_detected_department = vis_dept
            nlp_confidence = max(float(media_report.get("civic_score", 0.70)), 0.55)
            default_rc = media_report.get("detected_visual_category", "Civic Infrastructure Issue")
            if not redacted_text:
                redacted_text = f"Visual citizen report: {default_rc}"
        else:
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "INVALID_OR_OOD_GRIEVANCE",
                    "message": nlp_result["rejection_reason"] or "Submitted text is not a valid civic grievance.",
                    "nlp": nlp_result,
                },
            )
    else:
        department = nlp_result["department"]
        auto_detected_department = department
        nlp_confidence = nlp_result["confidence"]
        default_rc = nlp_result["root_cause"]
        # When verified civic video (or short-caption photo) is inspected by civic_vision_classifier.joblib,
        # route directly to the visually predicted category's responsible department & ward officer.
        if (
            media_report is not None
            and media_report.get("suggested_department")
            and (require_live_video or media_report.get("media_type") == "video" or len(redacted_text.split()) <= 5)
        ):
            vis_dept = media_report["suggested_department"]
            department = _VISUAL_TO_CANONICAL_DEPT.get(vis_dept, vis_dept)
            auto_detected_department = vis_dept

    detected_visual_category = (
        media_report["detected_visual_category"]
        if media_report is not None
        else "Text-Derived Civic Issue"
    )
    taxonomy_category, preventive_rec = infer_taxonomy_and_recommendation(
        department, redacted_text, default_rc
    )
    lang = detect_language(redacted_text)

    # Match against existing clusters in same (district, department) within 30 days
    cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=30)
    candidates = (
        db.query(RootCauseCluster)
        .filter(
            RootCauseCluster.district == district,
            RootCauseCluster.department == department,
            RootCauseCluster.created_at >= cutoff,
            RootCauseCluster.intervention_status != "ACTION_CLOSED",
        )
        .all()
    )

    matched_cluster: RootCauseCluster | None = None
    best_similarity = 0.0
    for cand in candidates:
        cand_texts = [cand.root_cause_summary] + [t.redacted_text for t in cand.tickets]
        sim = _compute_cluster_similarity(redacted_text, cand_texts)
        same_ward_taxonomy = (
            cand.block_ward.strip().lower() == block_ward.strip().lower()
            and cand.taxonomy_category == taxonomy_category
        )
        if sim >= 0.65 or same_ward_taxonomy:
            score = max(sim, 0.70 if same_ward_taxonomy else 0.0)
            if score > best_similarity:
                best_similarity = score
                matched_cluster = cand

    is_repeat = matched_cluster is not None or reopen_count > 0
    if matched_cluster is None:
        officer_name, officer_role = assign_officer(district, department)
        keywords = extract_keywords([redacted_text])
        summary = f"{taxonomy_category} reported in {block_ward}, {district}: {redacted_text[:180]}"
        matched_cluster = RootCauseCluster(
            cluster_uid=f"CLU-{district[:3].upper()}-{uuid.uuid4().hex[:6].upper()}",
            district=district,
            block_ward=block_ward,
            department=department,
            taxonomy_category=taxonomy_category,
            root_cause_summary=summary,
            explainable_keywords_json=json.dumps(keywords, ensure_ascii=False),
            preventive_recommendation=preventive_rec,
            ticket_count=1,
            repeat_count=1 if reopen_count > 0 else 0,
            bounce_alert=False,
            assigned_officer_name=officer_name,
            assigned_officer_role=officer_role,
            sla_deadline_hours=default_sla_hours(department),
            hours_elapsed=0.0,
            sla_status="ON_TRACK",
            intervention_status="PENDING_REVIEW",
        )
        db.add(matched_cluster)
        db.flush()
    else:
        matched_cluster.ticket_count += 1
        matched_cluster.repeat_count += 1
        all_texts = [t.redacted_text for t in matched_cluster.tickets] + [redacted_text]
        matched_cluster.explainable_keywords_json = json.dumps(extract_keywords(all_texts), ensure_ascii=False)
        matched_cluster.updated_at = datetime.now(timezone.utc).replace(tzinfo=None)

    ticket_uid = f"CM181-{district[:3].upper()}-{uuid.uuid4().hex[:8].upper()}"
    ticket = GrievanceTicket(
        ticket_uid=ticket_uid,
        redacted_text=redacted_text,
        language_detected=lang,
        department=department,
        taxonomy_category=taxonomy_category,
        district=district,
        block_ward=block_ward,
        latitude=claimed_lat if claimed_lat is not None else resolved_wlat,
        longitude=claimed_lon if claimed_lon is not None else resolved_wlon,
        reopen_count=reopen_count,
        is_repeat=is_repeat,
        transfer_bounce_count=0,
        transfer_history_json="[]",
        media_status=media_status,
        media_phash=media_phash,
        media_evidence_path=media_evidence_path,
        cluster_id=matched_cluster.id,
    )
    db.add(ticket)
    db.commit()
    db.refresh(ticket)
    db.refresh(matched_cluster)

    append_audit_log(
        db=db,
        actor_role=actor_role,
        action_type="INGEST_GRIEVANCE",
        target_uid=ticket.ticket_uid,
        payload_dict={
            "department": department,
            "auto_detected_department": auto_detected_department,
            "detected_visual_category": detected_visual_category,
            "taxonomy_category": taxonomy_category,
            "confidence": nlp_confidence,
            "cluster_uid": matched_cluster.cluster_uid,
            "is_repeat": is_repeat,
            "pii_masked_count": len(masked_entities),
            "media_status": media_status,
        },
    )

    evaluate_high_alert_hotspot(db, matched_cluster, actor_role=actor_role)

    officer_id = resolve_officer_id(district, department)

    return {
        "ticket_uid": ticket.ticket_uid,
        "cluster_uid": matched_cluster.cluster_uid,
        "cluster_id": matched_cluster.id,
        "redacted_text": ticket.redacted_text,
        "masked_entities": masked_entities,
        "language_detected": lang,
        "department": department,
        "auto_detected_department": auto_detected_department,
        "detected_visual_category": detected_visual_category,
        "visual_confidence": round(float(media_report.get("visual_confidence", 0.0)), 4) if media_report else None,
        "gps_locked_ward": gps_locked_ward,
        "sla_deadline_hours": matched_cluster.sla_deadline_hours,
        "assigned_officer_name": matched_cluster.assigned_officer_name,
        "assigned_officer_role": matched_cluster.assigned_officer_role,
        "assigned_officer": {
            "officer_id": officer_id,
            "name": matched_cluster.assigned_officer_name,
            "designation": matched_cluster.assigned_officer_role,
            "department": auto_detected_department,
            "sla_hours": matched_cluster.sla_deadline_hours,
        },
        "high_alert_hotspot": bool(matched_cluster.high_alert_hotspot),
        "govt_fast_track_tier": matched_cluster.govt_fast_track_tier,
        "taxonomy_category": taxonomy_category,
        "confidence": nlp_confidence,
        "is_repeat": is_repeat,
        "cluster_ticket_count": matched_cluster.ticket_count,
        "cluster_repeat_count": matched_cluster.repeat_count,
        "media_status": media_status,
        "media_phash": media_phash,
        "media_verification": media_report,
        "advisory_only": True,
    }


def transfer_ticket(
    db: Session,
    ticket_uid: str,
    to_department: str,
    reason: str = "Jurisdiction reassignment requested",
    actor_role: str = "DEPARTMENT_OFFICER",
) -> dict[str, Any]:
    """Track inter-departmental transfers and trigger bounce_alert when bounces >= 2."""
    ticket = db.query(GrievanceTicket).filter(GrievanceTicket.ticket_uid == ticket_uid).first()
    if not ticket:
        raise HTTPException(status_code=404, detail=f"Grievance ticket '{ticket_uid}' not found.")

    from_dept = ticket.department
    history = json.loads(ticket.transfer_history_json or "[]")
    history.append(
        {
            "from_dept": from_dept,
            "to_dept": to_department,
            "reason": reason,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )

    ticket.transfer_history_json = json.dumps(history, ensure_ascii=False)
    ticket.transfer_bounce_count += 1
    ticket.department = to_department

    bounce_alert_triggered = False
    cluster = ticket.cluster
    if ticket.transfer_bounce_count >= 2 and cluster is not None:
        cluster.bounce_alert = True
        cluster.assigned_officer_role = "Joint Inter-Departmental Nodal Officer (ADM)"
        if "Joint Inter-Departmental Nodal Officer" not in cluster.preventive_recommendation:
            cluster.preventive_recommendation = (
                f"{cluster.preventive_recommendation} "
                "[PING-PONG ALERT: Recommend Joint Inter-Departmental Nodal Officer review to resolve boundary dispute.]"
            )
        cluster.updated_at = datetime.now(timezone.utc).replace(tzinfo=None)
        bounce_alert_triggered = True

    db.commit()
    db.refresh(ticket)
    if cluster is not None:
        db.refresh(cluster)

    append_audit_log(
        db=db,
        actor_role=actor_role,
        action_type="INTER_DEPT_TRANSFER",
        target_uid=ticket.ticket_uid,
        payload_dict={
            "from_dept": from_dept,
            "to_dept": to_department,
            "transfer_bounce_count": ticket.transfer_bounce_count,
            "bounce_alert": bounce_alert_triggered,
            "cluster_uid": cluster.cluster_uid if cluster else None,
        },
    )

    return {
        "ticket_uid": ticket.ticket_uid,
        "from_department": from_dept,
        "current_department": ticket.department,
        "transfer_bounce_count": ticket.transfer_bounce_count,
        "bounce_alert": bool(cluster.bounce_alert) if cluster else bounce_alert_triggered,
        "cluster_uid": cluster.cluster_uid if cluster else None,
        "recommended_role": cluster.assigned_officer_role if cluster else None,
        "transfer_history": history,
    }


def evaluate_sla_sweep(db: Session, actor_role: str = "SLA_MONITOR_SCHEDULER") -> dict[str, Any]:
    """Evaluate 72-96 hr SLA deadlines across active clusters and escalate breached clusters."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    active_clusters = (
        db.query(RootCauseCluster)
        .filter(RootCauseCluster.intervention_status != "ACTION_CLOSED")
        .all()
    )

    escalated_uids: list[str] = []
    warning_uids: list[str] = []
    on_track_uids: list[str] = []

    for cluster in active_clusters:
        age_hours = (now - cluster.created_at).total_seconds() / 3600.0
        effective_hours = round(max(float(cluster.hours_elapsed or 0.0), age_hours), 2)
        cluster.hours_elapsed = effective_hours

        if effective_hours >= float(cluster.sla_deadline_hours):
            cluster.sla_status = "ESCALATED_TO_CM_HELPLINE"
            cluster.escalation_log = (
                f"[{datetime.now(timezone.utc).isoformat()}] SLA BREACH ({effective_hours:.1f}h >= "
                f"{cluster.sla_deadline_hours}h): Advisory escalation notice dispatched to CM Helpline 181 "
                f"State Monitoring Cell for human review. (Zero automated punitive action.)"
            )
            escalated_uids.append(cluster.cluster_uid)
        elif effective_hours >= 48.0:
            cluster.sla_status = "WARNING_48H"
            warning_uids.append(cluster.cluster_uid)
        else:
            cluster.sla_status = "ON_TRACK"
            on_track_uids.append(cluster.cluster_uid)

    db.commit()

    summary = {
        "evaluated_clusters": len(active_clusters),
        "escalated_count": len(escalated_uids),
        "warning_48h_count": len(warning_uids),
        "on_track_count": len(on_track_uids),
        "escalated_clusters": escalated_uids,
        "advisory_only": True,
        "automated_punitive_action": False,
    }
    append_audit_log(
        db=db,
        actor_role=actor_role,
        action_type="SLA_ESCALATION_SWEEP",
        target_uid="SYSTEM_SLA_ENGINE",
        payload_dict=summary,
    )
    return summary
