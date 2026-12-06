"""Officer review workflow, MP pilot seeding, and analytics/KPI services."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from sqlalchemy.orm import Session

from backend.models import GrievanceTicket, RootCauseCluster
from backend.services.auth_and_officers import SEEDED_OFFICERS
from backend.services.privacy_guardrails import append_audit_log, sanitize_and_validate_text
from backend.services.root_cause_engine import (
    MP_DISTRICT_COORDS,
    extract_keywords,
    resolve_officer_id,
)
from ml.media_guard import verify_officer_resolution_media

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
METRICS_PATH = ROOT_DIR / "ml" / "models" / "metrics.json"


def _serialize_cluster(c: RootCauseCluster) -> dict[str, Any]:
    """Convert RootCauseCluster ORM row into JSON-serializable API dictionary."""
    return {
        "id": c.id,
        "cluster_uid": c.cluster_uid,
        "district": c.district,
        "block_ward": c.block_ward,
        "department": c.department,
        "taxonomy_category": c.taxonomy_category,
        "root_cause_summary": c.root_cause_summary,
        "explainable_keywords": json.loads(c.explainable_keywords_json or "[]"),
        "preventive_recommendation": c.preventive_recommendation,
        "ticket_count": c.ticket_count,
        "repeat_count": c.repeat_count,
        "bounce_alert": bool(c.bounce_alert),
        "high_alert_hotspot": bool(c.high_alert_hotspot),
        "govt_fast_track_tier": c.govt_fast_track_tier or "STANDARD_WARD",
        "assigned_officer_name": c.assigned_officer_name,
        "assigned_officer_role": c.assigned_officer_role,
        "sla_deadline_hours": c.sla_deadline_hours,
        "hours_elapsed": round(float(c.hours_elapsed or 0.0), 2),
        "sla_status": c.sla_status,
        "escalation_log": c.escalation_log,
        "intervention_status": c.intervention_status,
        "officer_notes": c.officer_notes,
        "before_after_verified": bool(c.before_after_verified),
        "ticket_uids": [t.ticket_uid for t in c.tickets],
        "created_at": c.created_at.isoformat() if c.created_at else None,
        "updated_at": c.updated_at.isoformat() if c.updated_at else None,
        "advisory_only": True,
    }


def _high_alert_road_spec(now: datetime) -> dict[str, Any]:
    """Return pre-seeded High-Density Bhopal road hotspot cluster specification."""
    return {
        "cluster_uid": "CLU-BHO-1099",
        "district": "Bhopal",
        "block_ward": "Hoshangabad Road Stretch Ward 45",
        "department": "Urban Administration & Roads",
        "taxonomy_category": "Carriageway Potholes & Asphalt Deterioration",
        "root_cause_summary": "7 recurring carriageway cave-ins and deep potholes along 1.8 km Hoshangabad Road Stretch Ward 45 despite repeated temporary patchwork.",
        "preventive_recommendation": "HIGH ALERT: Recurring road failures detected across stretch — escalate directly to Senior Govt / PWD & CM Helpline 181 State Cell for full-road reconstruction instead of temporary patchwork.",
        "assigned_officer_name": "Er. Amitabh Verma",
        "assigned_officer_role": "Senior State Govt / PWD & CM-181 Monitoring Cell",
        "sla_deadline_hours": 96,
        "hours_elapsed": 64.0,
        "sla_status": "WARNING_48H",
        "escalation_log": f"[{now.isoformat()}] HIGH-DENSITY HOTSPOT (7 tickets, 6 repeats): Dispatched direct advisory alert to Senior State Govt & CM Helpline 181 Monitoring Queue for full-road reconstruction.",
        "intervention_status": "PENDING_REVIEW",
        "officer_notes": None,
        "bounce_alert": False,
        "high_alert_hotspot": True,
        "govt_fast_track_tier": "DIRECT_STATE_GOVT_HIGH_ALERT",
        "before_after_verified": False,
        "created_days_ago": 3,
        "tickets": [
            ("CM181-BHO-H091", "भोपाल होशंगाबाद रोड वार्ड 45 में मुख्य सड़क पर बार-बार गहरे गड्ढे हो रहे हैं, पैचवर्क उखड़ गया है।", "hi", False, 0, 3),
            ("CM181-BHO-H092", "Hoshangabad Road Ward 45 mein road patch fir se ukhad gaya hai, deep potholes causing accidents.", "hi-Latn", True, 0, 3),
            ("CM181-BHO-H093", "Recurring severe potholes and broken asphalt along Hoshangabad Road Stretch Ward 45 Bhopal.", "en", True, 0, 2),
            ("CM181-BHO-H094", "होशंगाबाद रोड वार्ड 45 के पूरे स्ट्रेच पर डामर सड़क टूट गई है, नई सड़क निर्माण की आवश्यकता है।", "hi", True, 0, 2),
            ("CM181-BHO-H095", "Bhopal Hoshangabad Road Stretch Ward 45 road surface collapsed again after rain.", "en", True, 0, 1),
            ("CM181-BHO-H096", "Hoshangabad Road Ward 45 mein sadak par gaddhe aur jalbharav se daily traffic jam ho raha hai.", "hi-Latn", True, 0, 1),
            ("CM181-BHO-H097", "Repeated pothole failures on Hoshangabad Road Stretch Ward 45 need full road reconstruction.", "en", True, 0, 0),
        ],
    }


def _insert_cluster_spec(db: Session, spec: dict[str, Any], now: datetime) -> RootCauseCluster:
    """Insert a seeded RootCauseCluster and its GrievanceTicket rows."""
    lat, lon = MP_DISTRICT_COORDS.get(spec["district"], (23.2599, 77.4126))
    texts = [t[1] for t in spec["tickets"]]
    repeats = sum(1 for t in spec["tickets"] if t[3])
    created_at = now - timedelta(days=spec["created_days_ago"])

    cluster = RootCauseCluster(
        cluster_uid=spec["cluster_uid"],
        district=spec["district"],
        block_ward=spec["block_ward"],
        department=spec["department"],
        taxonomy_category=spec["taxonomy_category"],
        root_cause_summary=spec["root_cause_summary"],
        explainable_keywords_json=json.dumps(extract_keywords(texts), ensure_ascii=False),
        preventive_recommendation=spec["preventive_recommendation"],
        ticket_count=len(texts),
        repeat_count=repeats,
        bounce_alert=spec["bounce_alert"],
        high_alert_hotspot=spec.get("high_alert_hotspot", False),
        govt_fast_track_tier=spec.get("govt_fast_track_tier", "STANDARD_WARD"),
        assigned_officer_name=spec["assigned_officer_name"],
        assigned_officer_role=spec["assigned_officer_role"],
        sla_deadline_hours=spec["sla_deadline_hours"],
        hours_elapsed=spec["hours_elapsed"],
        sla_status=spec["sla_status"],
        escalation_log=spec.get("escalation_log"),
        intervention_status=spec["intervention_status"],
        officer_notes=spec.get("officer_notes"),
        before_after_verified=spec["before_after_verified"],
        created_at=created_at,
        updated_at=now,
    )
    db.add(cluster)
    db.flush()

    for uid, text, lang, is_rep, bounces, days_ago in spec["tickets"]:
        hist = (
            [
                {"from_dept": "Urban Administration & Roads", "to_dept": "PHE - Water Supply", "reason": "Drainage jurisdiction check"},
                {"from_dept": "PHE - Water Supply", "to_dept": "Urban Administration & Roads", "reason": "Storm culvert belongs to municipal roads"},
            ]
            if bounces >= 2
            else []
        )
        ticket = GrievanceTicket(
            ticket_uid=uid,
            redacted_text=text,
            language_detected=lang,
            department=spec["department"],
            taxonomy_category=spec["taxonomy_category"],
            district=spec["district"],
            block_ward=spec["block_ward"],
            latitude=lat,
            longitude=lon,
            reopen_count=1 if is_rep else 0,
            is_repeat=is_rep,
            transfer_bounce_count=bounces,
            transfer_history_json=json.dumps(hist, ensure_ascii=False),
            media_status="NO_MEDIA",
            cluster_id=cluster.id,
            created_at=now - timedelta(days=days_ago),
        )
        db.add(ticket)
    return cluster


def seed_pilot_data(db: Session) -> bool:
    """Seed realistic 5-district MP CM Helpline 181 pilot clusters if DB is empty."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    if db.query(RootCauseCluster).count() > 0:
        # Ensure High-Alert hotspot cluster exists even on pre-existing Phase-2 DBs
        if not db.query(RootCauseCluster).filter(RootCauseCluster.cluster_uid == "CLU-BHO-1099").first():
            spec = _high_alert_road_spec(now)
            _insert_cluster_spec(db, spec, now)
            db.commit()
            append_audit_log(
                db=db,
                actor_role="SYSTEM_BOOTSTRAP",
                action_type="HIGH_ALERT_CAPITAL_RECONSTRUCTION",
                target_uid="CLU-BHO-1099",
                payload_dict={"district": "Bhopal", "ticket_count": 7, "govt_fast_track_tier": "DIRECT_STATE_GOVT_HIGH_ALERT"},
            )
        return False

    clusters_spec = [
        {
            "cluster_uid": "CLU-BHO-1001",
            "district": "Bhopal",
            "block_ward": "Kolar Road Ward 80",
            "department": "PHE - Water Supply",
            "taxonomy_category": "Pipeline Leakage & Water Contamination",
            "root_cause_summary": "Recurring Narmada feeder pipeline leakage mixing drain water into household taps across Kolar Road Ward 80.",
            "preventive_recommendation": "Deploy PHE mobile leak-repair squad, isolate contaminated feeder branch, and conduct chlorine residual testing.",
            "assigned_officer_name": "Er. Rajesh Shrivastava",
            "assigned_officer_role": "Executive Engineer (PHE Bhopal)",
            "sla_deadline_hours": 72,
            "hours_elapsed": 18.5,
            "sla_status": "ON_TRACK",
            "intervention_status": "ACCEPTED",
            "officer_notes": "Inspection team mobilized with pressure gauge and chlorination kit.",
            "bounce_alert": False,
            "before_after_verified": False,
            "created_days_ago": 1,
            "tickets": [
                ("CM181-BHO-P001", "भोपाल के कोलार रोड वार्ड 80 में पिछले 4 दिनों से नल जल पाइपलाइन फूटी है, गंदा पानी आ रहा है।", "hi", False, 0, 1),
                ("CM181-BHO-P002", "Kolar Road Ward 80 mein drinking water pipe leak ho rahi hai, dirty water supply aa rahi hai.", "hi-Latn", True, 0, 1),
                ("CM181-BHO-P003", "Contaminated foul-smelling tap water in Kolar Road Ward 80 Bhopal despite previous ticket.", "en", True, 0, 2),
                ("CM181-BHO-P004", "कोलार रोड वार्ड 80 में मुख्य पेयजल लाइन में लीकेज से घरों में बदबूदार पानी आ रहा है।", "hi", True, 0, 18),
            ],
        },
        {
            "cluster_uid": "CLU-IND-1002",
            "district": "Indore",
            "block_ward": "Vijay Nagar Ward 24",
            "department": "Urban Administration & Roads",
            "taxonomy_category": "Stormwater Drain / Culvert Collapse",
            "root_cause_summary": "Broken roadside culvert and deep pothole near Vijay Nagar Ward 24 causing waterlogging and repeated inter-departmental transfers.",
            "preventive_recommendation": "Desilt storm drain and reconstruct culvert slab. [PING-PONG ALERT: Recommend Joint Inter-Departmental Nodal Officer review to resolve boundary dispute.]",
            "assigned_officer_name": "Er. Anjali Kulkarni",
            "assigned_officer_role": "Joint Inter-Departmental Nodal Officer (ADM)",
            "sla_deadline_hours": 96,
            "hours_elapsed": 52.0,
            "sla_status": "WARNING_48H",
            "intervention_status": "PENDING_REVIEW",
            "officer_notes": None,
            "bounce_alert": True,
            "before_after_verified": False,
            "created_days_ago": 2,
            "tickets": [
                ("CM181-IND-P005", "Indore Vijay Nagar Ward 24 mein culvert aur sadak toot gayi hai, waterlogging ho rahi hai.", "hi-Latn", False, 2, 2),
                ("CM181-IND-P006", "Deep road pothole and collapsed storm drain slab in Vijay Nagar Ward 24 Indore.", "en", True, 0, 3),
                ("CM181-IND-P007", "इंदौर विजय नगर वार्ड 24 में नाली की पुलिया टूटने से सड़क पर गड्ढा और जलभराव है।", "hi", True, 0, 14),
            ],
        },
        {
            "cluster_uid": "CLU-JAB-1003",
            "district": "Jabalpur",
            "block_ward": "Adhartal Ward 15",
            "department": "Energy / DISCOM",
            "taxonomy_category": "Distribution Transformer Failure & Outage",
            "root_cause_summary": "Overloaded 100kVA distribution transformer burnt in Adhartal Ward 15 leaving 140 households without power.",
            "preventive_recommendation": "Dispatch DISCOM sub-division crane for transformer replacement and perform feeder load-balancing audit.",
            "assigned_officer_name": "Er. Ritu Thakur",
            "assigned_officer_role": "DGM (MPPoKVVCL Jabalpur)",
            "sla_deadline_hours": 72,
            "hours_elapsed": 84.5,
            "sla_status": "ESCALATED_TO_CM_HELPLINE",
            "escalation_log": f"[{now.isoformat()}] SLA BREACH (84.5h >= 72h): Advisory escalation notice dispatched to CM Helpline 181 State Monitoring Cell.",
            "intervention_status": "PENDING_REVIEW",
            "officer_notes": None,
            "bounce_alert": False,
            "before_after_verified": False,
            "created_days_ago": 4,
            "tickets": [
                ("CM181-JAB-P008", "जबलपुर अधारताल वार्ड 15 में ट्रांसफार्मर जल गया है, 3 दिन से बिजली बंद है।", "hi", False, 0, 4),
                ("CM181-JAB-P009", "Adhartal Ward 15 Jabalpur mein transformer blast ho gaya hai, poora mohalla andhere mein hai.", "hi-Latn", True, 0, 3),
                ("CM181-JAB-P010", "Repeated power blackout in Adhartal Ward 15 Jabalpur due to damaged DISCOM transformer.", "en", True, 0, 21),
            ],
        },
        {
            "cluster_uid": "CLU-GWA-1004",
            "district": "Gwalior",
            "block_ward": "Lashkar Ward 9",
            "department": "Food & Civil Supplies",
            "taxonomy_category": "Fair Price Shop Irregularity & Weighing Dispute",
            "root_cause_summary": "MPOS authentication failures and irregular wheat/rice weighing reported at Lashkar Ward 9 PDS control shop.",
            "preventive_recommendation": "Conduct surprise Food Inspector MPOS stock audit, verify electronic weighing logs, and restore ration distribution.",
            "assigned_officer_name": "Shri Arvind Kushwah",
            "assigned_officer_role": "District Supply Officer (Gwalior)",
            "sla_deadline_hours": 96,
            "hours_elapsed": 55.0,
            "sla_status": "WARNING_48H",
            "intervention_status": "PENDING_REVIEW",
            "officer_notes": None,
            "bounce_alert": False,
            "before_after_verified": False,
            "created_days_ago": 2,
            "tickets": [
                ("CM181-GWA-P011", "ग्वालियर लश्कर वार्ड 9 में राशन डीलर अंगूठा लगवाकर कम गेहूं और चावल दे रहा है।", "hi", False, 0, 2),
                ("CM181-GWA-P012", "Lashkar Ward 9 Gwalior PDS ration shop dealer MPOS error bol kar anaj nahi de raha.", "hi-Latn", True, 0, 2),
            ],
        },
        {
            "cluster_uid": "CLU-UJJ-1005",
            "district": "Ujjain",
            "block_ward": "Freeganj Ward 11",
            "department": "Urban Administration & Roads",
            "taxonomy_category": "Carriageway Potholes & Asphalt Deterioration",
            "root_cause_summary": "Main arterial carriageway potholes patched and resurfaced in Freeganj Ward 11.",
            "preventive_recommendation": "Deploy hot-mix patching crew, mark hazard barricades, and inspect contractor bitumen quality compliance.",
            "assigned_officer_name": "Er. Vikram Rathore",
            "assigned_officer_role": "Executive Engineer (UMC Ujjain)",
            "sla_deadline_hours": 96,
            "hours_elapsed": 41.0,
            "sla_status": "ON_TRACK",
            "intervention_status": "ACTION_CLOSED",
            "officer_notes": "Hot-mix bituminous resurfacing completed across 320m stretch and inspected on-site.",
            "bounce_alert": False,
            "before_after_verified": True,
            "created_days_ago": 5,
            "tickets": [
                ("CM181-UJJ-P013", "Deep potholes on Freeganj Ward 11 main road in Ujjain causing two-wheeler accidents.", "en", False, 0, 5),
                ("CM181-UJJ-P014", "उज्जैन फ्रीगंज वार्ड 11 सड़क पर बड़े गड्ढे हो गए हैं, मरम्मत करवाई जाए।", "hi", True, 0, 19),
            ],
        },
        _high_alert_road_spec(now),
    ]

    for spec in clusters_spec:
        _insert_cluster_spec(db, spec, now)

    db.commit()
    append_audit_log(
        db=db,
        actor_role="SYSTEM_BOOTSTRAP",
        action_type="PILOT_SEED_INITIALIZED",
        target_uid="MP_CM_HELPLINE_181_PILOT",
        payload_dict={
            "districts": ["Bhopal", "Indore", "Jabalpur", "Gwalior", "Ujjain"],
            "clusters_seeded": len(clusters_spec),
        },
    )
    return True


def _get_cluster_or_404(db: Session, cluster_identifier: str | int) -> RootCauseCluster:
    """Resolve a RootCauseCluster by numeric primary key or string cluster_uid."""
    cluster = None
    if str(cluster_identifier).isdigit():
        cluster = db.query(RootCauseCluster).filter(RootCauseCluster.id == int(cluster_identifier)).first()
    if cluster is None:
        cluster = (
            db.query(RootCauseCluster)
            .filter(RootCauseCluster.cluster_uid == str(cluster_identifier))
            .first()
        )
    if cluster is None:
        raise HTTPException(status_code=404, detail=f"Cluster '{cluster_identifier}' not found.")
    return cluster


def review_cluster_intervention(
    db: Session,
    cluster_identifier: str | int,
    decision: str,
    officer_notes: str = "",
    modified_recommendation: str | None = None,
    before_media_path: str | Path | None = None,
    after_media_path: str | Path | None = None,
    actor_role: str = "FIELD_NODAL_OFFICER",
) -> dict[str, Any]:
    """Process officer feedback (ACCEPTED, MODIFIED, REJECTED, ACTION_CLOSED) with Engine C proof check."""
    normalized_decision = (decision or "").strip().upper()
    valid_decisions = {"ACCEPTED", "MODIFIED", "REJECTED", "ACTION_CLOSED"}
    if normalized_decision not in valid_decisions:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid decision '{decision}'. Must be one of {sorted(valid_decisions)}.",
        )

    cluster = _get_cluster_or_404(db, cluster_identifier)

    notes_clean = sanitize_and_validate_text(
        officer_notes, max_length=2000, allow_empty=True, field_name="officer_notes"
    )
    resolution_report: dict[str, Any] | None = None

    if normalized_decision == "ACTION_CLOSED":
        if cluster.intervention_status not in {"ACCEPTED", "MODIFIED"}:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Cannot close cluster '{cluster.cluster_uid}' from status "
                    f"'{cluster.intervention_status}'. Officer must first review as ACCEPTED or MODIFIED."
                ),
            )
        if len(notes_clean) < 20:
            raise HTTPException(
                status_code=400,
                detail="ACTION_CLOSED requires officer_notes with at least 20 characters describing field resolution.",
            )
        if after_media_path is not None:
            resolved_before = before_media_path
            if resolved_before is None:
                for t in cluster.tickets:
                    if t.media_evidence_path and Path(t.media_evidence_path).exists():
                        resolved_before = t.media_evidence_path
                        break
            if resolved_before is None:
                raise HTTPException(
                    status_code=400,
                    detail="Before-vs-After Engine C verification requires a before_media image or citizen evidence photo.",
                )
            resolution_report = verify_officer_resolution_media(resolved_before, after_media_path)
            if not resolution_report["is_verified"]:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": resolution_report["status"],
                        "message": resolution_report["reason"],
                        "resolution_verification": resolution_report,
                    },
                )
            cluster.before_after_verified = True

    if normalized_decision == "MODIFIED" and modified_recommendation:
        cluster.preventive_recommendation = modified_recommendation.strip()

    cluster.intervention_status = normalized_decision
    if notes_clean:
        cluster.officer_notes = notes_clean
    cluster.updated_at = datetime.now(timezone.utc).replace(tzinfo=None)
    db.commit()
    db.refresh(cluster)

    append_audit_log(
        db=db,
        actor_role=actor_role,
        action_type="OFFICER_INTERVENTION_REVIEW",
        target_uid=cluster.cluster_uid,
        payload_dict={
            "decision": normalized_decision,
            "before_after_verified": bool(cluster.before_after_verified),
            "officer_notes_len": len(notes_clean),
            "resolution_status": resolution_report["status"] if resolution_report else None,
        },
    )

    result = _serialize_cluster(cluster)
    result["resolution_verification"] = resolution_report
    return result


def assign_cluster_duty_and_officer(
    db: Session,
    cluster_identifier: str | int,
    department: str,
    officer_id: str | None = None,
    officer_name: str | None = None,
    officer_role: str | None = None,
    actor_role: str = "FIELD_NODAL_OFFICER",
) -> dict[str, Any]:
    """Manually assign department duty and field officer to a grouped problem cluster."""
    cluster = _get_cluster_or_404(db, cluster_identifier)
    dept_clean = sanitize_and_validate_text(
        department, max_length=128, allow_empty=False, field_name="department"
    )

    matched_officer = None
    officer_id_clean = (officer_id or "").strip()
    officer_name_clean = sanitize_and_validate_text(
        officer_name or "", max_length=120, allow_empty=True, field_name="officer_name"
    )
    if officer_id_clean:
        matched_officer = next(
            (o for o in SEEDED_OFFICERS if o["officer_id"] == officer_id_clean), None
        )
    if matched_officer is None and officer_name_clean:
        matched_officer = next(
            (o for o in SEEDED_OFFICERS if o["name"].lower() == officer_name_clean.lower()),
            None,
        )

    if matched_officer is not None:
        resolved_officer_id = matched_officer["officer_id"]
        resolved_name = matched_officer["name"]
        resolved_role = matched_officer["designation"]
    elif officer_name_clean:
        resolved_officer_id = officer_id_clean or None
        resolved_name = officer_name_clean
        resolved_role = (
            sanitize_and_validate_text(
                officer_role or "", max_length=120, allow_empty=True, field_name="officer_role"
            )
            or f"Field Officer ({dept_clean})"
        )
    else:
        raise HTTPException(
            status_code=400,
            detail="Please provide a valid officer_id or officer_name to assign duty.",
        )

    cluster.department = dept_clean
    cluster.assigned_officer_name = resolved_name
    cluster.assigned_officer_role = resolved_role
    cluster.updated_at = datetime.now(timezone.utc).replace(tzinfo=None)

    for ticket in cluster.tickets:
        ticket.department = dept_clean

    db.commit()
    db.refresh(cluster)

    append_audit_log(
        db=db,
        actor_role=actor_role,
        action_type="CLUSTER_DUTY_ASSIGNED",
        target_uid=cluster.cluster_uid,
        payload_dict={
            "department": dept_clean,
            "assigned_officer_name": resolved_name,
            "assigned_officer_id": resolved_officer_id,
            "tickets_updated": len(cluster.tickets),
        },
    )

    result = _serialize_cluster(cluster)
    result["assigned_officer_id"] = resolved_officer_id
    return result


def list_clusters(
    db: Session,
    district: str | None = None,
    department: str | None = None,
    sla_status: str | None = None,
    intervention_status: str | None = None,
) -> list[dict[str, Any]]:
    """Query RootCauseCluster rows with optional filters."""
    query = db.query(RootCauseCluster)
    if district:
        query = query.filter(RootCauseCluster.district == district)
    if department:
        query = query.filter(RootCauseCluster.department == department)
    if sla_status:
        query = query.filter(RootCauseCluster.sla_status == sla_status)
    if intervention_status:
        query = query.filter(RootCauseCluster.intervention_status == intervention_status)
    rows = query.order_by(RootCauseCluster.ticket_count.desc(), RootCauseCluster.id.desc()).all()
    return [_serialize_cluster(c) for c in rows]


def _load_ml_metrics() -> dict[str, Any]:
    if METRICS_PATH.exists():
        try:
            return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def compute_kpis(db: Session) -> dict[str, Any]:
    """Compute executive & operational KPIs from ML metrics and live SQLite records."""
    ml_metrics = _load_ml_metrics()
    nlp_f1 = ml_metrics.get("engine_a_grievance_nlp", {}).get("holdout_macro_f1", 0.0)
    forensics_auc = ml_metrics.get("engine_b_media_forensics", {}).get("forensics_roc_auc", 0.0)
    surface_f1 = ml_metrics.get("engine_c_resolution_verifier", {}).get("surface_test_f1", 0.0)

    tickets = db.query(GrievanceTicket).all()
    clusters = db.query(RootCauseCluster).all()

    total_tickets = len(tickets)
    total_clusters = len(clusters)
    repeat_tickets = sum(1 for t in tickets if t.is_repeat)
    repeat_rate_pct = round((repeat_tickets / total_tickets) * 100.0, 2) if total_tickets else 0.0

    reviewed = [c for c in clusters if c.intervention_status != "PENDING_REVIEW"]
    accepted_like = [c for c in clusters if c.intervention_status in {"ACCEPTED", "MODIFIED", "ACTION_CLOSED"}]
    acceptance_pct = round((len(accepted_like) / len(reviewed)) * 100.0, 2) if reviewed else 0.0

    closed_clusters = [c for c in clusters if c.intervention_status == "ACTION_CLOSED"]
    closure_rate_pct = round((len(closed_clusters) / total_clusters) * 100.0, 2) if total_clusters else 0.0

    bounced_tickets = sum(1 for t in tickets if t.transfer_bounce_count >= 2)
    bounced_clusters = sum(1 for c in clusters if c.bounce_alert)
    escalated_sla_count = sum(1 for c in clusters if c.sla_status == "ESCALATED_TO_CM_HELPLINE")
    high_alert_hotspot_count = sum(1 for c in clusters if c.high_alert_hotspot)

    # Mean time to identify emerging issue across multi-ticket clusters
    identify_hours = []
    for c in clusters:
        if len(c.tickets) >= 2:
            times = sorted(t.created_at for t in c.tickets if t.created_at)
            if len(times) >= 2:
                identify_hours.append(abs((times[1] - times[0]).total_seconds()) / 3600.0)
    mtti_hours = round(sum(identify_hours) / len(identify_hours), 2) if identify_hours else 12.0

    return {
        "classification_macro_f1": nlp_f1,
        "media_forensics_roc_auc": forensics_auc,
        "resolution_verifier_f1": surface_f1,
        "total_tickets": total_tickets,
        "total_clusters": total_clusters,
        "root_cause_acceptance_pct": acceptance_pct,
        "repeat_complaint_rate_pct": repeat_rate_pct,
        "mean_time_to_identify_hours": mtti_hours,
        "action_closure_rate_pct": closure_rate_pct,
        "ping_pong_bounce_count": max(bounced_tickets, bounced_clusters),
        "escalated_sla_count": escalated_sla_count,
        "high_alert_hotspot_count": high_alert_hotspot_count,
    }


def compute_trends(db: Session) -> list[dict[str, Any]]:
    """Compute 7-day vs 30-day rolling spike Z-score alerts across (district, department)."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    cutoff_7d = now - timedelta(days=7)
    cutoff_30d = now - timedelta(days=30)

    tickets = db.query(GrievanceTicket).filter(GrievanceTicket.created_at >= cutoff_30d).all()
    buckets: dict[tuple[str, str], dict[str, int]] = {}
    for t in tickets:
        key = (t.district, t.department)
        entry = buckets.setdefault(key, {"count_7d": 0, "count_30d": 0})
        entry["count_30d"] += 1
        if t.created_at >= cutoff_7d:
            entry["count_7d"] += 1

    trends: list[dict[str, Any]] = []
    for (district, department), counts in buckets.items():
        recent_rate = counts["count_7d"] / 7.0
        prior_23d_count = max(counts["count_30d"] - counts["count_7d"], 0)
        baseline_rate = prior_23d_count / 23.0
        std_est = max(math.sqrt(baseline_rate / 7.0), 0.12)
        z_score = round((recent_rate - baseline_rate) / std_est, 2)
        trends.append(
            {
                "district": district,
                "department": department,
                "count_7d": counts["count_7d"],
                "count_30d": counts["count_30d"],
                "daily_rate_7d": round(recent_rate, 3),
                "baseline_daily_rate": round(baseline_rate, 3),
                "z_score": z_score,
                "spike_alert": z_score >= 1.5,
            }
        )
    trends.sort(key=lambda r: (-r["z_score"], -r["count_7d"]))
    return trends


def compute_geospatial(db: Session) -> list[dict[str, Any]]:
    """Aggregate district & ward repeat-rate heatmap breakdown."""
    clusters = db.query(RootCauseCluster).all()
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for c in clusters:
        key = (c.district, c.block_ward)
        lat, lon = MP_DISTRICT_COORDS.get(c.district, (23.2599, 77.4126))
        if key not in grouped:
            grouped[key] = {
                "district": c.district,
                "block_ward": c.block_ward,
                "latitude": lat,
                "longitude": lon,
                "ticket_count": 0,
                "repeat_count": 0,
                "escalated_count": 0,
                "bounce_alert_count": 0,
                "departments": set(),
            }
        item = grouped[key]
        item["ticket_count"] += c.ticket_count
        item["repeat_count"] += c.repeat_count
        if c.sla_status == "ESCALATED_TO_CM_HELPLINE":
            item["escalated_count"] += 1
        if c.bounce_alert:
            item["bounce_alert_count"] += 1
        item["departments"].add(c.department)

    output = []
    for item in grouped.values():
        tc = item["ticket_count"]
        rc = item["repeat_count"]
        output.append(
            {
                "district": item["district"],
                "block_ward": item["block_ward"],
                "latitude": item["latitude"],
                "longitude": item["longitude"],
                "ticket_count": tc,
                "repeat_count": rc,
                "repeat_rate_pct": round((rc / tc) * 100.0, 2) if tc else 0.0,
                "escalated_count": item["escalated_count"],
                "bounce_alert_count": item["bounce_alert_count"],
                "departments": sorted(item["departments"]),
            }
        )
    output.sort(key=lambda r: (-r["repeat_rate_pct"], -r["ticket_count"]))
    return output


def list_citizen_tickets(
    db: Session,
    ticket_uids: list[str] | None = None,
    district: str | None = None,
    limit: int = 25,
) -> list[dict[str, Any]]:
    """Return citizen-safe grievance tracking rows with SLA & verified closure proof status."""
    query = db.query(GrievanceTicket)
    if ticket_uids:
        query = query.filter(GrievanceTicket.ticket_uid.in_(ticket_uids))
    if district:
        query = query.filter(GrievanceTicket.district == district)
    rows = query.order_by(GrievanceTicket.id.desc()).limit(limit).all()

    results: list[dict[str, Any]] = []
    for t in rows:
        c = t.cluster
        results.append(
            {
                "ticket_uid": t.ticket_uid,
                "redacted_text": t.redacted_text,
                "language_detected": t.language_detected,
                "department": t.department,
                "taxonomy_category": t.taxonomy_category,
                "district": t.district,
                "block_ward": t.block_ward,
                "latitude": t.latitude,
                "longitude": t.longitude,
                "is_repeat": bool(t.is_repeat),
                "transfer_bounce_count": t.transfer_bounce_count,
                "transfer_history": json.loads(t.transfer_history_json or "[]"),
                "media_status": t.media_status,
                "cluster_uid": c.cluster_uid if c else None,
                "assigned_officer_id": resolve_officer_id(t.district, t.department),
                "assigned_officer_name": c.assigned_officer_name if c else None,
                "assigned_officer_role": c.assigned_officer_role if c else None,
                "sla_deadline_hours": c.sla_deadline_hours if c else 72,
                "hours_elapsed": round(float(c.hours_elapsed or 0.0), 2) if c else 0.0,
                "sla_status": c.sla_status if c else "ON_TRACK",
                "intervention_status": c.intervention_status if c else "PENDING_REVIEW",
                "high_alert_hotspot": bool(c.high_alert_hotspot) if c else False,
                "govt_fast_track_tier": c.govt_fast_track_tier if c else "STANDARD_WARD",
                "citizen_status_note": (
                    "Escalated as High-Priority Area Hotspot for Full-Road Reconstruction"
                    if (c and c.high_alert_hotspot)
                    else None
                ),
                "before_after_verified": bool(c.before_after_verified) if c else False,
                "officer_notes": c.officer_notes if c else None,
                "created_at": t.created_at.isoformat() if t.created_at else None,
            }
        )
    return results
