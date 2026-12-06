"""Phase 2 pytest suite verifying FastAPI backend, clustering, SLA, Ping-Pong, and audit integrity."""

from __future__ import annotations

import os
import secrets
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

_TEST_DB_DIR = Path(tempfile.mkdtemp(prefix="samadhansetu_test_"))
os.environ["SAMADHANSETU_DB_PATH"] = str(_TEST_DB_DIR / "test_samadhansetu.db")
_TEST_OFFICER_PASS = secrets.token_hex(8)
os.environ["SAMADHANSETU_OFFICER_PASSCODE"] = _TEST_OFFICER_PASS

from backend.database import SessionLocal
from backend.main import app
from backend.models import ModelAuditLog, RootCauseCluster

RAW_KAGGLE_DIR = ROOT_DIR / "ml" / "raw_kaggle"


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as tc:
        yield tc


def _get_civic_pothole_path(tmp_path: Path) -> Path:
    pothole_dir = RAW_KAGGLE_DIR / "civic_infra" / "potholes"
    if pothole_dir.exists():
        files = sorted(pothole_dir.glob("*.jpg"))
        if len(files) >= 2:
            return files[1]
    img = np.full((256, 256, 3), 108, dtype=np.uint8)
    cv2.circle(img, (128, 175), 42, (28, 28, 30), -1)
    p = tmp_path / "pothole_sample.jpg"
    cv2.imwrite(str(p), img)
    return p


def _get_civic_normal_pair(tmp_path: Path) -> tuple[Path, Path]:
    normal_dir = RAW_KAGGLE_DIR / "civic_infra" / "normal"
    if normal_dir.exists():
        files = sorted(normal_dir.glob("*.jpg"))
        if len(files) >= 12:
            return files[4], files[9]
    p1 = tmp_path / "norm_a.jpg"
    p2 = tmp_path / "norm_b.jpg"
    cv2.imwrite(str(p1), np.full((256, 256, 3), 120, dtype=np.uint8))
    cv2.imwrite(str(p2), np.full((256, 256, 3), 145, dtype=np.uint8))
    return p1, p2


# 1. Health check
def test_01_health_check(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["advisory_only"] is True
    assert data["automated_punitive_action"] is False


# 2. Seeded MP 5-district pilot clusters & KPIs
def test_02_seeded_pilot_clusters_and_kpis(client: TestClient) -> None:
    clusters_resp = client.get("/api/analytics/clusters")
    assert clusters_resp.status_code == 200
    clusters = clusters_resp.json()
    districts = {c["district"] for c in clusters}
    assert {"Bhopal", "Indore", "Jabalpur", "Gwalior", "Ujjain"}.issubset(districts)
    assert any(c["bounce_alert"] is True for c in clusters)
    assert any(c["sla_status"] == "ESCALATED_TO_CM_HELPLINE" for c in clusters)

    # Filter test
    bhopal_resp = client.get("/api/analytics/clusters", params={"district": "Bhopal"})
    assert bhopal_resp.status_code == 200
    assert all(c["district"] == "Bhopal" for c in bhopal_resp.json())

    kpi_resp = client.get("/api/analytics/kpis")
    assert kpi_resp.status_code == 200
    kpis = kpi_resp.json()
    assert kpis["classification_macro_f1"] >= 0.75
    assert kpis["total_clusters"] >= 5
    assert kpis["ping_pong_bounce_count"] >= 1
    assert kpis["escalated_sla_count"] >= 1


# 3. Trends & Geospatial endpoints
def test_03_analytics_trends_and_geospatial(client: TestClient) -> None:
    trends_resp = client.get("/api/analytics/trends")
    assert trends_resp.status_code == 200
    trends = trends_resp.json()
    assert len(trends) >= 4
    assert "z_score" in trends[0]

    geo_resp = client.get("/api/analytics/geospatial")
    assert geo_resp.status_code == 200
    geo = geo_resp.json()
    assert len(geo) >= 5
    assert all("repeat_rate_pct" in item and "latitude" in item for item in geo)


# 4. Bilingual Hindi ingestion + PII redaction verification
def test_04_hindi_ingestion_and_pii_redaction(client: TestClient) -> None:
    payload = {
        "text": (
            "Name: Ramesh Sharma, मोबाइल 9876543210, Aadhaar 1234 5678 9012, "
            "Samagra ID: 987654321, email ramesh.sharma@example.com — "
            "भोपाल के कोलार रोड पर 5 दिन से ट्रांसफार्मर जला पड़ा है और बिजली गुल है।"
        ),
        "district": "Bhopal",
        "block_ward": "Kolar Road Ward 81",
    }
    resp = client.post("/api/grievances/ingest", json=payload)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    redacted = data["redacted_text"]
    assert "9876543210" not in redacted
    assert "1234 5678 9012" not in redacted
    assert "987654321" not in redacted
    assert "ramesh.sharma@example.com" not in redacted
    assert "Ramesh Sharma" not in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert "[REDACTED_AADHAAR]" in redacted
    assert "[REDACTED_SAMAGRA_ID]" in redacted
    assert "[REDACTED_EMAIL]" in redacted
    assert "[REDACTED_NAME]" in redacted
    assert data["language_detected"] == "hi"
    assert data["department"] == "Energy / DISCOM"


# 5. English/Hinglish ingestion
def test_05_english_hinglish_ingestion(client: TestClient) -> None:
    resp = client.post(
        "/api/grievances/ingest",
        json={
            "text": "Indore Vijay Nagar mein PDS ration shop dealer MPOS error bol kar wheat nahi de raha.",
            "district": "Indore",
            "block_ward": "Vijay Nagar Ward 25",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["department"] == "Food & Civil Supplies"
    assert data["language_detected"] == "hi-Latn"


# 6. Out-of-domain junk text rejection (422)
def test_06_ood_text_rejection(client: TestClient) -> None:
    for bad_text in [
        "asdfghjkl qwerty zxcvbnm",
        "win free bitcoin lottery click telegram link now",
    ]:
        resp = client.post(
            "/api/grievances/ingest",
            json={"text": bad_text, "district": "Bhopal", "block_ward": "Ward 12"},
        )
        assert resp.status_code == 422


# 7. Unconsented audio transcription rejection (403) vs consented success (200)
def test_07_stt_consent_gate(client: TestClient) -> None:
    denied = client.post(
        "/api/stt/transcribe",
        json={"consent_granted": False, "transcript_hint": "Paani supply band hai"},
    )
    assert denied.status_code == 403

    allowed = client.post(
        "/api/stt/transcribe",
        json={
            "consent_granted": True,
            "transcript_hint": "Name: Sunita Verma, phone 9123456789 — Arera Colony mein paani nahi aa raha.",
        },
    )
    assert allowed.status_code == 200
    data = allowed.json()
    assert data["consent_granted"] is True
    assert "9123456789" not in data["transcript"]
    assert "[REDACTED_PHONE]" in data["transcript"]


# 8. Multipart civic media upload + duplicate pHash rejection (422)
def test_08_citizen_media_upload_and_duplicate_rejection(client: TestClient, tmp_path: Path) -> None:
    pothole_path = _get_civic_pothole_path(tmp_path)
    now_iso = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()

    with pothole_path.open("rb") as fh:
        ok_resp = client.post(
            "/api/grievances/ingest",
            data={
                "text": "Deep road potholes on Link Road Ward 18 Bhopal causing two-wheeler accidents.",
                "district": "Bhopal",
                "block_ward": "Link Road Ward 18",
                "ward_lat": "23.2599",
                "ward_lon": "77.4126",
                "claimed_lat": "23.2610",
                "claimed_lon": "77.4140",
                "captured_at": now_iso,
            },
            files={"media_file": ("pothole.jpg", fh, "image/jpeg")},
        )
    assert ok_resp.status_code == 200, ok_resp.text
    first = ok_resp.json()
    assert first["media_status"] == "VERIFIED"
    assert first["media_phash"] is not None

    # Re-upload the same photo on another complaint -> Engine B Layer 4 must block duplicate
    with pothole_path.open("rb") as fh:
        dup_resp = client.post(
            "/api/grievances/ingest",
            data={
                "text": "Another road damage report near MP Nagar Bhopal.",
                "district": "Bhopal",
                "block_ward": "MP Nagar Ward 19",
                "ward_lat": "23.2599",
                "ward_lon": "77.4126",
                "claimed_lat": "23.2615",
                "claimed_lon": "77.4145",
                "captured_at": now_iso,
            },
            files={"media_file": ("pothole_dup.jpg", fh, "image/jpeg")},
        )
    assert dup_resp.status_code == 422
    assert dup_resp.json()["detail"]["error"] == "REJECTED_DUPLICATE_MEDIA"


# 9. Citizen media geo-fence mismatch rejection (422)
def test_09_citizen_media_geofence_mismatch_rejection(client: TestClient, tmp_path: Path) -> None:
    pothole_dir = RAW_KAGGLE_DIR / "civic_infra" / "potholes"
    distinct_path = (
        sorted(pothole_dir.glob("*.jpg"))[3]
        if pothole_dir.exists() and len(list(pothole_dir.glob("*.jpg"))) >= 4
        else _get_civic_pothole_path(tmp_path)
    )
    now_iso = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()

    with distinct_path.open("rb") as fh:
        resp = client.post(
            "/api/grievances/ingest",
            data={
                "text": "Damaged asphalt road surface in Bhopal Ward 20.",
                "district": "Bhopal",
                "block_ward": "Ward 20",
                "ward_lat": "23.2599",
                "ward_lon": "77.4126",
                "claimed_lat": "22.7196",
                "claimed_lon": "75.8577",  # Indore coords (~170 km away)
                "captured_at": now_iso,
            },
            files={"media_file": ("distinct_road.jpg", fh, "image/jpeg")},
        )
    assert resp.status_code == 422
    assert resp.json()["detail"]["error"] == "REJECTED_LOCATION_OR_DATE_MISMATCH"


# 10. Duplicate/repeat complaint linking into existing RootCauseCluster
def test_10_repeat_complaint_links_to_existing_cluster(client: TestClient) -> None:
    r1 = client.post(
        "/api/grievances/ingest",
        json={
            "text": "Sagar Ward 7 mein main drinking water pipeline phoot gayi hai aur ganda paani beh raha hai.",
            "district": "Sagar",
            "block_ward": "Ward 7",
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()

    r2 = client.post(
        "/api/grievances/ingest",
        json={
            "text": "Sagar Ward 7 mein drinking water pipeline leakage se ganda paani aa raha hai.",
            "district": "Sagar",
            "block_ward": "Ward 7",
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["cluster_uid"] == d1["cluster_uid"]
    assert d2["is_repeat"] is True
    assert d2["cluster_ticket_count"] == 2
    assert d2["cluster_repeat_count"] == 1


# 11. Inter-departmental Ping-Pong bounce detection (>= 2 transfers -> bounce_alert == True)
def test_11_ping_pong_bounce_detection(client: TestClient) -> None:
    ing = client.post(
        "/api/grievances/ingest",
        json={
            "text": "Rewa Ward 5 mein nali aur sadak dono tooti hain, waterlogging ho rahi hai.",
            "district": "Rewa",
            "block_ward": "Ward 5",
        },
    )
    assert ing.status_code == 200
    ticket_uid = ing.json()["ticket_uid"]

    t1 = client.post(
        f"/api/grievances/{ticket_uid}/transfer",
        json={"to_department": "PHE - Water Supply", "reason": "Water pipe jurisdiction check"},
    )
    assert t1.status_code == 200
    assert t1.json()["transfer_bounce_count"] == 1
    assert t1.json()["bounce_alert"] is False

    t2 = client.post(
        f"/api/grievances/{ticket_uid}/transfer",
        json={"to_department": "Urban Administration & Roads", "reason": "Returned to municipal roads"},
    )
    assert t2.status_code == 200
    d2 = t2.json()
    assert d2["transfer_bounce_count"] == 2
    assert d2["bounce_alert"] is True
    assert "Joint Inter-Departmental Nodal Officer" in d2["recommended_role"]


# 12. 72-96 hr SLA breach automatic escalation
def test_12_sla_breach_automatic_escalation(client: TestClient) -> None:
    ing = client.post(
        "/api/grievances/ingest",
        json={
            "text": "Satna Ward 3 mein transformer kharab hai aur 2 din se bijli nahi aa rahi.",
            "district": "Satna",
            "block_ward": "Ward 3",
        },
    )
    assert ing.status_code == 200
    cluster_uid = ing.json()["cluster_uid"]

    # Simulate 80 hours elapsed on that cluster in SQLite
    with SessionLocal() as db:
        cluster = db.query(RootCauseCluster).filter(RootCauseCluster.cluster_uid == cluster_uid).first()
        assert cluster is not None
        cluster.hours_elapsed = 80.0
        db.commit()

    sweep = client.post("/api/analytics/evaluate-sla")
    assert sweep.status_code == 200
    sweep_data = sweep.json()
    assert cluster_uid in sweep_data["escalated_clusters"]
    assert sweep_data["advisory_only"] is True
    assert sweep_data["automated_punitive_action"] is False

    clusters = client.get("/api/analytics/clusters", params={"district": "Satna"}).json()
    target = next(c for c in clusters if c["cluster_uid"] == cluster_uid)
    assert target["sla_status"] == "ESCALATED_TO_CM_HELPLINE"
    assert "CM Helpline 181 State Monitoring Cell" in (target["escalation_log"] or "")


# 13. Officer feedback workflow: premature & short-note closure rejections (400)
def test_13_officer_closure_validation_rejections(client: TestClient) -> None:
    ing = client.post(
        "/api/grievances/ingest",
        json={
            "text": "Ujjain Ward 4 mein road par bada gaddha ho gaya hai.",
            "district": "Ujjain",
            "block_ward": "Ward 4",
        },
    )
    cluster_uid = ing.json()["cluster_uid"]

    # Cannot close while still PENDING_REVIEW
    premature = client.post(
        f"/api/interventions/{cluster_uid}/review",
        json={"decision": "ACTION_CLOSED", "officer_notes": "Resurfaced road completely and inspected."},
    )
    assert premature.status_code == 400

    # Accept first, then try closing with < 20 char notes
    acc = client.post(
        f"/api/interventions/{cluster_uid}/review",
        json={"decision": "ACCEPTED", "officer_notes": "Accepted root cause for repair crew."},
    )
    assert acc.status_code == 200

    short_notes = client.post(
        f"/api/interventions/{cluster_uid}/review",
        json={"decision": "ACTION_CLOSED", "officer_notes": "Done"},
    )
    assert short_notes.status_code == 400


# 14. Officer feedback workflow: ACCEPTED -> ACTION_CLOSED with Engine C proof (pass & reject)
def test_14_officer_closure_engine_c_proof_verification(client: TestClient, tmp_path: Path) -> None:
    norm_scene, other_norm_scene = _get_civic_normal_pair(tmp_path)
    norm_bgr = cv2.imread(str(norm_scene))
    h, w = norm_bgr.shape[:2]
    rng = np.random.default_rng(11)
    before_bgr = norm_bgr.copy()
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (w // 2, int(h * 0.68)), (max(w // 6, 18), max(h // 8, 14)), 0, 0, 360, 255, -1)
    before_bgr[mask > 0] = rng.integers(15, 70, size=(h, w, 3), dtype=np.uint8)[mask > 0]
    before_path = tmp_path / "officer_before_damaged.jpg"
    cv2.imwrite(str(before_path), before_bgr)

    # Ingest ticket with citizen before photo
    now_iso = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    with before_path.open("rb") as fh:
        ing = client.post(
            "/api/grievances/ingest",
            data={
                "text": "Severe road pothole near Dewas Naka Ward 10 Indore.",
                "district": "Indore",
                "block_ward": "Dewas Naka Ward 10",
                "ward_lat": "22.7196",
                "ward_lon": "75.8577",
                "claimed_lat": "22.7210",
                "claimed_lon": "75.8590",
                "captured_at": now_iso,
            },
            files={"media_file": ("before.jpg", fh, "image/jpeg")},
        )
    assert ing.status_code == 200, ing.text
    cluster_uid = ing.json()["cluster_uid"]

    # Step 1: Officer accepts cluster
    acc = client.post(
        f"/api/interventions/{cluster_uid}/review",
        json={"decision": "ACCEPTED", "officer_notes": "Repair crew scheduled for hot-mix resurfacing."},
    )
    assert acc.status_code == 200

    # Step 2: Try closing with UNRELATED photo -> Engine C must reject with HTTP 400
    with other_norm_scene.open("rb") as fh:
        bad_close = client.post(
            f"/api/interventions/{cluster_uid}/review",
            data={
                "decision": "ACTION_CLOSED",
                "officer_notes": "Claimed road repaired with unrelated street photograph.",
            },
            files={"after_media": ("unrelated.jpg", fh, "image/jpeg")},
        )
    assert bad_close.status_code == 400
    assert bad_close.json()["detail"]["error"] == "REJECTED_UNRELATED_SCENE"

    # Step 3: Close with genuine repaired same-scene photo -> must pass (200)
    with norm_scene.open("rb") as fh:
        good_close = client.post(
            f"/api/interventions/{cluster_uid}/review",
            data={
                "decision": "ACTION_CLOSED",
                "officer_notes": "Hot-mix asphalt repair completed and site verified clean.",
            },
            files={"after_media": ("repaired.jpg", fh, "image/jpeg")},
        )
    assert good_close.status_code == 200, good_close.text
    closed = good_close.json()
    assert closed["intervention_status"] == "ACTION_CLOSED"
    assert closed["before_after_verified"] is True
    assert closed["resolution_verification"]["status"] == "VERIFIED_REPAIRED"


# 15. SHA-256 tamper-evident ModelAuditLog chain verification & zero punitive flags
def test_15_audit_chain_intact_and_non_punitive(client: TestClient) -> None:
    integrity = client.get("/api/governance/verify-integrity")
    assert integrity.status_code == 200
    data = integrity.json()
    assert data["integrity_status"] == "VERIFIED_INTACT"
    assert data["total_records"] >= 5
    assert data["corrupted_records"] == 0

    logs_resp = client.get("/api/governance/audit-logs", params={"limit": 100})
    assert logs_resp.status_code == 200
    logs = logs_resp.json()
    assert logs
    assert all(row["advisory_only"] is True for row in logs)
    assert all(row["automated_punitive_action"] is False for row in logs)


# 16. Tamper detection check when a DB row is altered directly
def test_16_audit_chain_detects_tampering(client: TestClient) -> None:
    with SessionLocal() as db:
        row = db.query(ModelAuditLog).order_by(ModelAuditLog.id.asc()).first()
        assert row is not None
        original_action = row.action_type
        row.action_type = "TAMPERED_ACTION"
        db.commit()

    try:
        resp = client.get("/api/governance/verify-integrity")
        assert resp.status_code == 200
        data = resp.json()
        assert data["integrity_status"] == "TAMPER_DETECTED"
        assert data["corrupted_records"] >= 1
    finally:
        # Restore original value so subsequent checks remain clean
        with SessionLocal() as db:
            row = db.query(ModelAuditLog).order_by(ModelAuditLog.id.asc()).first()
            if row is not None:
                row.action_type = original_action
                db.commit()


# 17. Frontend static dashboard served cleanly at /
def test_17_frontend_dashboard_served(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "SAMADHANSETU" in resp.text
    assert "/api/grievances/ingest" in resp.text
    assert "/api/auth/login" in resp.text
    assert "govt-map" in resp.text


# 18. Citizen vs Govt Officer role login tokens
def test_18_role_login_tokens(client: TestClient) -> None:
    cit = client.post(
        "/api/auth/login",
        json={"role": "CITIZEN", "name": "Asha Patel", "mobile": "9826012345"},
    )
    assert cit.status_code == 200
    cit_data = cit.json()
    assert cit_data["role"] == "CITIZEN"
    assert cit_data["token"]

    off = client.post(
        "/api/auth/login",
        json={
            "role": "GOVT_OFFICER",
            "officer_id": "OFF-NN-BHO",
            "password": _TEST_OFFICER_PASS,
            "department": "Nagar Nigam (Urban Admin)",
        },
    )
    assert off.status_code == 200
    off_data = off.json()
    assert off_data["role"] == "GOVT_OFFICER"
    assert off_data["officer_name"] == "Er. Amitabh Verma"
    assert off_data["assigned_district"] == "Bhopal"
    assert off_data["token"]

    bad_off = client.post(
        "/api/auth/login",
        json={"role": "GOVT_OFFICER", "officer_id": "OFF-NN-BHO", "password": "invalid-test-input"},
    )
    assert bad_off.status_code == 401


# 19. Citizen X-Role-Token strictly blocked (403) from Govt Officer endpoints
def test_19_citizen_token_blocked_from_govt_endpoints(client: TestClient) -> None:
    cit_token = client.post(
        "/api/auth/login",
        json={"role": "CITIZEN", "name": "Test Citizen", "mobile": "9000000001"},
    ).json()["token"]
    off_token = client.post(
        "/api/auth/login",
        json={"role": "GOVT_OFFICER", "officer_id": "OFF-CM-181", "demo_mode": True},
    ).json()["token"]

    cit_headers = {"X-Role-Token": cit_token}
    off_headers = {"X-Role-Token": off_token}

    # Citizen blocked from /review, /transfer, /evaluate-sla, and /api/govt/officers
    r1 = client.post(
        "/api/interventions/CLU-BHO-1001/review",
        headers=cit_headers,
        json={"decision": "ACCEPTED", "officer_notes": "Attempted unauthorized review."},
    )
    assert r1.status_code == 403

    r2 = client.post(
        "/api/grievances/CM181-BHO-P001/transfer",
        headers=cit_headers,
        json={"to_department": "Energy / DISCOM", "reason": "Unauthorized transfer"},
    )
    assert r2.status_code == 403

    r3 = client.post("/api/analytics/evaluate-sla", headers=cit_headers)
    assert r3.status_code == 403

    r4 = client.get("/api/govt/officers", headers=cit_headers)
    assert r4.status_code == 403

    # Govt Officer token succeeds
    ok_sweep = client.post("/api/analytics/evaluate-sla", headers=off_headers)
    assert ok_sweep.status_code == 200


# 20. Auto-GPS + Visual Category Detection on citizen media upload (minimal text)
def test_20_auto_gps_and_visual_category_detection(client: TestClient, tmp_path: Path) -> None:
    pothole_dir = RAW_KAGGLE_DIR / "civic_infra" / "potholes"
    media_file = (
        sorted(pothole_dir.glob("*.jpg"))[5]
        if pothole_dir.exists() and len(list(pothole_dir.glob("*.jpg"))) >= 6
        else _get_civic_pothole_path(tmp_path)
    )
    now_iso = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()

    with media_file.open("rb") as fh:
        resp = client.post(
            "/api/grievances/ingest",
            data={
                "text": "Please inspect this urgent issue",
                "district": "AUTO",
                "block_ward": "Ward 14",
                "claimed_lat": "23.2610",
                "claimed_lon": "77.4140",
                "captured_at": now_iso,
            },
            files={"media_file": ("live_road.jpg", fh, "image/jpeg")},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["media_status"] == "VERIFIED"
    assert data["auto_detected_department"] in {
        "Nagar Nigam (Urban Admin)",
        "PHE - Water Supply",
        "Energy / DISCOM",
        "Urban Administration & Roads",
    }
    assert data["detected_visual_category"]
    assert "Bhopal" in data["gps_locked_ward"]
    assert data["sla_deadline_hours"] in {72, 96}
    assert data["assigned_officer_name"]


# 21. Govt officers directory & citizen tickets tracker
def test_21_govt_officers_directory_and_citizen_tickets(client: TestClient) -> None:
    off_token = client.post(
        "/api/auth/login",
        json={"role": "GOVT_OFFICER", "officer_id": "OFF-PHE-BHO", "demo_mode": True},
    ).json()["token"]
    officers_resp = client.get("/api/govt/officers", headers={"X-Role-Token": off_token})
    assert officers_resp.status_code == 200
    officers = officers_resp.json()
    depts = {o["department"] for o in officers}
    assert {
        "Nagar Nigam (Urban Admin)",
        "PHE - Water Supply",
        "Energy / DISCOM",
        "Food & Civil Supplies",
        "CM Helpline 181 Nodal Cell",
    }.issubset(depts)
    assert all("sla_compliance_pct" in o and "active_clusters" in o for o in officers)

    cit_tickets = client.get("/api/citizen/tickets")
    assert cit_tickets.status_code == 200
    assert len(cit_tickets.json()) >= 1


# 22. High-Density Infrastructure Hotspot (>= 5 complaints) -> Direct State Govt Reconstruction Alert
def test_22_high_density_hotspot_triggers_direct_state_govt_reconstruction(client: TestClient) -> None:
    # Seeded Bhopal Hoshangabad Road High-Alert cluster should already exist on first load
    seeded_clusters = client.get("/api/analytics/clusters", params={"district": "Bhopal"}).json()
    assert any(
        c["cluster_uid"] == "CLU-BHO-1099"
        and c["high_alert_hotspot"] is True
        and c["govt_fast_track_tier"] == "DIRECT_STATE_GOVT_HIGH_ALERT"
        and c["ticket_count"] >= 7
        for c in seeded_clusters
    )

    # Submit 5 recurring road complaints at the exact same location in Gwalior
    complaints = [
        "Gwalior City Center Stretch Ward 33 road has deep potholes and broken asphalt.",
        "Deep potholes on City Center Stretch Ward 33 Gwalior causing two-wheeler accidents.",
        "ग्वालियर सिटी सेंटर वार्ड 33 में सड़क पर बड़े-बड़े गड्ढे हो गए हैं, रोज दुर्घटनाएं हो रही हैं।",
        "City Center Stretch Ward 33 Gwalior road ka asphalt ukhad gaya hai, severe potholes and traffic jam.",
        "Road surface collapsed again on City Center Stretch Ward 33 in Gwalior, urgent road repair needed.",
    ]
    cluster_uid = None
    last_resp = None
    for idx, text in enumerate(complaints):
        resp = client.post(
            "/api/grievances/ingest",
            json={
                "text": text,
                "district": "Gwalior",
                "block_ward": "City Center Stretch Ward 33",
            },
        )
        assert resp.status_code == 200, resp.text
        last_resp = resp.json()
        if cluster_uid is None:
            cluster_uid = last_resp["cluster_uid"]
        else:
            assert last_resp["cluster_uid"] == cluster_uid
        if idx < 3:
            assert last_resp["high_alert_hotspot"] is False

    assert last_resp is not None
    assert last_resp["cluster_ticket_count"] == 5
    assert last_resp["cluster_repeat_count"] == 4
    assert last_resp["high_alert_hotspot"] is True
    assert last_resp["govt_fast_track_tier"] == "DIRECT_STATE_GOVT_HIGH_ALERT"

    gwalior_clusters = client.get("/api/analytics/clusters", params={"district": "Gwalior"}).json()
    promoted = next(c for c in gwalior_clusters if c["cluster_uid"] == cluster_uid)
    assert promoted["high_alert_hotspot"] is True
    assert promoted["govt_fast_track_tier"] == "DIRECT_STATE_GOVT_HIGH_ALERT"
    assert "full-road reconstruction" in promoted["preventive_recommendation"].lower()

    # SHA-256 ledger must log HIGH_ALERT_CAPITAL_RECONSTRUCTION and remain VERIFIED_INTACT
    logs = client.get("/api/governance/audit-logs", params={"limit": 10}).json()
    assert any(r["action_type"] == "HIGH_ALERT_CAPITAL_RECONSTRUCTION" and r["target_uid"] == cluster_uid for r in logs)
    integrity = client.get("/api/governance/verify-integrity").json()
    assert integrity["integrity_status"] == "VERIFIED_INTACT"


# 23. Strict Non-Civic / Selfie Gatekeeper (Valid Hindi text must NOT bypass REJECTED_IRRELEVANT_MEDIA)
def test_23_irrelevant_selfie_blocked_even_with_valid_hindi_text(client: TestClient, tmp_path: Path) -> None:
    selfie_path = tmp_path / "indoor_webcam_selfie.jpg"
    selfie = np.full((320, 320, 3), (195, 205, 215), dtype=np.uint8)
    cv2.rectangle(selfie, (0, 220), (320, 320), (80, 90, 110), -1)
    cv2.ellipse(selfie, (160, 145), (58, 76), 0, 0, 360, (135, 165, 215), -1)
    cv2.circle(selfie, (138, 130), 7, (40, 35, 35), -1)
    cv2.circle(selfie, (182, 130), 7, (40, 35, 35), -1)
    cv2.ellipse(selfie, (160, 175), (20, 8), 0, 0, 180, (90, 95, 150), 2)
    cv2.imwrite(str(selfie_path), selfie)

    now_iso = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()

    # 1. Valid Hindi water-leak text paired with selfie image MUST still be rejected with HTTP 422
    with selfie_path.open("rb") as fh:
        blocked = client.post(
            "/api/grievances/ingest",
            data={
                "text": "भोपाल कोलार रोड वार्ड 82 में मुख्य नल जल पाइपलाइन फूट गई है और 4 दिन से गंदा पानी आ रहा है।",
                "district": "Bhopal",
                "block_ward": "Kolar Road Ward 82",
                "claimed_lat": "23.2599",
                "claimed_lon": "77.4126",
                "captured_at": now_iso,
            },
            files={"media_file": ("webcam_selfie.jpg", fh, "image/jpeg")},
        )
    assert blocked.status_code == 422, blocked.text
    assert blocked.json().get("error_code") == "REJECTED_IRRELEVANT_MEDIA"

    # 2. Direct live capture preview check (/api/media/verify) also blocks the selfie cleanly
    with selfie_path.open("rb") as fh:
        preview_blocked = client.post(
            "/api/media/verify",
            data={
                "district": "Bhopal",
                "block_ward": "Kolar Road Ward 82",
                "claimed_lat": "23.2599",
                "claimed_lon": "77.4126",
            },
            files={"media_file": ("webcam_selfie.jpg", fh, "image/jpeg")},
        )
    assert preview_blocked.status_code == 422, preview_blocked.text
    assert preview_blocked.json().get("error_code") == "REJECTED_IRRELEVANT_MEDIA"


# 24. Live-video enforcement + trained vision routing + full assigned_officer response
def test_24_live_video_required_and_assigned_officer_returned(client: TestClient, tmp_path: Path) -> None:
    # 1. Missing video when require_live_video=true must reject with HTTP 422
    no_video = client.post(
        "/api/grievances/ingest",
        data={
            "text": "भोपाल कोलार रोड वार्ड 82 में सड़क पर गहरे गड्ढे हैं।",
            "district": "Bhopal",
            "block_ward": "Kolar Road Ward 82",
            "require_live_video": "true",
        },
    )
    assert no_video.status_code == 422

    # 2. Valid civic video clip passes vision classifier, locks GPS ward, and returns assigned_officer object
    pothole_dir = RAW_KAGGLE_DIR / "civic_infra" / "potholes"
    frame_img = (
        sorted(pothole_dir.glob("*.jpg"))[8]
        if pothole_dir.exists() and len(list(pothole_dir.glob("*.jpg"))) >= 9
        else _get_civic_pothole_path(tmp_path)
    )
    frame = cv2.imread(str(frame_img))
    h, w = frame.shape[:2]
    video_path = tmp_path / "ward_pothole_clip.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (w, h))
    for _ in range(5):
        writer.write(frame)
    writer.release()

    now_iso = (datetime.now(timezone.utc) - timedelta(minutes=15)).isoformat()
    with video_path.open("rb") as fh:
        ok = client.post(
            "/api/grievances/ingest",
            data={
                "text": "Road badly damaged near Kolar square causing traffic disruption.",
                "district": "AUTO",
                "block_ward": "Kolar Road Ward 82",
                "claimed_lat": "23.2599",
                "claimed_lon": "77.4126",
                "captured_at": now_iso,
                "require_live_video": "true",
            },
            files={"media_file": ("live_issue.avi", fh, "video/x-msvideo")},
        )
    assert ok.status_code == 200, ok.text
    data = ok.json()
    assert data["media_status"] == "VERIFIED"
    assert data["visual_confidence"] is not None and data["visual_confidence"] >= 0.45
    assert "assigned_officer" in data
    assert data["assigned_officer"]["officer_id"]
    assert data["assigned_officer"]["name"]
    assert data["assigned_officer"]["designation"]
    assert data["assigned_officer"]["sla_hours"] in {72, 96}


# 25. Live video frame / face rejection (HTTP 422) + keyframe_file fallback on WebM
def test_25_live_video_face_frame_and_webm_keyframe_rejected_422(client: TestClient, tmp_path: Path) -> None:
    selfie = np.full((320, 320, 3), (195, 205, 215), dtype=np.uint8)
    cv2.rectangle(selfie, (0, 220), (320, 320), (80, 90, 110), -1)
    cv2.ellipse(selfie, (160, 145), (58, 76), 0, 0, 360, (135, 165, 215), -1)
    cv2.circle(selfie, (138, 130), 7, (40, 35, 35), -1)
    cv2.circle(selfie, (182, 130), 7, (40, 35, 35), -1)
    cv2.ellipse(selfie, (160, 175), (20, 8), 0, 0, 180, (90, 95, 150), 2)

    # 1. Video stream containing face/selfie frames must reject with HTTP 422 REJECTED_IRRELEVANT_MEDIA
    face_video = tmp_path / "face_selfie_clip.avi"
    writer = cv2.VideoWriter(str(face_video), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (320, 320))
    for _ in range(6):
        writer.write(selfie)
    writer.release()

    now_iso = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    with face_video.open("rb") as fh:
        res_face_vid = client.post(
            "/api/grievances/ingest",
            data={
                "text": "भोपाल कोलार रोड वार्ड 82 में मुख्य नल जल पाइपलाइन फूटी है।",
                "district": "Bhopal",
                "block_ward": "Kolar Road Ward 82",
                "claimed_lat": "23.2599",
                "claimed_lon": "77.4126",
                "captured_at": now_iso,
                "require_live_video": "true",
            },
            files={"media_file": ("selfie_live.avi", fh, "video/x-msvideo")},
        )
    assert res_face_vid.status_code == 422, res_face_vid.text
    assert res_face_vid.json().get("error_code") == "REJECTED_IRRELEVANT_MEDIA"

    # 2. WebM upload + client keyframe_file containing face/selfie also rejects cleanly with HTTP 422
    selfie_kf = tmp_path / "face_kf.jpg"
    cv2.imwrite(str(selfie_kf), selfie)
    dummy_webm = tmp_path / "browser_live.webm"
    dummy_webm.write_bytes(b"\x1a\x45\xdf\xa3" + b"\x00" * 512)

    with dummy_webm.open("rb") as vfh, selfie_kf.open("rb") as kfh:
        res_webm_face = client.post(
            "/api/grievances/ingest",
            data={
                "text": "भोपाल में सड़क पर गहरे गड्ढे हैं और पानी भरा है।",
                "district": "Bhopal",
                "block_ward": "Kolar Road Ward 82",
                "claimed_lat": "23.2599",
                "claimed_lon": "77.4126",
                "captured_at": now_iso,
                "require_live_video": "true",
            },
            files={
                "media_file": ("live_issue.webm", vfh, "video/webm"),
                "keyframe_file": ("live_keyframe.jpg", kfh, "image/jpeg"),
            },
        )
    assert res_webm_face.status_code == 422, res_webm_face.text
    assert res_webm_face.json().get("error_code") == "REJECTED_IRRELEVANT_MEDIA"

    # 3. WebM upload + crisp civic pothole keyframe_file passes and routes via video vision
    pothole_dir = RAW_KAGGLE_DIR / "civic_infra" / "potholes"
    pothole_kf = (
        sorted(pothole_dir.glob("*.jpg"))[10]
        if pothole_dir.exists() and len(list(pothole_dir.glob("*.jpg"))) >= 11
        else _get_civic_pothole_path(tmp_path)
    )
    with dummy_webm.open("rb") as vfh, pothole_kf.open("rb") as kfh:
        res_webm_ok = client.post(
            "/api/grievances/ingest",
            data={
                "text": "Kolar Road Bhopal stretch has deep broken asphalt and potholes.",
                "district": "Bhopal",
                "block_ward": "Kolar Road Ward 82",
                "claimed_lat": "23.2599",
                "claimed_lon": "77.4126",
                "captured_at": now_iso,
                "require_live_video": "true",
            },
            files={
                "media_file": ("live_issue.webm", vfh, "video/webm"),
                "keyframe_file": ("live_keyframe.jpg", kfh, "image/jpeg"),
            },
        )
    assert res_webm_ok.status_code == 200, res_webm_ok.text
    payload = res_webm_ok.json()
    assert payload["media_status"] == "VERIFIED"
    assert payload["media_verification"]["media_type"] == "video"


# 26. Manual department duty & field officer assignment on grouped problem cluster
def test_26_cluster_duty_and_officer_manual_assignment(client: TestClient) -> None:
    cit_token = client.post(
        "/api/auth/login",
        json={"role": "CITIZEN", "name": "Devika Sharma", "mobile": "9826019999"},
    ).json()["token"]
    off_token = client.post(
        "/api/auth/login",
        json={"role": "GOVT_OFFICER", "officer_id": "OFF-NN-BHO", "demo_mode": True},
    ).json()["token"]

    clusters = client.get("/api/analytics/clusters", params={"district": "Bhopal"}).json()
    assert len(clusters) >= 1
    target_cluster = clusters[0]
    cid = target_cluster["cluster_uid"]

    # 1. Citizen token is forbidden (403)
    blocked = client.post(
        f"/api/clusters/{cid}/assign",
        headers={"X-Role-Token": cit_token},
        json={"department": "Jal Vibhag (PHE Water)", "officer_id": "OFF-PHE-BHO"},
    )
    assert blocked.status_code == 403

    # 2. Officer token assigns responsibility cleanly
    assigned = client.post(
        f"/api/clusters/{cid}/assign",
        headers={"X-Role-Token": off_token},
        json={
            "department": "Jal Vibhag (PHE Water)",
            "officer_id": "OFF-PHE-BHO",
            "officer_name": "Er. Rajesh Shrivastava",
        },
    )
    assert assigned.status_code == 200, assigned.text
    updated = assigned.json()
    assert updated["cluster_uid"] == cid
    assert updated["department"] == "Jal Vibhag (PHE Water)"
    assert updated["assigned_officer_name"] == "Er. Rajesh Shrivastava"
    assert updated["assigned_officer_id"] == "OFF-PHE-BHO"

    # 3. Citizen ticket history mirrors updated department & officer
    if updated.get("ticket_uids"):
        first_uid = updated["ticket_uids"][0]
        tickets = client.get("/api/citizen/tickets", params={"ticket_uids": first_uid}).json()
        assert any(
            t["ticket_uid"] == first_uid
            and t["department"] == "Jal Vibhag (PHE Water)"
            and t["assigned_officer_name"] == "Er. Rajesh Shrivastava"
            for t in tickets
        )

    # 4. SHA-256 ledger logs CLUSTER_DUTY_ASSIGNED and remains VERIFIED_INTACT
    logs = client.get("/api/governance/audit-logs", params={"limit": 10}).json()
    assert any(
        r["action_type"] == "CLUSTER_DUTY_ASSIGNED" and r["target_uid"] == cid
        for r in logs
    )
    integrity = client.get("/api/governance/verify-integrity").json()
    assert integrity["integrity_status"] == "VERIFIED_INTACT"






