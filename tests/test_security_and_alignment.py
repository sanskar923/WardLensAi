"""Security hardening, WCAG AA accessibility, inference latency & problem-statement alignment tests."""

from __future__ import annotations

import os
import re
import sys
import tempfile
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

_SEC_DB_DIR = Path(tempfile.mkdtemp(prefix="samadhansetu_sec_"))
os.environ.setdefault("SAMADHANSETU_DB_PATH", str(_SEC_DB_DIR / "test_sec.db"))

from backend.main import app, reset_rate_limiter
from ml.grievance_nlp import load_grievance_model, predict_grievance


@pytest.fixture(scope="module")
def sec_client() -> TestClient:
    reset_rate_limiter()
    with TestClient(app) as tc:
        yield tc
    reset_rate_limiter()


# 1. HTTP Security Headers present on responses
def test_sec_01_http_security_headers(sec_client: TestClient) -> None:
    for path in ("/api/health", "/"):
        resp = sec_client.get(path)
        assert resp.status_code == 200
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert resp.headers.get("X-Frame-Options") == "DENY"
        assert resp.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
        assert "camera=(self)" in (resp.headers.get("Permissions-Policy") or "")


# 2. XSS script/HTML stripping on grievance ingestion & structured error_code
def test_sec_02_xss_sanitization_and_structured_errors(sec_client: TestClient) -> None:
    xss_payload = (
        "<script>alert('xss')</script><b>Bhopal</b> mein drinking water pipeline "
        "leak ho rahi hai, <a href=\"javascript:alert(1)\">ganda paani</a> aa raha hai."
    )
    resp = sec_client.post(
        "/api/grievances/ingest",
        json={"text": xss_payload, "district": "Bhopal", "block_ward": "Ward 12"},
    )
    assert resp.status_code == 200, resp.text
    redacted = resp.json()["redacted_text"]
    assert "<script>" not in redacted.lower()
    assert "javascript:" not in redacted.lower()
    assert "<b>" not in redacted.lower()

    # Structured JSON error_code check on 404
    nf = sec_client.post(
        "/api/interventions/NON_EXISTENT_999/review",
        json={"decision": "ACCEPTED", "officer_notes": "Checking structured error response."},
    )
    assert nf.status_code == 404
    assert nf.json().get("error_code") == "HTTP_404"


# 3. Oversized (> 5000 chars) & empty text rejection (422)
def test_sec_03_oversized_and_empty_text_rejected(sec_client: TestClient) -> None:
    empty_resp = sec_client.post(
        "/api/grievances/ingest",
        json={"text": "   ", "district": "Bhopal", "block_ward": "Ward 12"},
    )
    assert empty_resp.status_code == 422

    huge_text = "water pipeline leak " * 300  # > 5000 chars
    huge_resp = sec_client.post(
        "/api/grievances/ingest",
        json={"text": huge_text, "district": "Bhopal", "block_ward": "Ward 12"},
    )
    assert huge_resp.status_code == 422


# 4. Disallowed upload extension rejected (415)
def test_sec_04_disallowed_file_extension_rejected(sec_client: TestClient) -> None:
    resp = sec_client.post(
        "/api/grievances/ingest",
        data={"text": "Road pothole in Bhopal Ward 12", "district": "Bhopal", "block_ward": "Ward 12"},
        files={"media_file": ("malicious.exe", b"MZ\x90\x00fake-binary", "application/octet-stream")},
    )
    assert resp.status_code == 415
    assert resp.json().get("error_code") == "HTTP_415"


# 5. Oversized upload (> 15 MB) rejected (413)
def test_sec_05_oversized_upload_rejected(sec_client: TestClient) -> None:
    oversized = b"\xff\xd8\xff\xe0" + (b"0" * (15 * 1024 * 1024 + 1024))
    resp = sec_client.post(
        "/api/grievances/ingest",
        data={"text": "Road pothole in Bhopal Ward 12", "district": "Bhopal", "block_ward": "Ward 12"},
        files={"media_file": ("huge_photo.jpg", oversized, "image/jpeg")},
    )
    assert resp.status_code == 413
    assert resp.json().get("error_code") == "HTTP_413"


# 6. Per-IP sliding-window rate limiter blocks flood at > 60 write requests/min (429)
def test_sec_06_write_rate_limiter_enforced(sec_client: TestClient) -> None:
    flood_headers = {"X-Forwarded-For": "198.51.100.77"}
    try:
        for idx in range(60):
            r = sec_client.post(
                "/api/auth/login",
                headers=flood_headers,
                json={"role": "CITIZEN", "name": f"User{idx}", "mobile": "9876543210"},
            )
            assert r.status_code == 200, f"Unexpected failure at request {idx}: {r.text}"

        blocked = sec_client.post(
            "/api/auth/login",
            headers=flood_headers,
            json={"role": "CITIZEN", "name": "User61", "mobile": "9876543210"},
        )
        assert blocked.status_code == 429
        assert blocked.json().get("error_code") == "RATE_LIMIT_EXCEEDED"
    finally:
        reset_rate_limiter()


# 7. Zero hardcoded credentials, secrets, or API keys across repo source files
def test_sec_07_no_hardcoded_secrets_in_repo() -> None:
    secret_patterns = [
        re.compile(r"(?i)(api_key|apikey|secret_key|aws_secret_access_key|private_key)\s*[:=]\s*['\"][^'\"]{6,}['\"]"),
        re.compile(r"sk-[A-Za-z0-9]{20,}"),
        re.compile(r"AIza[0-9A-Za-z\-_]{30,}"),
        re.compile(r"(?i)password\s*[:=]\s*['\"][^'\"]+['\"]"),
        re.compile(r"mp181@2026"),
    ]
    scan_dirs = [ROOT_DIR / "backend", ROOT_DIR / "ml", ROOT_DIR / "frontend", ROOT_DIR / "tests"]
    exts = {".py", ".html", ".js"}

    findings: list[str] = []
    for folder in scan_dirs:
        for path in folder.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in exts:
                continue
            if path.name == "test_security_and_alignment.py":
                continue
            content = path.read_text(encoding="utf-8", errors="ignore")
            for pat in secret_patterns:
                m = pat.search(content)
                if m:
                    findings.append(f"{path.relative_to(ROOT_DIR)}: {m.group(0)}")
    assert not findings, f"Hardcoded credential/secret patterns found: {findings}"


# 8. Warm cached ML NLP inference latency stays < 25 ms
def test_sec_08_cached_ml_inference_latency() -> None:
    bundle = load_grievance_model()
    predict_grievance("Warm up bilingual water supply query", model_bundle=bundle)
    samples = [
        "भोपाल कोलार रोड में नल जल पाइपलाइन फूटी है और गंदा पानी आ रहा है।",
        "Indore Vijay Nagar mein transformer jal gaya hai aur bijli band hai.",
        "Deep potholes on Gwalior arterial road causing two-wheeler accidents.",
    ]
    t0 = time.perf_counter()
    for text in samples:
        predict_grievance(text, model_bundle=bundle)
    avg_ms = ((time.perf_counter() - t0) / len(samples)) * 1000.0
    assert avg_ms < 25.0, f"Expected warm cached NLP inference < 25 ms, got {avg_ms:.2f} ms"


# 9. WCAG AA Accessibility structure audit on frontend/index.html
def test_sec_09_frontend_wcag_accessibility_audit() -> None:
    html = (ROOT_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
    for landmark in ("<header", "<nav", "<main", "<section", "<footer", "skip-link", ":focus-visible", 'aria-live="polite"'):
        assert landmark in html, f"Missing WCAG landmark/feature: {landmark}"

    # Verify every static <input>, <select>, and <textarea> has an explicit label[for] or aria-label
    labels_for = set(re.findall(r'<label[^>]+for=["\']([^"\']+)["\']', html))
    controls = re.findall(r"<(input|select|textarea)\b([^>]*)>", html, flags=re.IGNORECASE)
    for tag, attrs in controls:
        if 'type="checkbox"' in attrs or "type='checkbox'" in attrs:
            continue  # wrapped inside <label class="checkbox-row">
        if "aria-label=" in attrs:
            continue
        id_match = re.search(r'\bid=["\']([^"\']+)["\']', attrs)
        assert id_match, f"<{tag}> missing both id/label and aria-label: {attrs}"
        ctrl_id = id_match.group(1)
        assert ctrl_id in labels_for, f"<{tag} id='{ctrl_id}'> missing matching <label for='{ctrl_id}'>"


# 10. Problem Statement Alignment & Deliverables Matrix completeness in README.md
def test_sec_10_readme_problem_statement_alignment() -> None:
    readme = (ROOT_DIR / "README.md").read_text(encoding="utf-8")
    required_terms = [
        "Chief Minister Helpline 181",
        "Public Service Management Department",
        "Government of Madhya Pradesh",
        "System Capabilities & Deliverables Matrix",
        "ml/grievance_nlp.py",
        "ml/media_guard.py",
        "backend/services/privacy_guardrails.py",
        "backend/services/root_cause_engine.py",
        "backend/services/auth_and_officers.py",
        "backend/services/officer_workflow.py",
        "high_alert_hotspot",
        "ESCALATED_TO_CM_HELPLINE",
        "advisory_only=True",
        "automated_punitive_action=False",
        "Bhopal",
        "Indore",
        "Jabalpur",
        "Gwalior",
        "Ujjain",
    ]
    for term in required_terms:
        assert term in readme, f"README.md missing required problem-statement term: {term}"
