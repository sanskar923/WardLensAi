# WardLensAi — Chief Minister Helpline 181 Civic Intelligence & Preventive Root-Cause System

**WardLensAi · CM Helpline 181 Civic Intelligence — AI-Enabled Grievance Redressal & Preventive Root-Cause Intelligence System for Chief Minister Helpline 181 (Public Service Management Department, Government of Madhya Pradesh).**

**WardLensAi** shifts public grievance redressal from reactive ticket closure to proactive root-cause engineering. It screens citizen intake with bilingual NLP and 4-layer media forensics + 5-class civic vision classification, clusters repeat ward-level complaints, escalates high-density infrastructure hotspots directly for full-stretch reconstruction, tracks inter-departmental ping-pong bounces, enforces 72–96 hour SLAs, and verifies officer field closures using Before-vs-After computer vision.

> **Governance Guardrail:** WardLensAi operates strictly as a human-in-the-loop advisory decision-support system (`advisory_only: true`, `automated_punitive_action: false`).

---

## System Capabilities & Deliverables Matrix

| # | Core Requirement / Deliverable | Technical Implementation | Exact Module(s) & Endpoint(s) |
|---|---|---|---|
| **1** | **Bilingual & Hinglish Grievance Ingestion + OOD ML Gatekeeper** | Devanagari-safe Word + `char_wb` TF-IDF (`ComplementNB` + `CalibratedClassifierCV(LinearSVC)` Bayesian OOD gate) classifying Hindi, Hinglish & English complaints while rejecting spam/gibberish (`confidence < 0.40`, `HTTP 422`), plus XSS sanitization & PII masking. | [`ml/grievance_nlp.py`](ml/grievance_nlp.py), [`ml/models/grievance_nlp_model.joblib`](ml/models/grievance_nlp_model.joblib), `POST /api/grievances/ingest` |
| **2** | **Consent-Gated Speech-to-Text** | Enforces explicit citizen voice consent at API boundary (`HTTP 403` when `consent_granted != true`), redacts PII from transcripts, detects language, and logs consent in `ModelAuditLog`. | [`backend/services/privacy_guardrails.py`](backend/services/privacy_guardrails.py), [`backend/main.py`](backend/main.py), `POST /api/stt/transcribe` |
| **3** | **4-Layer Media Forensics, Auto-GPS Geo-Fence & Multi-Class Civic Vision** | Supports images & OpenCV video keyframes: (1) 5-class civic vision (`road_pothole`, `water_leak`, `fire_electrical`, `garbage`, rejecting `irrelevant`), (2) CIFAKE ELA/noise/FFT + EXIF checks, (3) `<= 5.0 km` Haversine geo-fence & `<= 7 days` freshness, (4) 64-bit `pHash` deduplication. | [`ml/media_guard.py`](ml/media_guard.py), [`ml/models/media_forensics_model.joblib`](ml/models/media_forensics_model.joblib), [`ml/models/civic_vision_classifier.joblib`](ml/models/civic_vision_classifier.joblib) |
| **4** | **Semantic Root-Cause Clustering & Repeat-Grievance Prevention** | Links incoming complaints within 30 days via TF-IDF cosine similarity (`>= 0.65`) or `(block_ward, taxonomy_category)` match, extracts explainable keywords, and surfaces preventive engineering actions. | [`backend/services/root_cause_engine.py`](backend/services/root_cause_engine.py), `GET /api/analytics/clusters` |
| **5** | **High-Density Infrastructure Hotspot Detection & Direct Govt Reconstruction** | Automatically promotes dense stretches (`ticket_count >= 5` or `repeat_count >= 4`) to `high_alert_hotspot=True` & `DIRECT_STATE_GOVT_HIGH_ALERT`, upgrading recommendations to Full-Stretch Capital Reconstruction with pulsing radar markers on the Govt map. | [`backend/services/root_cause_engine.py`](backend/services/root_cause_engine.py), [`backend/models.py`](backend/models.py), [`frontend/index.html`](frontend/index.html) |
| **6** | **Ping-Pong Bounce Tracker & 72–96 Hr SLA Escalation to CM Helpline 181** | Flags inter-departmental transfers (`>= 2` bounces -> `bounce_alert=True` + Joint ADM Nodal Officer recommendation) and sweeps active clusters against 72–96 hr deadlines (`ESCALATED_TO_CM_HELPLINE`). | [`backend/services/root_cause_engine.py`](backend/services/root_cause_engine.py), `POST /api/grievances/{ticket_uid}/transfer`, `POST /api/analytics/evaluate-sla` |
| **7** | **Role-Separated Citizen vs. Govt Officer Portals & Before-After Proof** | Signed `X-Role-Token` separation (`HTTP 403` if Citizen accesses Govt actions); Citizen Portal features live camera/video capture & auto-GPS; Govt Portal features Leaflet dark map, officer roster, and Engine-C SSIM/ORB closure proof (`ACTION_CLOSED`). | [`backend/services/auth_and_officers.py`](backend/services/auth_and_officers.py), [`backend/services/officer_workflow.py`](backend/services/officer_workflow.py), [`ml/models/resolution_verifier_model.joblib`](ml/models/resolution_verifier_model.joblib), `POST /api/auth/login`, `GET /api/govt/officers`, `POST /api/interventions/{cluster_id}/review` |
| **8** | **Tamper-Evident SHA-256 Audit Ledger & Non-Punitive Guardrails** | Append-only SHA-256 hash chain across `ModelAuditLog` enforcing `advisory_only=True` and `automated_punitive_action=False`, plus HTTP security headers, `60 req/min` write rate-limiter, and 15 MB / extension upload checks. | [`backend/services/privacy_guardrails.py`](backend/services/privacy_guardrails.py), [`backend/main.py`](backend/main.py), `GET /api/governance/verify-integrity`, `GET /api/governance/audit-logs` |
| **9** | **5-District MP Pilot Scorecard & Emerging Trend Surge Alerts** | Real-time pilot KPIs (`Bhopal`, `Indore`, `Jabalpur`, `Gwalior`, `Ujjain`), 7-day vs 30-day Z-score spike alerts, and district/ward repeat-rate geospatial heatmaps. | [`backend/services/officer_workflow.py`](backend/services/officer_workflow.py), `GET /api/analytics/kpis`, `GET /api/analytics/trends`, `GET /api/analytics/geospatial` |

---

## Local Setup & Execution

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the FastAPI Server + Two-Portal Dashboard
```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```
Open [http://127.0.0.1:8000](http://127.0.0.1:8000). On startup, `backend/main.py` initializes `samadhansetu.db` (or `/tmp/samadhansetu.db` when `VERCEL=1`), warms all `.joblib` ML models in memory, and seeds the 5-district MP pilot dataset (`Bhopal`, `Indore`, `Jabalpur`, `Gwalior`, `Ujjain`).

### 3. Run the Full Automated Test Suite
```bash
pytest -v --tb=short
```
Runs ML verification ([`tests/test_ml_models.py`](tests/test_ml_models.py)), end-to-end backend/portal workflows ([`tests/test_backend_api.py`](tests/test_backend_api.py)), and enterprise security/alignment/latency audits ([`tests/test_security_and_alignment.py`](tests/test_security_and_alignment.py)).

---

## Deployment (Vercel)
[`vercel.json`](vercel.json) routes `/api/*` and `/` directly to [`backend/main.py`](backend/main.py) using `@vercel/python`, automatically switching SQLite persistence and uploads to `/tmp` when `VERCEL=1`.
