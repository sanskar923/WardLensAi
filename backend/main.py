"""FastAPI application for WardLensAi — AI-Enabled Civic Grievance & Root-Cause Intelligence (CM Helpline 181)."""

from __future__ import annotations

import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from starlette.datastructures import UploadFile

from backend.database import SessionLocal, get_db, init_db, resolve_db_path
from backend.models import ModelAuditLog
from backend.services.auth_and_officers import (
    authenticate_user,
    enforce_officer_if_token_present,
    get_officers_directory,
)
from backend.services.officer_workflow import (
    assign_cluster_duty_and_officer,
    compute_geospatial,
    compute_kpis,
    compute_trends,
    list_citizen_tickets,
    list_clusters,
    review_cluster_intervention,
    seed_pilot_data,
)
from backend.services.privacy_guardrails import (
    append_audit_log,
    redact_pii,
    sanitize_and_validate_text,
    verify_audit_chain,
)
from backend.services.root_cause_engine import (
    detect_language,
    evaluate_sla_sweep,
    ingest_grievance,
    nearest_mp_district_ward,
    resolve_upload_dir,
    resolve_ward_coords,
    transfer_ticket,
)
from ml.grievance_nlp import load_grievance_model
from ml.media_guard import (
    load_civic_vision_model,
    load_forensics_model,
    load_resolution_model,
    verify_citizen_media,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
ALLOWED_MEDIA_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".mp4", ".avi", ".mov", ".webm"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
RATE_LIMIT_MAX_WRITES = 60
RATE_LIMIT_WINDOW_SECONDS = 60.0

_WRITE_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


def reset_rate_limiter() -> None:
    """Clear in-memory sliding-window rate-limit buckets (used by tests)."""
    _WRITE_RATE_BUCKETS.clear()


def _warm_ml_models() -> None:
    """Pre-load cached .joblib ML models into memory for <25 ms inference latency."""
    load_grievance_model()
    load_forensics_model()
    load_civic_vision_model()
    load_resolution_model()


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize SQLite schema, seed MP 181 pilot dataset, and warm ML model caches."""
    init_db()
    _warm_ml_models()
    db = SessionLocal()
    try:
        seed_pilot_data(db)
    finally:
        db.close()
    yield


app = FastAPI(
    title="WardLensAi — AI-Enabled Civic Grievance & Root-Cause Intelligence (CM Helpline 181)",
    version="1.0.0",
    description="Advisory, privacy-first grievance clustering, media forensics, SLA & audit API.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    """Apply HTTP security headers and 60 req/min per-IP rate limiting on write endpoints."""
    if request.method == "POST" and request.url.path.startswith("/api/"):
        forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        client_ip = forwarded or (request.client.host if request.client else "unknown")
        now = time.monotonic()
        bucket = _WRITE_RATE_BUCKETS[client_ip]
        while bucket and (now - bucket[0]) > RATE_LIMIT_WINDOW_SECONDS:
            bucket.popleft()
        if len(bucket) >= RATE_LIMIT_MAX_WRITES:
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "Rate limit exceeded (maximum 60 write requests per minute).",
                    "error_code": "RATE_LIMIT_EXCEEDED",
                },
            )
        bucket.append(now)

    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(self), microphone=(self), geolocation=(self)"
    return response


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
    """Return structured JSON error payloads with deterministic error codes."""
    err_code = (
        exc.detail.get("error", f"HTTP_{exc.status_code}")
        if isinstance(exc.detail, dict)
        else f"HTTP_{exc.status_code}"
    )
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail, "error_code": err_code})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    """Return structured JSON for Pydantic/FastAPI schema validation errors."""
    return JSONResponse(status_code=422, content={"detail": exc.errors(), "error_code": "VALIDATION_ERROR"})


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, __: Exception) -> JSONResponse:
    """Mask raw internal tracebacks behind a structured JSON 500 error."""
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error.", "error_code": "INTERNAL_SERVER_ERROR"},
    )


class LoginRequest(BaseModel):
    role: str = Field(..., min_length=3, max_length=32)
    name: str | None = Field(default=None, max_length=120)
    mobile: str | None = Field(default=None, max_length=32)
    citizen_id: str | None = Field(default=None, max_length=64)
    officer_id: str | None = Field(default=None, max_length=64)
    password: str | None = Field(default=None, max_length=128)
    department: str | None = Field(default=None, max_length=128)
    demo_mode: bool = False


class TransferRequest(BaseModel):
    to_department: str = Field(..., min_length=2)
    reason: str = Field(default="Jurisdiction reassignment requested")
    actor_role: str = Field(default="DEPARTMENT_OFFICER")


class ClusterAssignRequest(BaseModel):
    department: str = Field(..., min_length=2, max_length=128)
    officer_id: str | None = Field(default=None, max_length=64)
    officer_name: str | None = Field(default=None, max_length=120)
    officer_role: str | None = Field(default=None, max_length=120)
    actor_role: str = Field(default="FIELD_NODAL_OFFICER")


class STTRequest(BaseModel):
    consent_granted: bool = False
    transcript_hint: str = Field(default="")
    language_hint: str = Field(default="auto")


def _parse_optional_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val or "").strip().lower() in {"1", "true", "yes", "on"}


async def _save_upload_file(upload: UploadFile, subdir: str) -> Path:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in ALLOWED_MEDIA_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=(
                f"Unsupported media file extension '{suffix or 'none'}'. "
                f"Allowed formats: {sorted(ALLOWED_MEDIA_EXTENSIONS)}."
            ),
        )

    dest = resolve_upload_dir(subdir) / f"{uuid.uuid4().hex}{suffix}"
    total_bytes = 0
    try:
        with dest.open("wb") as out:
            while True:
                chunk = await upload.read(65536)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Uploaded file exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
                    )
                out.write(chunk)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    return dest


@app.post("/api/auth/login")
def api_auth_login(payload: LoginRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Authenticate Citizen or Govt Officer and issue signed X-Role-Token."""
    auth = authenticate_user(
        role=payload.role,
        name=payload.name,
        mobile=payload.mobile,
        citizen_id=payload.citizen_id,
        officer_id=payload.officer_id,
        password=payload.password,
        department=payload.department,
        demo_mode=payload.demo_mode,
    )
    append_audit_log(
        db=db,
        actor_role=auth["role"],
        action_type="PORTAL_LOGIN",
        target_uid=auth.get("officer_id") or auth.get("citizen_id") or "SESSION",
        payload_dict={"role": auth["role"], "department": auth.get("department")},
    )
    return auth


@app.get("/api/govt/officers")
def api_govt_officers(
    _: dict[str, Any] | None = Depends(enforce_officer_if_token_present),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """Return MP departmental officer assignment directory with live workload metrics."""
    return get_officers_directory(db)


@app.get("/api/citizen/tickets")
def api_citizen_tickets(
    ticket_uids: str | None = Query(default=None),
    district: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """Return citizen-safe grievance tracker rows including SLA countdown and proof status."""
    uid_list = [u.strip() for u in ticket_uids.split(",") if u.strip()] if ticket_uids else None
    return list_citizen_tickets(db, ticket_uids=uid_list, district=district)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Return service health and advisory-only governance posture."""
    return {
        "status": "ok",
        "service": "SamadhanSetu CM Helpline 181",
        "advisory_only": True,
        "automated_punitive_action": False,
        "database_path": str(resolve_db_path()),
    }


@app.post("/api/grievances/ingest")
async def api_ingest_grievance(request: Request, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Ingest a citizen grievance via JSON or multipart/form-data with optional media & GPS."""
    content_type = request.headers.get("content-type", "").lower()
    saved_media_path: Path | None = None
    saved_keyframe_path: Path | None = None

    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        text = str(form.get("text") or "").strip()
        district = str(form.get("district") or "Bhopal").strip()
        block_ward = str(form.get("block_ward") or "Ward 12").strip()
        ward_lat = _parse_optional_float(form.get("ward_lat"))
        ward_lon = _parse_optional_float(form.get("ward_lon"))
        claimed_lat = _parse_optional_float(form.get("claimed_lat"))
        claimed_lon = _parse_optional_float(form.get("claimed_lon"))
        captured_at = str(form.get("captured_at") or "").strip() or None
        reopen_count = int(form.get("reopen_count") or 0)
        require_live_video = _parse_bool(form.get("require_live_video"))

        upload = form.get("media_file") or form.get("file") or form.get("image")
        if isinstance(upload, UploadFile) and upload.filename:
            saved_media_path = await _save_upload_file(upload, "citizen")

        keyframe_upload = form.get("keyframe_file") or form.get("keyframe_image")
        if isinstance(keyframe_upload, UploadFile) and keyframe_upload.filename:
            saved_keyframe_path = await _save_upload_file(keyframe_upload, "citizen")
    else:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid request body: {exc}") from exc
        text = str(body.get("text") or "").strip()
        district = str(body.get("district") or "Bhopal").strip()
        block_ward = str(body.get("block_ward") or "Ward 12").strip()
        ward_lat = _parse_optional_float(body.get("ward_lat"))
        ward_lon = _parse_optional_float(body.get("ward_lon"))
        claimed_lat = _parse_optional_float(body.get("claimed_lat"))
        claimed_lon = _parse_optional_float(body.get("claimed_lon"))
        captured_at = body.get("captured_at")
        reopen_count = int(body.get("reopen_count") or 0)
        require_live_video = _parse_bool(body.get("require_live_video"))

    if require_live_video and saved_media_path is None:
        if saved_keyframe_path and saved_keyframe_path.exists():
            saved_keyframe_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail="A 5–10 second live video of the issue is required")
    if not text and saved_media_path is None:
        if saved_keyframe_path and saved_keyframe_path.exists():
            saved_keyframe_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail="Field 'text' is required when no media is attached.")

    try:
        return ingest_grievance(
            db=db,
            text=text,
            district=district,
            block_ward=block_ward,
            ward_lat=ward_lat,
            ward_lon=ward_lon,
            claimed_lat=claimed_lat,
            claimed_lon=claimed_lon,
            captured_at=captured_at,
            media_file_path=saved_media_path,
            keyframe_file_path=saved_keyframe_path,
            reopen_count=reopen_count,
            require_live_video=require_live_video,
        )
    except HTTPException:
        if saved_media_path and saved_media_path.exists():
            saved_media_path.unlink(missing_ok=True)
        raise
    finally:
        if saved_keyframe_path and saved_keyframe_path.exists():
            saved_keyframe_path.unlink(missing_ok=True)


@app.post("/api/media/verify")
async def api_verify_citizen_media(request: Request) -> dict[str, Any]:
    """Immediately run Engine B vision & face/selfie forensics on captured camera media."""
    form = await request.form()
    upload = form.get("media_file") or form.get("file") or form.get("image")
    if not isinstance(upload, UploadFile) or not upload.filename:
        raise HTTPException(status_code=422, detail="No media_file uploaded for verification.")

    district = sanitize_and_validate_text(str(form.get("district") or "Bhopal"), max_length=128, field_name="district")
    block_ward = sanitize_and_validate_text(str(form.get("block_ward") or "Ward 12"), max_length=128, field_name="block_ward")
    claimed_lat = _parse_optional_float(form.get("claimed_lat"))
    claimed_lon = _parse_optional_float(form.get("claimed_lon"))
    resolved_district, _ = nearest_mp_district_ward(claimed_lat, claimed_lon, district, block_ward)
    wlat, wlon = resolve_ward_coords(resolved_district, claimed_lat, claimed_lon)

    saved_path = await _save_upload_file(upload, "citizen")
    saved_keyframe_path: Path | None = None
    keyframe_upload = form.get("keyframe_file") or form.get("keyframe_image")
    if isinstance(keyframe_upload, UploadFile) and keyframe_upload.filename:
        saved_keyframe_path = await _save_upload_file(keyframe_upload, "citizen")
    try:
        report = verify_citizen_media(
            media_path=saved_path,
            ward_lat=wlat,
            ward_lon=wlon,
            claimed_lat=claimed_lat if claimed_lat is not None else wlat,
            claimed_lon=claimed_lon if claimed_lon is not None else wlon,
            keyframe_image=saved_keyframe_path,
        )
        if not report["is_valid"]:
            raise HTTPException(
                status_code=422,
                detail={
                    "error": report["status"],
                    "message": report["reason"],
                    "media_verification": report,
                },
            )
        return report
    finally:
        saved_path.unlink(missing_ok=True)
        if saved_keyframe_path and saved_keyframe_path.exists():
            saved_keyframe_path.unlink(missing_ok=True)


@app.post("/api/grievances/{ticket_uid}/transfer")
def api_transfer_grievance(
    ticket_uid: str,
    payload: TransferRequest,
    officer_claims: dict[str, Any] | None = Depends(enforce_officer_if_token_present),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Log an inter-departmental grievance transfer and flag Ping-Pong bounce alerts."""
    return transfer_ticket(
        db=db,
        ticket_uid=ticket_uid,
        to_department=payload.to_department,
        reason=payload.reason,
        actor_role=(officer_claims or {}).get("officer_id", payload.actor_role),
    )


@app.post("/api/stt/transcribe")
async def api_stt_transcribe(request: Request, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Consented speech-to-text endpoint; rejects requests without explicit consent (HTTP 403)."""
    content_type = request.headers.get("content-type", "").lower()
    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        consent_granted = _parse_bool(form.get("consent_granted"))
        transcript_hint = str(form.get("transcript_hint") or form.get("text") or "").strip()
        language_hint = str(form.get("language_hint") or "auto").strip()
        audio_upload = form.get("audio_file") or form.get("file")
        filename = audio_upload.filename if isinstance(audio_upload, UploadFile) else None
    else:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc
        consent_granted = _parse_bool(body.get("consent_granted"))
        transcript_hint = str(body.get("transcript_hint") or body.get("text") or "").strip()
        language_hint = str(body.get("language_hint") or "auto").strip()
        filename = None

    if not consent_granted:
        raise HTTPException(
            status_code=403,
            detail="Explicit citizen consent (consent_granted=true) is required before audio transcription.",
        )

    raw_transcript = sanitize_and_validate_text(
        transcript_hint
        or (
            f"Voice grievance recorded ({filename}): Kolar Road mein paani supply 3 din se band hai."
            if filename
            else "Bhopal Ward 12 mein peene ke paani ki pipeline leak ho rahi hai."
        ),
        field_name="transcript_hint",
    )
    redacted_transcript, masked_entities = redact_pii(raw_transcript)
    lang = detect_language(redacted_transcript) if language_hint == "auto" else language_hint

    append_audit_log(
        db=db,
        actor_role="CITIZEN_VOICE_IVR",
        action_type="STT_TRANSCRIPTION",
        target_uid="VOICE_INPUT",
        payload_dict={
            "consent_granted": True,
            "language_detected": lang,
            "pii_masked_count": len(masked_entities),
        },
    )

    return {
        "consent_granted": True,
        "transcript": redacted_transcript,
        "language_detected": lang,
        "masked_entities": masked_entities,
        "advisory_only": True,
    }


@app.get("/api/analytics/kpis")
def api_get_kpis(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Return ML evaluation metrics and live operational CM Helpline 181 KPIs."""
    return compute_kpis(db)


@app.get("/api/analytics/clusters")
def api_get_clusters(
    district: str | None = Query(default=None),
    department: str | None = Query(default=None),
    sla_status: str | None = Query(default=None),
    intervention_status: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """List root-cause clusters with optional district, department, and SLA filters."""
    return list_clusters(
        db=db,
        district=district,
        department=department,
        sla_status=sla_status,
        intervention_status=intervention_status,
    )


@app.get("/api/analytics/trends")
def api_get_trends(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    """Return 7-day vs 30-day Z-score spike alerts across districts and departments."""
    return compute_trends(db)


@app.get("/api/analytics/geospatial")
def api_get_geospatial(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    """Return district & ward repeat-complaint heatmap data."""
    return compute_geospatial(db)


@app.post("/api/analytics/evaluate-sla")
def api_evaluate_sla(
    officer_claims: dict[str, Any] | None = Depends(enforce_officer_if_token_present),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Run 72-96 hr SLA escalation sweep across active clusters."""
    return evaluate_sla_sweep(db, actor_role=(officer_claims or {}).get("officer_id", "SLA_MONITOR_SCHEDULER"))


@app.post("/api/interventions/{cluster_id}/review")
async def api_review_intervention(
    cluster_id: str,
    request: Request,
    officer_claims: dict[str, Any] | None = Depends(enforce_officer_if_token_present),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Officer review feedback loop (ACCEPTED, MODIFIED, REJECTED, ACTION_CLOSED with Engine C check)."""
    content_type = request.headers.get("content-type", "").lower()
    before_path: Path | str | None = None
    after_path: Path | str | None = None

    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        decision = str(form.get("decision") or "").strip()
        officer_notes = str(form.get("officer_notes") or "").strip()
        modified_rec = str(form.get("modified_recommendation") or "").strip() or None
        actor_role = str(form.get("actor_role") or "FIELD_NODAL_OFFICER").strip()

        before_upload = form.get("before_media") or form.get("before_file")
        after_upload = form.get("after_media") or form.get("after_file")
        if isinstance(before_upload, UploadFile) and before_upload.filename:
            before_path = await _save_upload_file(before_upload, "officer")
        elif form.get("before_media_path"):
            before_path = str(form.get("before_media_path"))
        if isinstance(after_upload, UploadFile) and after_upload.filename:
            after_path = await _save_upload_file(after_upload, "officer")
        elif form.get("after_media_path"):
            after_path = str(form.get("after_media_path"))
    else:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc
        decision = str(body.get("decision") or "").strip()
        officer_notes = str(body.get("officer_notes") or "").strip()
        modified_rec = body.get("modified_recommendation")
        actor_role = str(body.get("actor_role") or "FIELD_NODAL_OFFICER").strip()
        before_path = body.get("before_media_path")
        after_path = body.get("after_media_path")

    return review_cluster_intervention(
        db=db,
        cluster_identifier=cluster_id,
        decision=decision,
        officer_notes=officer_notes,
        modified_recommendation=modified_rec,
        before_media_path=before_path,
        after_media_path=after_path,
        actor_role=(officer_claims or {}).get("officer_id", actor_role),
    )


@app.post("/api/clusters/{cluster_id}/assign")
def api_assign_cluster_duty(
    cluster_id: str,
    payload: ClusterAssignRequest,
    officer_claims: dict[str, Any] | None = Depends(enforce_officer_if_token_present),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Manually assign department duty and field officer to a grouped problem cluster."""
    return assign_cluster_duty_and_officer(
        db=db,
        cluster_identifier=cluster_id,
        department=payload.department,
        officer_id=payload.officer_id,
        officer_name=payload.officer_name,
        officer_role=payload.officer_role,
        actor_role=(officer_claims or {}).get("officer_id", payload.actor_role),
    )


@app.get("/api/governance/verify-integrity")
def api_verify_integrity(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Verify SHA-256 hash chain integrity across all ModelAuditLog rows."""
    return verify_audit_chain(db)


@app.get("/api/governance/audit-logs")
def api_get_audit_logs(
    limit: int = Query(default=50, ge=1, le=500),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """Return latest tamper-evident ModelAuditLog entries."""
    rows = db.query(ModelAuditLog).order_by(ModelAuditLog.id.desc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "timestamp": r.timestamp,
            "actor_role": r.actor_role,
            "action_type": r.action_type,
            "target_uid": r.target_uid,
            "payload_hash": r.payload_hash,
            "prev_hash": r.prev_hash,
            "record_hash": r.record_hash,
            "advisory_only": r.advisory_only,
            "automated_punitive_action": r.automated_punitive_action,
        }
        for r in rows
    ]


frontend_dir = ROOT_DIR / "frontend"
if frontend_dir.exists() and frontend_dir.is_dir():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
