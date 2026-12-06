"""Privacy guardrails (PII redaction) and SHA-256 tamper-evident audit chain."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException
from sqlalchemy.orm import Session

from backend.models import ModelAuditLog

GENESIS_HASH = "0" * 64
MAX_INPUT_CHARS = 5000

_SCRIPT_STYLE_RE = re.compile(r"(?is)<\s*(script|style)[^>]*>.*?<\s*/\s*\1\s*>")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_JS_URI_RE = re.compile(r"(?i)javascript\s*:")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_AADHAAR_RE = re.compile(r"(?<!\d)(?:\d{4}[\s-]\d{4}[\s-]\d{4}|\d{12})(?!\d)")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]?|0)?[6-9]\d{9}(?!\d)")
_SAMAGRA_LABELED_RE = re.compile(r"(?i)\b(samagra\s*(?:id|number|no)?\s*[:#-]?\s*)(\d{9})\b")
_SAMAGRA_BARE_RE = re.compile(r"(?<!\d)\d{9}(?!\d)")
_PREFIXED_NAME_RE = re.compile(
    r"(?i)(\b(?:name|naam|applicant|complainant|citizen)\s*[:\-]\s*|नाम\s*[:\-]\s*)([^\n,;।|]+)"
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sanitize_and_validate_text(
    text: str | None,
    max_length: int = MAX_INPUT_CHARS,
    allow_empty: bool = False,
    field_name: str = "text",
) -> str:
    """Reject oversized payloads and strip HTML/script/JS injection vectors."""
    raw = str(text or "")
    if len(raw) > max_length:
        raise HTTPException(
            status_code=422,
            detail=f"Field '{field_name}' exceeds maximum allowed length of {max_length} characters.",
        )
    cleaned = _SCRIPT_STYLE_RE.sub(" ", raw)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _JS_URI_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not allow_empty and not cleaned:
        raise HTTPException(
            status_code=422,
            detail=f"Field '{field_name}' must not be empty.",
        )
    return cleaned


def redact_pii(text: str) -> tuple[str, list[dict[str, str]]]:
    """Mask emails, Aadhaar (12-digit), Indian mobiles (10-digit), Samagra IDs (9-digit) & prefixed names."""
    redacted = str(text or "")
    masked_entities: list[dict[str, str]] = []

    def _sub_pattern(pattern: re.Pattern[str], entity_type: str, mask_token: str, keep_group1: bool = False) -> None:
        nonlocal redacted

        def _repl(match: re.Match[str]) -> str:
            masked_entities.append({"type": entity_type, "mask": mask_token})
            if keep_group1:
                return f"{match.group(1)}{mask_token}"
            return mask_token

        redacted = pattern.sub(_repl, redacted)

    _sub_pattern(_EMAIL_RE, "EMAIL", "[REDACTED_EMAIL]")
    _sub_pattern(_AADHAAR_RE, "AADHAAR", "[REDACTED_AADHAAR]")
    _sub_pattern(_PHONE_RE, "PHONE", "[REDACTED_PHONE]")
    _sub_pattern(_SAMAGRA_LABELED_RE, "SAMAGRA_ID", "[REDACTED_SAMAGRA_ID]", keep_group1=True)
    _sub_pattern(_SAMAGRA_BARE_RE, "SAMAGRA_ID", "[REDACTED_SAMAGRA_ID]")
    _sub_pattern(_PREFIXED_NAME_RE, "CITIZEN_NAME", "[REDACTED_NAME]", keep_group1=True)

    return redacted, masked_entities


def _compute_record_hash(
    prev_hash: str,
    timestamp: str,
    action_type: str,
    target_uid: str,
    payload_hash: str,
) -> str:
    """Compute SHA-256 link hash over canonical audit fields."""
    return _sha256(f"{prev_hash}{timestamp}{action_type}{target_uid}{payload_hash}")


def append_audit_log(
    db: Session,
    actor_role: str,
    action_type: str,
    target_uid: str,
    payload_dict: dict[str, Any],
) -> ModelAuditLog:
    """Append a tamper-evident SHA-256 hash-chained record to ModelAuditLog."""
    last_row = db.query(ModelAuditLog).order_by(ModelAuditLog.id.desc()).first()
    prev_hash = last_row.record_hash if last_row else GENESIS_HASH

    timestamp = datetime.now(timezone.utc).isoformat()
    canonical_payload = json.dumps(payload_dict, sort_keys=True, ensure_ascii=False, default=str)
    payload_hash = _sha256(canonical_payload)
    record_hash = _compute_record_hash(prev_hash, timestamp, action_type, target_uid, payload_hash)

    entry = ModelAuditLog(
        timestamp=timestamp,
        actor_role=actor_role,
        action_type=action_type,
        target_uid=target_uid,
        payload_hash=payload_hash,
        prev_hash=prev_hash,
        record_hash=record_hash,
        advisory_only=True,
        automated_punitive_action=False,
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry


def verify_audit_chain(db: Session) -> dict[str, Any]:
    """Walk all ModelAuditLog rows and verify SHA-256 chain & advisory-only governance flags."""
    rows = db.query(ModelAuditLog).order_by(ModelAuditLog.id.asc()).all()
    expected_prev = GENESIS_HASH
    corrupted_ids: list[int] = []

    for row in rows:
        expected_hash = _compute_record_hash(
            expected_prev,
            row.timestamp,
            row.action_type,
            row.target_uid,
            row.payload_hash,
        )
        flags_valid = (row.advisory_only is True) and (row.automated_punitive_action is False)
        if row.prev_hash != expected_prev or row.record_hash != expected_hash or not flags_valid:
            corrupted_ids.append(row.id)
        expected_prev = row.record_hash

    return {
        "integrity_status": "VERIFIED_INTACT" if not corrupted_ids else "TAMPER_DETECTED",
        "total_records": len(rows),
        "corrupted_records": len(corrupted_ids),
        "corrupted_ids": corrupted_ids,
    }
