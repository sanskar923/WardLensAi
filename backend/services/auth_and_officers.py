"""Role-based authentication (Citizen vs Govt Officer) and MP officer assignment roster."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
import uuid
from typing import Any

from fastapi import HTTPException, Request
from sqlalchemy.orm import Session

from backend.models import RootCauseCluster

_EPHEMERAL_SECRET = secrets.token_urlsafe(32)


def _get_token_secret() -> bytes:
    """Return signing key from environment or ephemeral process CSPRNG key."""
    return (os.getenv("SAMADHANSETU_TOKEN_SECRET") or _EPHEMERAL_SECRET).encode("utf-8")


SEEDED_OFFICERS: list[dict[str, Any]] = [
    {
        "officer_id": "OFF-NN-BHO",
        "name": "Er. Amitabh Verma",
        "designation": "City Engineer (BMC Bhopal)",
        "department": "Nagar Nigam (Urban Admin)",
        "canonical_departments": ["Urban Administration & Roads", "Urban Administration & Sanitation", "Urban Administration & Municipal Services"],
        "district": "Bhopal",
        "ward": "Kolar Road / MP Nagar",
    },
    {
        "officer_id": "OFF-PHE-BHO",
        "name": "Er. Rajesh Shrivastava",
        "designation": "Executive Engineer (PHE Bhopal)",
        "department": "PHE - Water Supply",
        "canonical_departments": ["PHE - Water Supply"],
        "district": "Bhopal",
        "ward": "Kolar Road Ward 80",
    },
    {
        "officer_id": "OFF-NN-IND",
        "name": "Er. Anjali Kulkarni",
        "designation": "Chief Engineer Roads (IMC Indore)",
        "department": "Nagar Nigam (Urban Admin)",
        "canonical_departments": ["Urban Administration & Roads", "Urban Administration & Sanitation"],
        "district": "Indore",
        "ward": "Vijay Nagar Ward 24",
    },
    {
        "officer_id": "OFF-DIS-JAB",
        "name": "Er. Ritu Thakur",
        "designation": "DGM Operations (MPPoKVVCL Jabalpur)",
        "department": "Energy / DISCOM",
        "canonical_departments": ["Energy / DISCOM"],
        "district": "Jabalpur",
        "ward": "Adhartal Ward 15",
    },
    {
        "officer_id": "OFF-FCS-GWA",
        "name": "Shri Arvind Kushwah",
        "designation": "District Supply Officer (Gwalior)",
        "department": "Food & Civil Supplies",
        "canonical_departments": ["Food & Civil Supplies"],
        "district": "Gwalior",
        "ward": "Lashkar Ward 9",
    },
    {
        "officer_id": "OFF-NN-UJJ",
        "name": "Er. Vikram Rathore",
        "designation": "Executive Engineer (UMC Ujjain)",
        "department": "Nagar Nigam (Urban Admin)",
        "canonical_departments": ["Urban Administration & Roads"],
        "district": "Ujjain",
        "ward": "Freeganj Ward 11",
    },
    {
        "officer_id": "OFF-CM-181",
        "name": "Dr. Kavita Deshmukh, IAS",
        "designation": "State Nodal Officer (CM Helpline 181 Cell)",
        "department": "CM Helpline 181 Nodal Cell",
        "canonical_departments": [
            "PHE - Water Supply",
            "Energy / DISCOM",
            "Urban Administration & Roads",
            "Food & Civil Supplies",
        ],
        "district": "Bhopal",
        "ward": "State Monitoring Cell",
    },
]


def _b64_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64_decode(encoded: str) -> bytes:
    pad = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + pad)


def create_session_token(claims: dict[str, Any], ttl_seconds: int = 86400) -> str:
    """Create an HMAC-SHA256 signed session token containing role claims."""
    payload = {
        **claims,
        "iat": int(time.time()),
        "exp": int(time.time()) + ttl_seconds,
    }
    payload_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload_b64 = _b64_encode(payload_bytes)
    sig = hmac.new(_get_token_secret(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64_encode(sig)}"


def verify_session_token(token: str) -> dict[str, Any]:
    """Verify HMAC signature and expiration of an X-Role-Token session token."""
    try:
        payload_b64, sig_b64 = token.strip().split(".", 1)
        expected_sig = hmac.new(_get_token_secret(), payload_b64.encode("ascii"), hashlib.sha256).digest()
        provided_sig = _b64_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            raise ValueError("Invalid token signature.")
        claims = json.loads(_b64_decode(payload_b64).decode("utf-8"))
        if int(claims.get("exp", 0)) < int(time.time()):
            raise ValueError("Session token expired.")
        return claims
    except Exception as exc:
        raise HTTPException(status_code=401, detail=f"Invalid X-Role-Token: {exc}") from exc


def authenticate_user(
    role: str,
    name: str | None = None,
    mobile: str | None = None,
    citizen_id: str | None = None,
    officer_id: str | None = None,
    password: str | None = None,
    department: str | None = None,
    demo_mode: bool = False,
) -> dict[str, Any]:
    """Authenticate either a CITIZEN or a GOVT_OFFICER and return signed session token."""
    normalized_role = (role or "").strip().upper()

    if normalized_role == "CITIZEN":
        citizen_name = (name or "Citizen User").strip()
        ident = (citizen_id or mobile or f"CIT-{uuid.uuid4().hex[:6].upper()}").strip()
        if not ident:
            raise HTTPException(status_code=400, detail="Citizen mobile or citizen_id is required.")
        claims = {
            "role": "CITIZEN",
            "name": citizen_name,
            "citizen_id": ident,
        }
        token = create_session_token(claims)
        return {
            "token": token,
            "role": "CITIZEN",
            "name": citizen_name,
            "citizen_id": ident,
            "advisory_only": True,
        }

    if normalized_role == "GOVT_OFFICER":
        oid = (officer_id or "").strip().upper()
        pwd = (password or "").strip()
        match = next((o for o in SEEDED_OFFICERS if o["officer_id"] == oid), None)
        configured_passcode = os.getenv("SAMADHANSETU_OFFICER_PASSCODE", "").strip()
        allow_demo = os.getenv("SAMADHANSETU_ALLOW_DEMO_AUTH", "1") == "1"

        demo_authorized = bool(demo_mode and allow_demo and not pwd)
        passcode_authorized = bool(configured_passcode and pwd and hmac.compare_digest(pwd, configured_passcode))
        if not match or not (demo_authorized or passcode_authorized):
            raise HTTPException(status_code=401, detail="Invalid Govt Officer ID or password.")
        if department and department.strip():
            req_dept = department.strip().lower()
            allowed = {match["department"].lower(), *(d.lower() for d in match["canonical_departments"])}
            if match["department"] != "CM Helpline 181 Nodal Cell" and req_dept not in allowed:
                raise HTTPException(
                    status_code=401,
                    detail=f"Officer '{oid}' is assigned to '{match['department']}', not '{department}'.",
                )
        claims = {
            "role": "GOVT_OFFICER",
            "officer_id": match["officer_id"],
            "officer_name": match["name"],
            "designation": match["designation"],
            "department": match["department"],
            "assigned_district": match["district"],
        }
        token = create_session_token(claims)
        return {
            "token": token,
            "role": "GOVT_OFFICER",
            "officer_id": match["officer_id"],
            "officer_name": match["name"],
            "designation": match["designation"],
            "department": match["department"],
            "assigned_district": match["district"],
            "assigned_ward": match["ward"],
            "advisory_only": True,
        }

    raise HTTPException(status_code=400, detail=f"Unsupported role '{role}'. Use 'CITIZEN' or 'GOVT_OFFICER'.")


def enforce_officer_if_token_present(request: Request) -> dict[str, Any] | None:
    """Allow headerless legacy calls, but strictly block CITIZEN X-Role-Token with HTTP 403."""
    token = request.headers.get("X-Role-Token") or request.headers.get("x-role-token")
    if not token:
        return None
    claims = verify_session_token(token)
    if claims.get("role") != "GOVT_OFFICER":
        raise HTTPException(
            status_code=403,
            detail="Forbidden: Govt Officer credentials required",
        )
    return claims


def get_officers_directory(db: Session) -> list[dict[str, Any]]:
    """Return full MP district/ward officer directory enriched with live cluster & SLA metrics."""
    clusters = db.query(RootCauseCluster).all()
    directory: list[dict[str, Any]] = []

    for officer in SEEDED_OFFICERS:
        if officer["department"] == "CM Helpline 181 Nodal Cell":
            assigned = clusters
        else:
            assigned = [
                c
                for c in clusters
                if c.assigned_officer_name == officer["name"]
                or (
                    c.district == officer["district"]
                    and c.department in officer["canonical_departments"]
                )
            ]

        active_clusters = sum(1 for c in assigned if c.intervention_status != "ACTION_CLOSED")
        escalated = sum(1 for c in assigned if c.sla_status == "ESCALATED_TO_CM_HELPLINE")
        bounce_alerts = sum(1 for c in assigned if c.bounce_alert)
        total_assigned = len(assigned)
        sla_compliance_pct = (
            round(((total_assigned - escalated) / total_assigned) * 100.0, 1)
            if total_assigned > 0
            else 100.0
        )

        directory.append(
            {
                "officer_id": officer["officer_id"],
                "name": officer["name"],
                "designation": officer["designation"],
                "department": officer["department"],
                "district": officer["district"],
                "ward": officer["ward"],
                "active_clusters": active_clusters,
                "total_clusters": total_assigned,
                "ping_pong_alerts": bounce_alerts,
                "sla_compliance_pct": sla_compliance_pct,
            }
        )

    return directory
