"""SQLAlchemy ORM models for SamadhanSetu CM Helpline 181."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from backend.database import Base


def _utcnow() -> datetime:
    """Return timezone-naive UTC datetime for consistent SQLite storage."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class RootCauseCluster(Base):
    """Aggregated preventive root-cause cluster across related civic grievances."""

    __tablename__ = "root_cause_clusters"

    id = Column(Integer, primary_key=True, index=True)
    cluster_uid = Column(String(64), unique=True, nullable=False, index=True)
    district = Column(String(128), nullable=False, index=True)
    block_ward = Column(String(128), nullable=False, index=True)
    department = Column(String(128), nullable=False, index=True)
    taxonomy_category = Column(String(160), nullable=False, index=True)
    root_cause_summary = Column(Text, nullable=False)
    explainable_keywords_json = Column(Text, nullable=False, default="[]")
    preventive_recommendation = Column(Text, nullable=False)
    ticket_count = Column(Integer, nullable=False, default=1)
    repeat_count = Column(Integer, nullable=False, default=0)
    bounce_alert = Column(Boolean, nullable=False, default=False)
    high_alert_hotspot = Column(Boolean, nullable=False, default=False, index=True)
    govt_fast_track_tier = Column(String(64), nullable=False, default="STANDARD_WARD", index=True)
    assigned_officer_name = Column(String(128), nullable=False)
    assigned_officer_role = Column(String(128), nullable=False)
    sla_deadline_hours = Column(Integer, nullable=False, default=72)
    hours_elapsed = Column(Float, nullable=False, default=0.0)
    sla_status = Column(String(64), nullable=False, default="ON_TRACK", index=True)
    escalation_log = Column(Text, nullable=True)
    intervention_status = Column(String(64), nullable=False, default="PENDING_REVIEW", index=True)
    officer_notes = Column(Text, nullable=True)
    before_after_verified = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime, nullable=False, default=_utcnow)
    updated_at = Column(DateTime, nullable=False, default=_utcnow, onupdate=_utcnow)

    tickets = relationship("GrievanceTicket", back_populates="cluster", cascade="all, delete-orphan")


class GrievanceTicket(Base):
    """PII-redacted individual citizen grievance ticket linked to a RootCauseCluster."""

    __tablename__ = "grievance_tickets"

    id = Column(Integer, primary_key=True, index=True)
    ticket_uid = Column(String(64), unique=True, nullable=False, index=True)
    redacted_text = Column(Text, nullable=False)
    language_detected = Column(String(32), nullable=False, default="en")
    department = Column(String(128), nullable=False, index=True)
    taxonomy_category = Column(String(160), nullable=False, index=True)
    district = Column(String(128), nullable=False, index=True)
    block_ward = Column(String(128), nullable=False, index=True)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    reopen_count = Column(Integer, nullable=False, default=0)
    is_repeat = Column(Boolean, nullable=False, default=False)
    transfer_bounce_count = Column(Integer, nullable=False, default=0)
    transfer_history_json = Column(Text, nullable=False, default="[]")
    media_status = Column(String(64), nullable=False, default="NO_MEDIA")
    media_phash = Column(String(32), nullable=True, index=True)
    media_evidence_path = Column(String(512), nullable=True)
    cluster_id = Column(Integer, ForeignKey("root_cause_clusters.id"), nullable=True, index=True)
    created_at = Column(DateTime, nullable=False, default=_utcnow)

    cluster = relationship("RootCauseCluster", back_populates="tickets")


class ModelAuditLog(Base):
    """Tamper-evident SHA-256 hash-chained audit ledger (advisory only, zero automated punitive action)."""

    __tablename__ = "model_audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True, index=True)
    timestamp = Column(String(64), nullable=False)
    actor_role = Column(String(64), nullable=False)
    action_type = Column(String(64), nullable=False, index=True)
    target_uid = Column(String(64), nullable=False, index=True)
    payload_hash = Column(String(64), nullable=False)
    prev_hash = Column(String(64), nullable=False)
    record_hash = Column(String(64), nullable=False)
    advisory_only = Column(Boolean, nullable=False, default=True)
    automated_punitive_action = Column(Boolean, nullable=False, default=False)
