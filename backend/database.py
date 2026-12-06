"""SQLAlchemy database configuration with automatic Vercel /tmp fallback."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

ROOT_DIR = Path(__file__).resolve().parent.parent


def resolve_db_path() -> Path:
    """Resolve SQLite database file path, using /tmp when running on Vercel."""
    override = os.getenv("SAMADHANSETU_DB_PATH")
    if override:
        return Path(override)
    if os.getenv("VERCEL") == "1":
        return Path("/tmp/samadhansetu.db")
    return ROOT_DIR / "samadhansetu.db"


def build_database_url(db_path: Path | None = None) -> str:
    """Build a SQLAlchemy SQLite connection URL."""
    target = db_path or resolve_db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{target.as_posix()}"


DATABASE_URL = build_database_url()

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    future=True,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
Base = declarative_base()


def get_db() -> Generator[Session, None, None]:
    """Yield a scoped SQLAlchemy database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create all ORM tables if they do not exist and apply additive SQLite migrations."""
    import backend.models  # noqa: F401
    from sqlalchemy import text

    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        cols = {
            row[1]
            for row in conn.execute(text("PRAGMA table_info(root_cause_clusters)")).fetchall()
        }
        if "high_alert_hotspot" not in cols:
            conn.execute(
                text(
                    "ALTER TABLE root_cause_clusters "
                    "ADD COLUMN high_alert_hotspot BOOLEAN NOT NULL DEFAULT 0"
                )
            )
        if "govt_fast_track_tier" not in cols:
            conn.execute(
                text(
                    "ALTER TABLE root_cause_clusters "
                    "ADD COLUMN govt_fast_track_tier VARCHAR(64) NOT NULL DEFAULT 'STANDARD_WARD'"
                )
            )
