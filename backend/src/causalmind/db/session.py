
from __future__ import annotations

from functools import lru_cache
from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from causalmind.config import settings


@lru_cache(maxsize=1)
def get_engine():
    """Create and cache the SQLAlchemy engine."""

    if not settings.database_url:
        raise RuntimeError(
            "DATABASE_URL is not configured. "
            "Set it in the environment or .env file."
        )

    return create_engine(
        settings.database_url,
        pool_pre_ping=True,
    )


@lru_cache(maxsize=1)
def get_session_factory():
    """Create and cache the database session factory."""

    return sessionmaker(
        bind=get_engine(),
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )


def get_db() -> Generator[Session, None, None]:
    """Provide a database session and always close it."""

    session = get_session_factory()()

    try:
        yield session
    finally:
        session.close()
