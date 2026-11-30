"""Per-request dependencies: a database session and the Redis client."""
from collections.abc import Iterator

from sqlalchemy.orm import Session

from app import order_queue
from app.adapter import YardConfig, load_yard_config
from app.db.session import SessionLocal

_redis = order_queue.connect()  # one client for the whole API; connects lazily
_yard_config: YardConfig | None = None

def get_session() -> Iterator[Session]:
    """Database session for one request; uncommited changes are rolled back when it closes."""
    with SessionLocal() as session:
        yield session

def get_redis():
    return _redis


def get_yard_config() -> YardConfig:
    """Deployed model's yard config (no network), loaded and layout-checked on first use."""
    global _yard_config
    if _yard_config is None:
        with SessionLocal() as session:
            _yard_config = load_yard_config(session)
    return _yard_config
