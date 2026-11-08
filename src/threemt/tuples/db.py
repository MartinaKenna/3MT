"""Tuple store.

Implemented as an SQLite DB.
"""

import os
from pathlib import Path
from datetime import datetime, timezone
from sqlmodel import Field, SQLModel, create_engine

DB_PATH = Path(os.environ.get("TUPLE_STORE", "output/tuple-store.db"))
OVERWRITE = os.environ.get("OVERWRITE", "1") == "1"

# Define db SCHEMA 

class Tracklet(SQLModel, table=True):
    camera_id: str = Field(primary_key=True)
    track_id: int = Field(primary_key=True)
    start_frame: int
    end_frame: int
    appearance: bytes
    inserted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))



# Create db

engine = create_engine(
    f"sqlite:///{DB_PATH}",
    connect_args={"check_same_thread": False},
)


def init_db():
    """Initilize db."""
    # Delelete previous store
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OVERWRITE:
        DB_PATH.unlink(missing_ok=True)

    SQLModel.metadata.create_all(engine)

def close_db():
    """Shutdown db."""
    engine.dispose()
