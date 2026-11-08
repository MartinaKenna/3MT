"""Tuple store.

Implemented as an SQLite DB.
"""

import os
from datetime import datetime, timezone
from sqlmodel import Field, SQLModel, create_engine

DB_PATH = os.environ.get("TUPLE_STORE", "output/tuple-store.db")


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
    SQLModel.metadata.create_all(engine)
