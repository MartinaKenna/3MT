"""Tuple store, implemented as an SQLite DB.


The tuple store acts as an event store: it contains all observations (a.k.a. tracklets =
                                                                      belief graph nodes)
and all beliefs (a.k.a. belief graph edge). Matcher beliefs overrule tuple center beliefs,
but the latter are still logged in the db and are not overwritten.
"""

import os
from pathlib import Path
from datetime import datetime, timezone
from sqlmodel import Field, SQLModel, create_engine

DB_PATH = Path(os.environ.get("TUPLE_STORE", "output/tuple-store.db"))
OVERWRITE = os.environ.get("OVERWRITE", "1") == "1"

# Define db SCHEMA

class Tracklet(SQLModel, table=True):
    """Camera bservation."""
    camera_id: str = Field(primary_key=True)
    track_id: int = Field(primary_key=True)
    # Frame span
    start_frame: int
    end_frame: int
    # Appearence vector
    appearance: bytes
    # Time stamp
    inserted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class Belief(SQLModel, table=True):
    """Tuple center or matcher belief about identity of observations."""
    id: int | None = Field(default=None, primary_key=True)
    # Who holds the belief: `center` or `matcher`
    source: str
    # Tracklet a
    earlier_camera: str
    earlier_track: int
    # Tracklet b
    later_camera: str
    later_track: int
    # Strength of beliefe, a.k.a. weight of the correspondet edge in the belief graph
    weight: float
    # Time stamp
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class Identity(SQLModel, table=True):
    """Final identity of a tracklet.

    Written after a run is completed for evaluation purposes.
    """
    camera_id: str = Field(primary_key=True)
    track_id: int = Field(primary_key=True)
    global_id: int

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
