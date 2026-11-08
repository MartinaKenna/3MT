"""Fast API for the Tuple Center."""

from threemt.tuples.db import init_db, close_db, Tracklet, engine
from sqlmodel import SQLModel, Session

import threading
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
import numpy as np

# Create server

@asynccontextmanager
async def lifespan(app):
    # startup code
    init_db()

    yield

    # shutdown code
    close_db()

app = FastAPI(title="3MT Tuple Center", lifespan=lifespan)


# Define LOCK
# The write lock ensures a whole writing operation happens uninterrupted

write_lock = threading.Lock()


# Define API REQUEST MODELS

class TrackletIn(SQLModel):
    """FastAPI model for incoming tracklet."""
    camera_id: str
    track_id: int
    start_frame: int
    end_frame: int
    appearance: list[float]


# Register ENDPOINTS 

@app.get("/health")
def health():
    """Health check for the server."""
    return {"status": "ok"}


@app.post("/tracklets", status_code=201) # Status code for successfully added tracklet
def add_tracklet(t: TrackletIn):
    """Add tracklet to DB."""
    # Parse TrackletIn obj into Tracklet db row
    row = Tracklet(
        camera_id=t.camera_id,
        track_id=t.track_id,
        start_frame=t.start_frame,
        end_frame=t.end_frame,
        appearance=np.asarray(t.appearance, dtype=np.float32).tobytes()
    )

    # Acquire lock and start session
    with write_lock, Session(engine) as session:
        # Check that the row doesn't exist already
        if session.get(Tracklet, (t.camera_id, t.track_id)) is not None:
            raise HTTPException(status_code=409, detail='Duplicate tracklet!')

        # Write
        session.add(row)
        session.commit()

    # Return primary key
    return {'camera_id': t.camera_id, "track_id": t.track_id}
