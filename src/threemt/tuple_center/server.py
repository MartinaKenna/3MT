"""Fast API for the Tuple Center.

Tuple center entry point.
"""

import logging
import os
import numpy as np
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from threemt.tuple_center.center import (
    TupleCenter,
    DuplicateTrackletError,
    UnknownTrackletError,
    UnknownParticipantError,
    TrackletIn,
    BeliefIn,
    DoneIn,
)

# Attach a stderr handler to the root logger
# We set it here because this file is the tuple center entry point
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "WARNING"))
# Disable uvicorn logs
logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

# Initialize tuple center

INDEX_WINDOW = int(os.environ["INDEX_WINDOW"])
INDEX_TOP_K = int(os.environ.get("INDEX_TOP_K", "20"))
INDEX_MIN_SIMILARITY = float(os.environ["INDEX_MIN_SIMILARITY"])
BELIEF_SCALE = float(os.environ.get("BELIEF_SCALE", "1.0"))
BELIEF_BIAS = float(os.environ.get("BELIEF_BIAS", "-0.9"))
# Cameras as "id=url" pairs separated by commas
CAMERAS = dict(pair.split("=", 1) for pair in os.environ["CAMERAS"].split(","))

center = TupleCenter(
    window=INDEX_WINDOW,
    top_k=INDEX_TOP_K,
    min_similarity=INDEX_MIN_SIMILARITY,
    belief_scale=BELIEF_SCALE,
    belief_bias=BELIEF_BIAS,
    cameras=CAMERAS,
)

# Instatiate application

@asynccontextmanager
async def lifespan(app):
    # Manage center context
    # The center instantiates and kills the db
    with center:
        yield


app = FastAPI(title="3MT Tuple Center", lifespan=lifespan)


# Register ENDPOINTS

@app.get("/health")
def health():
    """Health check for the server."""
    return {"status": "ok"}


@app.post("/tracklets", status_code=201) # Status code for successfully added tracklet
def add_tracklet(t: TrackletIn):
    """Add tracklet to DB."""
    try:
        return center.add_tracklet(t)
    except DuplicateTrackletError:
        raise HTTPException(status_code=409, detail='Duplicate tracklet!')

@app.post("/beliefs", status_code=201)
def add_belief(b: BeliefIn):
    """Add a belief about two tracklets."""
    try:
        center.add_belief(b)
    except UnknownTrackletError:
        raise HTTPException(status_code=404, detail='Unknown tracklet!')

@app.post("/done", status_code=201)
def done(d: DoneIn):
    """Record that a camera or the matcher is done."""
    try:
        center.add_done(d.name)
    except UnknownParticipantError:
        raise HTTPException(status_code=404, detail='Unknown participant!')


@app.get("/status")
def status():
    """Return who is still pending."""
    return center.status()


@app.get("/review")
def review():
    """Return frustrated edges."""
    return center.review()


@app.get("/graph")
def graph():
    """Return the belief graph for the graph viewer."""
    return center.graph.snapshot()


@app.get("/viewer")
def viewer():
    """Serve the graph viewer page."""
    return FileResponse(Path(__file__).parent / "viewer.html")
