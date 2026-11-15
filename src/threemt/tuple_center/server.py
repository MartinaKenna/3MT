"""Fast API for the Tuple Center.

Tuple center entry point.
"""

import logging
import os
import numpy as np
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from threemt.tuple_center.center import (
    TupleCenter,
    DuplicateTrackletError,
    UnknownTrackletError,
    TrackletIn,
    BeliefIn,
)

# Attach a stderr handler to the root logger
# We set it here because this file is the tuple center entry point
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "WARNING"))
# Disable uvicorn logs
logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

# Initialize tuple center

frame_rate = 59
INDEX_WINDOW = int(os.environ.get("INDEX_WINDOW", str(2 * 60 * frame_rate))) # default = 2 min
INDEX_TOP_K = int(os.environ.get("INDEX_TOP_K", "20"))
BELIEF_SCALE = float(os.environ.get("BELIEF_SCALE", "1.0"))
BELIEF_BIAS = float(os.environ.get("BELIEF_BIAS", "-0.9"))

center = TupleCenter(
    window=INDEX_WINDOW,
    top_k=INDEX_TOP_K,
    belief_scale=BELIEF_SCALE,
    belief_bias=BELIEF_BIAS,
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

@app.get("/review")
def review():
    """Return frustrated edges."""
    return center.review()
