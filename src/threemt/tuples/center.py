"""Coordinates the tuple center."""


import threading
import numpy as np

from sqlmodel import SQLModel, Session

from threemt.tuples.candidates import CandidateIndex
from threemt.tuples.graph import BeliefGraph
from threemt.tuples.db import Belief, Tracklet, init_db, close_db, engine

# Define data models (used by the FastAPI)

class TrackletIn(SQLModel):
    """FastAPI model for incoming tracklet."""
    camera_id: str
    track_id: int
    start_frame: int
    end_frame: int
    appearance: list[float]


# ERROR

class DuplicateTrackletError(Exception):
    """The tracklet is already in the tuple center."""

# CORE SERVICE

class TupleCenter:
    """Tuple center core service.

    Implements context manager protocol.
    """

    def __init__(self, window, top_k):
        # Define LOCK
        # The write lock ensures a whole writing operation happens uninterrupted
        self.lock = threading.Lock()

        # Initialize index and graph
        self.index = CandidateIndex(window=window, k=top_k)
        self.graph = BeliefGraph()

    def open(self):
        """Initialize db."""
        init_db()

    def close(self):
        """Close db."""
        close_db()

    # DB Operations

    def add_tracklet(self, t):
        """Insert new tracklet into db."""
        # Acquire lock
        with self.lock:

            # Parse TrackletIn obj into Tracklet db row
            key = (t.camera_id, t.track_id)
            vector = np.asarray(t.appearance, dtype=np.float32)
            tracklet_row = Tracklet(
                camera_id=t.camera_id,
                track_id=t.track_id,
                start_frame=t.start_frame,
                end_frame=t.end_frame,
                appearance=vector.tobytes()
            )

            # Retrieve top k candidates (tracklets that ended before this one started)
            candidates = self.index.search(t.start_frame, vector)

            # Initialize Belief db rows: one per candidate, weighted by similarity
            belief_rows = [
                Belief(
                    source="center",
                    earlier_camera=cand_key[0],
                    earlier_track=cand_key[1],
                    later_camera=t.camera_id,
                    later_track=t.track_id,
                    weight=sim,
                )
                for cand_key, sim in candidates
            ]

            # Start session
            with Session(engine) as session:
                # Check that the row doesn't exist already
                if session.get(Tracklet, key) is not None:
                    raise DuplicateTrackletError(key)

                # Write
                session.add(tracklet_row)
                for belief_row in belief_rows:
                    session.add(belief_row)
                session.commit()

            # Update candidate index and belief graph
            self.index.add(key, t.end_frame, vector)
            self.graph.add_tracklet(key)
            for cand_key, sim in candidates:
                self.graph.add_belief(cand_key, key, sim)

        # Return primary key
        return {'camera_id': t.camera_id, "track_id": t.track_id}

    # Context manager

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
