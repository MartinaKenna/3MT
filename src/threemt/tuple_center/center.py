"""Coordinates the tuple center."""


import logging
import threading
import numpy as np

from sqlmodel import SQLModel, Session

from threemt.tuple_center.candidates import CandidateIndex
from threemt.tuple_center.graph import BeliefGraph
from threemt.tuple_center.db import Belief, Tracklet, init_db, close_db, engine

log = logging.getLogger(__name__)

# Log the graph size every time this many tracklets have been added
LOG_GRAPH_EVERY = 20

# Define data models (used by the FastAPI)

class TrackletIn(SQLModel):
    """FastAPI model for incoming tracklet."""
    camera_id: str
    camera_url: str
    track_id: int
    start_frame: int
    end_frame: int
    appearance: list[float]


class TrackletKey(SQLModel):
    """FastAPI model for the primary key of a tracklet."""
    camera_id: str
    track_id: int


class BeliefIn(SQLModel):
    """FastAPI model for an incoming belief about two tracklets."""
    source: str
    a: TrackletKey
    b: TrackletKey
    weight: float


# ERROR

class DuplicateTrackletError(Exception):
    """The tracklet is already in the tuple center."""

class UnknownTrackletError(Exception):
    """The tracklet is not in the tuple center."""

# CORE SERVICE

class TupleCenter:
    """Tuple center core service.

    Implements context manager protocol.
    """

    def __init__(self, window, top_k, min_similarity, belief_scale, belief_bias):
        # Define LOCK
        # The write lock ensures a whole writing operation happens uninterrupted
        self.lock = threading.Lock()

        # Initialize index and graph
        self.index = CandidateIndex(window=window, k=top_k, min_similarity=min_similarity)
        self.graph = BeliefGraph()

        # Linear map from similarity to correlation clustering weight:
        # weight = scale * similarity + bias (>0 attracts, <0 repels)
        # The weight is 0 at similarity = -bias / scale
        self.belief_scale = belief_scale
        self.belief_bias = belief_bias

    def open(self):
        """Initialize db."""
        init_db()

    def close(self):
        """Close db."""
        close_db()

    # Operations

    def add_tracklet(self, t):
        """Insert new tracklet into db."""
        # Acquire lock
        with self.lock:

            # Parse TrackletIn obj into Tracklet db row
            key = (t.camera_id, t.track_id)
            vector = np.asarray(t.appearance, dtype=np.float32)
            tracklet_row = Tracklet(
                camera_id=t.camera_id,
                camera_url=t.camera_url,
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
                    source='center',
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
            # The DB keeps the raw similarity; the graph gets the signed weight
            for cand_key, sim in candidates:
                self.graph.add_belief(
                    cand_key, key, self.belief_scale * sim + self.belief_bias, 'center'
                )

            stats = self.graph.stats()
            if stats['nodes'] % LOG_GRAPH_EVERY == 0:
                log.info('Belief graph: %d nodes, %d edges', stats['nodes'], stats['edges'])

        # Return primary key
        return {'camera_id': t.camera_id, "track_id": t.track_id}

    def add_belief(self, b):
        """Insert a belief about two tracklets already in the tuple center."""
        key_a = (b.a.camera_id, b.a.track_id)
        key_b = (b.b.camera_id, b.b.track_id)

        with self.lock:
            with Session(engine) as session:
                # Check that both tracklets exist
                tracklet_a = session.get(Tracklet, key_a)
                tracklet_b = session.get(Tracklet, key_b)
                if tracklet_a is None:
                    raise UnknownTrackletError(key_a)
                if tracklet_b is None:
                    raise UnknownTrackletError(key_b)

                # The earlier tracklet is the one that ended first
                if tracklet_b.end_frame < tracklet_a.end_frame:
                    key_a, key_b = key_b, key_a

                # Write
                session.add(
                    Belief(
                        source=b.source,
                        earlier_camera=key_a[0],
                        earlier_track=key_a[1],
                        later_camera=key_b[0],
                        later_track=key_b[1],
                        weight=b.weight,
                    )
                )
                session.commit()

            # Update belief graph
            self.graph.add_belief(key_a, key_b, b.weight, b.source)

    def review(self):
        """Return the frustrated edges for matcher's review."""
        # Hold the lock so the graph isn't modified while it is clustered
        with self.lock:
            edges = self.graph.get_frustrated_edges()
            # Look up where each camera serves its tracklets
            with Session(engine) as session:
                urls = {
                    key: session.get(Tracklet, key).camera_url
                    for key in {k for a, b, _, _ in edges for k in (a, b)}
                }
        return [
            {
                "a": {"camera_id": a[0], "track_id": a[1], "camera_url": urls[a]},
                "b": {"camera_id": b[0], "track_id": b[1], "camera_url": urls[b]},
                "weight": w,
                "source": source,
            }
            for a, b, w, source in edges
        ]

    # Context manager

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
