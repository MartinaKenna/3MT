"""Coordinates the tuple center."""


import logging
import threading
import time

import numpy as np
from sqlmodel import SQLModel, Session, delete

from threemt.tuple_center.candidates import CandidateIndex
from threemt.tuple_center.graph import BeliefGraph
from threemt.tuple_center.db import Belief, Identity, Tracklet, init_db, close_db, engine

log = logging.getLogger(__name__)

# Log the graph size every time this many tracklets have been added
LOG_GRAPH_EVERY = 20

# Define data models (used by the FastAPI)

class TrackletIn(SQLModel):
    """FastAPI model for incoming tracklet."""
    camera_id: str
    track_id: int
    start_frame: int
    end_frame: int
    appearance: list[float]


class TrackletKey(SQLModel):
    """FastAPI model for the primary key of a tracklet."""
    camera_id: str
    track_id: int


class FrameIn(SQLModel):
    """FastAPI model for a camera ready to process a frame."""
    camera_id: str
    frame: int


class DoneIn(SQLModel):
    """FastAPI model for a participant reporting it is done."""
    name: str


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

class UnknownParticipantError(Exception):
    """The participant is not a camera of the tuple center or the matcher."""

# CORE SERVICE

class TupleCenter:
    """Tuple center core service.

    Implements context manager protocol.
    """

    def __init__(self, window, top_k, min_similarity, calibration, review_margin, refine_interval, cameras):
        # Camera id -> URL where the camera serves its tracklets
        self.camera_urls = cameras

        # Participants that finished their work
        self.expected = set(cameras) | {'matcher'}
        self.done = set()

        # Synced cameras
        self.camera_frames = {camera: -1 for camera in cameras}
        self.frame_ready = threading.Condition()

        # Define LOCK
        # The write lock ensures a whole writing operation happens uninterrupted
        self.lock = threading.Lock()

        # Initialize index and graph
        self.index = CandidateIndex(window=window, k=top_k, min_similarity=min_similarity)
        self.graph = BeliefGraph()

        self.calibration = calibration
        # The matcher reviews the center's edges whose weight is within this margin of 0
        self.review_margin = review_margin

        # GAEC after every change of the graph, refined every refine_interval seconds (off if interval is 0)
        self.refine_interval = refine_interval
        self.changed = threading.Event()
        # Prevent the final identity write and the loop write to interfere
        self.identity_lock = threading.Lock()
        self.final = False

    def open(self):
        """Initialize db and start keeping the identities up to date."""
        init_db()
        threading.Thread(target=self.cluster_loop, name="clustering", daemon=True).start()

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
                self.graph.add_belief(cand_key, key, self.calibration.weight(sim), 'center')
            self.changed.set()

            stats = self.graph.stats()
            if stats['nodes'] % LOG_GRAPH_EVERY == 0:
                log.info('Belief graph: %d nodes, %d edges', stats['nodes'], stats['edges'])

        # Return primary key
        return {'camera_id': t.camera_id, "track_id": t.track_id}

    def add_beliefs(self, beliefs):
        """Insert beliefs about tracklets already in the tuple center."""
        edges = []
        with self.lock:
            with Session(engine) as session:
                for b in beliefs:
                    key_a = (b.a.camera_id, b.a.track_id)
                    key_b = (b.b.camera_id, b.b.track_id)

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
                    edges.append((key_a, key_b, b.weight, b.source))
                session.commit()

            # Update belief graph
            for key_a, key_b, weight, source in edges:
                self.graph.add_belief(key_a, key_b, weight, source)
            self.changed.set()

    def review(self):
        """Return the uncertain edges for matcher's review."""
        edges = self.graph.get_uncertain_edges(self.review_margin)
        return [
            {
                "a": {"camera_id": a[0], "track_id": a[1], "camera_url": self.camera_urls[a[0]]},
                "b": {"camera_id": b[0], "track_id": b[1], "camera_url": self.camera_urls[b[0]]},
                "weight": w,
                "source": source,
            }
            for a, b, w, source in edges
        ]

    def wait_frame(self, camera_id, frame):
        """Return once every camera is ready to process the frame.

        Keep cameras synchronized when running on shared resource
        (If a single GPU is used for the cameras and matcher they can get out of step).
        """
        with self.frame_ready:
            self.camera_frames[camera_id] = frame
            self.frame_ready.notify_all()
            self.frame_ready.wait_for(
                lambda: all(f >= frame or c in self.done for c, f in self.camera_frames.items())
            )

    def add_done(self, name):
        """Record that a camera or the matcher is done."""
        if name not in self.expected:
            raise UnknownParticipantError(name)
        # Save the final identities at the end of the run
        if self.expected <= self.done | {name}:
            self.write_identities(refine=self.refine_interval > 0, final=True)
        with self.frame_ready:
            self.done.add(name)
            self.frame_ready.notify_all()
        log.info('%s is done, waiting for %s', name, sorted(self.expected - self.done))

    def cluster_loop(self):
        """Refine clustering every self.refine_interval."""
        last_refine = time.monotonic()
        while True:
            # Sleep until a tracklet or a belief is added
            self.changed.wait()
            # Clear before clustering, so a change that arrives during the clustering is not lost
            self.changed.clear()
            # Refine at most every refine_interval seconds
            refine = self.refine_interval > 0 and time.monotonic() - last_refine >= self.refine_interval
            if refine:
                last_refine = time.monotonic()
            # Cluster the whole current graph and replace the stored identities.
            self.write_identities(refine)

    def write_identities(self, refine, final=False):
        """Cluster the graph and save the identities to db."""
        with self.identity_lock:
            if self.final:
                return
            self.final = final
            clusters = self.graph.cluster(refine)
            with Session(engine) as session:
                session.exec(delete(Identity))
                session.add_all(
                    Identity(camera_id=camera_id, track_id=track_id, global_id=global_id)
                    for global_id, cluster in enumerate(clusters)
                    for camera_id, track_id in cluster
                )
                session.commit()
        log.log(logging.INFO if final else logging.DEBUG, 'Stored %d identities%s', len(clusters), ' (final)' if final else '')

    def status(self):
        """Report done status."""
        return {
            "pending": sorted(self.expected - self.done),
            "cameras_done": set(self.camera_urls) <= self.done,
            "complete": self.expected <= self.done,
        }

    # Context manager

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
