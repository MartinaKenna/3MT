"""Local tracklet storage.

The store is implemented as an SQL db and the vectors are stored as bytes.
"""

import numpy as np
from sqlmodel import Field, SQLModel, Session, create_engine, select
from pathlib import Path

# DB SCHEMA
# A Tracklet has global information and is composed of a sequence of Detections

class TrackletRecord(SQLModel, table=True):
    camera_id: str = Field(primary_key=True)
    track_id: int = Field(primary_key=True)
    start_frame: int
    end_frame: int


class DetectionRecord(SQLModel, table=True):
    camera_id: str = Field(primary_key=True)
    track_id: int = Field(primary_key=True)
    frame: int = Field(primary_key=True)
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    embedding: bytes


# Wrapper class

class TrackletStore:
    """Wrapper of the SQLite db storing the tracklets.

    Implements context manager protocol.
    """

    def __init__(self, path, overwrite=True):
        """Constructor."""
        # Overwrite previous file
        path = Path(path)
        if overwrite and path.exists():
            path.unlink(missing_ok=True)

        self.engine = create_engine(
            f"sqlite:///{path}",
            connect_args={"check_same_thread": False},
        )

        # Initialize db
        SQLModel.metadata.create_all(self.engine)

    def write(self, t):
        """Write tracklet to store."""
        with Session(self.engine) as session:

            # Write tracklet record
            session.add(
                TrackletRecord(
                    camera_id=t.camera_id,
                    track_id=t.track_id,
                    start_frame=t.frame_ids[0],
                    end_frame=t.frame_ids[-1],
                )
            )

            # Write detection records
            for frame, box, conf, emb in zip(t.frame_ids, t.boxes, t.confs, t.embeddings):
                x1, y1, x2, y2 = box.tolist()
                session.add(
                    DetectionRecord(
                        camera_id=t.camera_id,
                        track_id=t.track_id,
                        frame=frame,
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        conf=conf,
                        embedding=emb.astype("float32").tobytes(),
                    )
                )

            session.commit()

    # We have two get functions so one can be used to load all tracklet frames without embeddings
    # while the other can be used to get the embeddings of the requested tracklets.

    def get(self, track_id):
        """Return a tracklet and its detections as a dict, or None if it is unknown.

        Do not return embeddings.
        """
        with Session(self.engine) as session:
            # Execute query
            record = session.exec(
                select(TrackletRecord).where(TrackletRecord.track_id == track_id)
            ).first()
            if record is None:
                return None

            rows = session.exec(
                select(
                    DetectionRecord.frame,
                    DetectionRecord.x1,
                    DetectionRecord.y1,
                    DetectionRecord.x2,
                    DetectionRecord.y2,
                    DetectionRecord.conf,
                )
                .where(DetectionRecord.track_id == track_id)
                .order_by(DetectionRecord.frame)
            ).all()

        return {
            "camera_id": record.camera_id,
            "track_id": record.track_id,
            "start_frame": record.start_frame,
            "end_frame": record.end_frame,
            "detections": [
                {"frame": frame, "box": [x1, y1, x2, y2], "conf": conf}
                for frame, x1, y1, x2, y2, conf in rows
            ],
        }

    def get_embeddings(self, track_id, frames):
        """Return embeddings for the given frames of a tracklet."""
        with Session(self.engine) as session:

            # Execute query
            rows = session.exec(
                select(DetectionRecord.frame, DetectionRecord.embedding)
                .where(DetectionRecord.track_id == track_id)
                .where(DetectionRecord.frame.in_(frames))
            ).all()
        return {
            frame: np.frombuffer(embedding, dtype=np.float32).tolist()
            for frame, embedding in rows
        }

    def close(self):
        """Release engine"""
        self.engine.dispose()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
