"""Local tracklet storage.

The store is implemented as an SQL db and the vectors are stored as bytes.
"""

from sqlmodel import Field, SQLModel, Session, create_engine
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

        self.engine = create_engine(f"sqlite:///{path}")
        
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

    def close(self):
        """Release engine"""
        self.engine.dispose()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

