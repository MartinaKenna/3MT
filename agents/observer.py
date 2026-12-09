"""Read-only observation of workspace state and atomic local persistence."""

from dataclasses import asdict
import json
import logging
import os
from pathlib import Path
import tempfile
from typing import Any

from agents.workspace import TupleCentre

LOGGER = logging.getLogger(__name__)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def snapshot(workspace: TupleCentre, label: str) -> dict:
    return dict(schema_version=1, label=label, revision=workspace.revision, identity_revision=workspace.identity_revision,
                observations=[asdict(o) for o in workspace.inspect()],
                observation_beliefs=[asdict(b) for b in workspace.inspect_beliefs()],
                tracks=[asdict(t) for t in workspace.inspect_tracks()],
                beliefs=[asdict(b) for b in workspace.inspect_track_beliefs()],
                requests=[asdict(r) for r in workspace.inspect_requests()],
                results=[asdict(r) for r in workspace.inspect_results()],
                identity_views=[asdict(v) for v in workspace.inspect_identity_views()],
                camera_frames=[asdict(frame) for frame in workspace.inspect_camera_frames()],
                global_frames=[dict(frame_id=frame_id, observations=[asdict(o) for o in observations])
                               for frame_id, observations in workspace.inspect_global_frames()])


class ObserverAgent:
    """One observer per new run directory; never creates identity decisions."""

    def __init__(self, workspace: TupleCentre, directory: Path) -> None:
        self.workspace, self.directory = workspace, directory
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError('Observer requires an empty run directory; preserve previous runs')
        directory.mkdir(parents=True, exist_ok=True)
        self._revision = -1
        self.entries: list[dict] = []

    def poll(self, label: str = 'Workspace update') -> Path | None:
        if self.workspace.revision == self._revision:
            return None
        data = snapshot(self.workspace, label)
        filename = f'snapshot-{len(self.entries):03d}.json'
        path = self.directory / filename
        atomic_json(path, data)
        # Publish the index only after the referenced snapshot is complete.
        entries = self.entries + [dict(file=filename, label=label, revision=data['revision'])]
        atomic_json(self.directory / 'index.json', dict(schema_version=1, snapshots=entries))
        self.entries, self._revision = entries, data['revision']
        LOGGER.info('Observer persisted revision %s: %s', self._revision, path.name)
        return path
