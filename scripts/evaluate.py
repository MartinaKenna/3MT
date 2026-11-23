"""Evaluate a 3MT run.

There are two rounds of evaluation:
- intra-camera: identities are local to each camera
- inter-camera: identities are global across cameras
The gap between the two is the cost of the association across cameras.
"""

import json
import sqlite3
from argparse import ArgumentParser
from pathlib import Path

import motmetrics as mm
import pandas as pd
from PIL import Image

METRICS = {
    "idf1": "IDF1",
    "idp": "IDP",
    "idr": "IDR",
    "mota": "MOTA",
    "num_false_positives": "FP",
    "num_misses": "FN",
    "num_switches": "IDs",
    "num_objects": "GT",
}
COLUMNS = ["FrameId", "Id", "X", "Y", "Width", "Height"]


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--one-fps", action="store_true", help="keep one frame per second, as in the MTMMC paper")
    return parser.parse_args()


def load_gt(camera_dir):
    """Return the gt boxes of a camera as a motmetrics frame."""
    width, height = Image.open(camera_dir / "frames" / "000000.jpg").size
    gt = pd.read_csv(camera_dir / "gt.txt", names=COLUMNS)
    x1, y1 = gt.X.clip(lower=0), gt.Y.clip(lower=0)
    x2, y2 = (gt.X + gt.Width).clip(upper=width), (gt.Y + gt.Height).clip(upper=height)
    gt = gt.assign(X=x1, Y=y1, Width=x2 - x1, Height=y2 - y1)
    return gt[(gt.Width > 0) & (gt.Height > 0)]


def load_preds(output_dir, camera_id):
    """Return the pred boxes of a camera, with both their local and global id."""
    with sqlite3.connect(output_dir / "tuple-store.db") as db:
        identities = pd.read_sql("SELECT track_id, global_id FROM identity WHERE camera_id = ?", db, params=(camera_id,))
    with sqlite3.connect(output_dir / camera_id / "tracklets.db") as db:
        boxes = pd.read_sql("SELECT frame AS FrameId, track_id, x1 AS X, y1 AS Y, x2 - x1 AS Width, y2 - y1 AS Height FROM detectionrecord", db)
    return boxes.merge(identities, on="track_id")


def accumulate(gt, preds, gt_id, pred_id):
    """Match preds to gt frame by frame and return motmetrics accumulator."""
    gt = gt[["FrameId", gt_id, "X", "Y", "Width", "Height"]].set_axis(COLUMNS, axis=1)
    preds = preds[["FrameId", pred_id, "X", "Y", "Width", "Height"]].set_axis(COLUMNS, axis=1)
    return mm.utils.compare_to_groundtruth(
        gt.set_index(["FrameId", "Id"]),
        preds.set_index(["FrameId", "Id"]),
        "iou",
        distth=0.5,
    )


def load_camera(camera_dir, output_dir, one_fps):
    """Return gt and preds of a camera.

    Allow user to keep one frame per second to compare to MTMMC.
    """
    gt = load_gt(camera_dir)
    preds = load_preds(output_dir, camera_dir.name)
    if one_fps:
        fps = json.loads((camera_dir / "camera.json").read_text())["fps"]
        gt = gt[gt.FrameId % fps == 0]
        preds = preds[preds.FrameId % fps == 0]
    return gt, preds


def separate(gt, preds, index):
    """Give a camera its own frame range and its own local ids.

    Allows use to evaluate all cameras as a sequence.
    """
    offset = index * 1_000_000
    return (
        gt.assign(FrameId=gt.FrameId + offset, LocalId=gt.Id + offset),
        preds.assign(FrameId=preds.FrameId + offset, LocalId=preds.track_id + offset),
    )


if __name__ == "__main__":
    args = parse_args()

    # Load the ground truth and the predicted boxes of each camera
    cameras = [
        (camera_dir.name, *load_camera(camera_dir, args.output_dir, args.one_fps))
        for camera_dir in sorted(args.dataset_dir.iterdir())
    ]

    # Evaluate each camera separately
    accs = {name: accumulate(gt, preds, "Id", "track_id") for name, gt, preds in cameras}

    # Stack all cameras into one sequence, with frames and local ids kept apart between cameras
    separated = [separate(gt, preds, index) for index, (_, gt, preds) in enumerate(cameras)]
    all_gt = pd.concat([gt for gt, _ in separated])
    all_preds = pd.concat([preds for _, preds in separated])

    # Pool tracking quality of each camera
    accs["single-camera"] = accumulate(all_gt, all_preds, "LocalId", "LocalId")
    # Compute multi-camera tracking quality
    accs["multi-camera"] = accumulate(all_gt, all_preds, "Id", "global_id")

    # Compute the metrics of every row, save them and print them
    mh = mm.metrics.create()
    summary = mh.compute_many(list(accs.values()), names=list(accs), metrics=list(METRICS))
    summary.rename(columns=METRICS).to_json(args.output_dir / "eval.json", orient="index", indent=2)
    print(mm.io.render_summary(summary, formatters=mh.formatters, namemap=METRICS))
