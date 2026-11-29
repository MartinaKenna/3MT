"""Fit the calibrations that map similarities to belief weights.

The center calibration is fitted on candidate pairs, i.e. the pairs the tuple center forms beliefs on.
The matcher calibration is fitted on the candidate pairs the matcher reviews,
i.e. those whose center weight is within the review margin.
"""

import json
import logging
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm

from threemt.camera.camera import track_frame
from threemt.camera.detector import GroundTruthDetector, YOLODetector
from threemt.camera.frames import ImageFrameStore
from threemt.camera.reid import OSNetReID
from threemt.camera.server import sample_detections
from threemt.camera.source import FrameSource
from threemt.camera.tracker import BotSortTracker, GroundTruthTracker
from threemt.camera.tracklet_builder import Tracklet
from threemt.matcher.scorer import Scorer, embedding_similarity
from threemt.matcher.solider import SoliderReID
from threemt.tuple_center.calibration import Calibration
from threemt.tuple_center.candidates import CandidateIndex

log = logging.getLogger(__name__)

# Smallest IoU needed to associated a pred with a gt
MIN_IOU = 0.5

# Calibration split
CALIB_FRAC = 0.2

def num_calib_frames(num_frames):
    """Return number of frames held out for calibration."""
    return num_frames - int(num_frames * (1 - CALIB_FRAC))


def iou(a, b):
    """Return the IoU matrix of two arrays of xyxy boxes."""
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    area = lambda boxes: np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    return intersection / (area(a)[:, None] + area(b)[None, :] - intersection)


def match_gt_ids(pred_boxes, gt_detections):
    """Match preds to gt via Hungarian matching.

    Meant to run on each frame independently.
    """
    ious = iou(pred_boxes, gt_detections[:, :4])
    ious[ious < MIN_IOU] = 0
    gt_ids = [None] * len(pred_boxes)

    # Hungarian matching
    pred_indices, gt_indices = linear_sum_assignment(ious, maximize=True)

    for pred_idx, gt_idx in zip(pred_indices, gt_indices):
        if ious[pred_idx, gt_idx] > 0:
            gt_ids[pred_idx] = int(gt_detections[gt_idx, 6])
    return gt_ids


def extract_tracklets(camera_dir, yolo, reid, patience, use_gt):
    """Run camera tracker on the held-out frames to get predicted tracklets and match each detection to a gt identity."""
    source = FrameSource(camera_dir)
    gt_detector = GroundTruthDetector(source.gt)
    detector = gt_detector if use_gt else yolo
    tracker = GroundTruthTracker(patience=patience) if use_gt else BotSortTracker(patience=patience)

    # Retrieve annotated frames
    annotated = set(source.gt)
    tracklets, matched_gt_ids = {}, {}
    for idx in tqdm(range(source.num_frames - num_calib_frames(source.num_frames), source.num_frames), desc=camera_dir.name):
        frame = cv2.imread(str(camera_dir / "frames" / f"{idx:06d}.jpg"))
        pred_tracks, embeddings = track_frame(idx, frame, detector, reid, tracker)
        frame_gt_ids = match_gt_ids(pred_tracks[:, :4], gt_detector.detect(idx, frame))
        for (x1, y1, x2, y2, track_id, conf, _, det_idx), gt_id in zip(pred_tracks, frame_gt_ids):
            key = (camera_dir.name, int(track_id))
            tracklets.setdefault(key, Tracklet(*key)).add(idx, np.array([x1, y1, x2, y2]), conf, embeddings[int(det_idx)])
            if idx in annotated:
                matched_gt_ids.setdefault(key, []).append(gt_id)

    # Tracklets without annotated frames get their own id
    gt_ids = {key: key for key in tracklets}
    for key, tracklet_gt_ids in matched_gt_ids.items():
        gt_id = Counter(tracklet_gt_ids).most_common(1)[0][0]
        gt_ids[key] = key if gt_id is None else gt_id

    false_positives = sum(gt_id == key for key, gt_id in gt_ids.items())
    log.info("%s: %d tracklets, %d false positives", camera_dir.name, len(tracklets), false_positives)
    return tracklets, gt_ids


def candidate_pairs(tracklets, window, top_k):
    """Return candidate pairs.

    Candidate pairs are tracklet pairs the tuple center would form beliefs on.
    """
    index = CandidateIndex(k=top_k, window=window)
    pairs = []
    for key, tracklet in sorted(tracklets.items(), key=lambda item: item[1].frame_ids[-1]):
        pairs += [(candidate, key, sim) for candidate, sim in index.search(key, tracklet.frame_ids[0], tracklet.appearance)]
        index.add(key, tracklet.frame_ids[-1], tracklet.appearance)
    return pairs


def served_tracklet(camera_dir, tracklet, max_frames):
    """Return a tracklet with the crops and at most max_frames detections.

    Emulates how tracklets are served to the matcher by the camera.
    """
    frames = ImageFrameStore(camera_dir / "frames")
    detections = [{"frame": frame, "box": box} for frame, box in zip(tracklet.frame_ids, tracklet.boxes)]
    return {"detections": [{"crop": frames.read_crop(d["frame"], d["box"])} for d in sample_detections(detections, max_frames)]}


def matcher_similarities(pairs, tracklets, camera_dirs, scorer, max_frames):
    """Return the matcher's similarity of each pair.

    Each tracklet is embedded once and its crops are dropped right away:
    a crop is a view of its whole frame, so keeping the crops would keep all those frames in memory.
    """
    keys = {key for a, b, _ in pairs for key in (a, b)}
    embeddings = {
        key: scorer.embed(served_tracklet(camera_dirs[key[0]], tracklets[key], max_frames))
        for key in tqdm(keys, desc="matcher")
    }
    return [embedding_similarity(embeddings[a], embeddings[b]) for a, b, _ in pairs]


def fit(sims, same, path):
    """Calibrate on similarities and save paramters as json."""
    model = LogisticRegression(C=np.inf).fit(np.array(sims)[:, None], same)
    params = {"scale": float(model.coef_[0, 0]), "bias": float(model.intercept_[0])}
    path.write_text(json.dumps(params, indent=2))
    log.info(
        "Saved %s: scale %.2f, bias %.2f, weight 0 at similarity %.3f",
        path, params["scale"], params["bias"], -params["bias"] / params["scale"],
    )


def load_settings():
    """Load .env file."""
    lines = Path(".env").read_text().splitlines()
    return dict(line.split("=", 1) for line in lines if line and not line.startswith("#"))


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("dataset_dirs", type=Path, nargs="+", help="train dataset dirs, each with one directory per camera of the same scene")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    settings = load_settings()

    # Configure logs
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)

    use_gt = settings["USE_GT"] == "1"
    log.info("Extracting tracklets from %s with %s", args.dataset_dirs, "ground truth" if use_gt else "detections")
    # Load the models
    yolo = None if use_gt else YOLODetector(weights=settings["YOLO_WEIGHTS"], imgsz=int(settings["DETECTOR_IMGSZ"]))
    osnet = OSNetReID(weights=settings["OSNET_WEIGHTS"])
    scorer = Scorer(SoliderReID(weights=settings["SOLIDER_WEIGHTS"]), calibration=None)

    # Pred tracklets of all cameras, and the gt id of each box
    # Candidate pairs with their reid similarities are formed within each dataset dir, as the tuple center would
    camera_dirs = {camera_dir.name: camera_dir for dataset_dir in args.dataset_dirs for camera_dir in sorted(dataset_dir.iterdir())}
    tracklets, gt_ids, pairs = {}, {}, []
    for dataset_dir in args.dataset_dirs:
        scene_tracklets = {}
        for camera_dir in sorted(dataset_dir.iterdir()):
            camera_tracklets, camera_gt_ids = extract_tracklets(camera_dir, yolo, osnet, int(settings["PATIENCE"]), use_gt)
            scene_tracklets |= camera_tracklets
            gt_ids |= camera_gt_ids
        tracklets |= scene_tracklets
        pairs += candidate_pairs(scene_tracklets, int(settings["INDEX_WINDOW"]), int(settings["INDEX_TOP_K"]))

    # Label of each pair: whether its two tracklets have the same gt id
    same = [gt_ids[a] == gt_ids[b] for a, b, _ in pairs]
    log.info("%d candidate pairs, %.1f%% with the same gt id", len(pairs), 100 * np.mean(same))

    # Fit the center calibration on all candidate pairs, saved where the tuple center loads it
    fit([sim for _, _, sim in pairs], same, Path(settings["CENTER_CALIBRATION"]))

    # Fit the matcher calibration on uncertain pairs
    center_calibration = Calibration(settings["CENTER_CALIBRATION"])
    margin = float(settings["REVIEW_MARGIN"])
    reviewed = [i for i, (_, _, sim) in enumerate(pairs) if abs(center_calibration.weight(sim)) <= margin]
    log.info("%d pairs within the review margin %g", len(reviewed), margin)
    if reviewed:
        matcher_sims = matcher_similarities([pairs[i] for i in reviewed], tracklets, camera_dirs, scorer, int(settings["MAX_FRAMES"]))
        fit(matcher_sims, [same[i] for i in reviewed], Path(settings["MATCHER_CALIBRATION"]))
