"""DIoU-NMS: the one suppression method this project validated as a real, reproducible
improvement for CrowdHuman-style crowded pedestrian detection (see docs/research_log.md,
entries E14 through E48). It is NOT a general improvement -- it was tested and found to HURT
recall on WILDTRACK (E23), so it must only be used on CrowdHuman-trained checkpoints via the
crowd pilot tools (benchmark_nms.py, evaluate_crowd_pilot.py), never in detector.py or any
WILDTRACK-facing code.

Other NMS variants explored during research (soft-NMS, adaptive-NMS, DIoU-cluster-NMS) did not
outperform this one and were moved to research/crowd_detection/nms_sweep_variants.py.
"""
from types import SimpleNamespace

import numpy as np
import torch
from pathlib import Path
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT

ROOT = Path(__file__).resolve().parent.parent


def load_model(checkpoint):
    model = YOLO(str(ROOT / 'weights/yolo26n.pt')).model.cuda().float()
    model.model[-1].end2end = False
    model.args = SimpleNamespace(**DEFAULT_CFG_DICT)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location='cuda', weights_only=False)
        model.load_state_dict(state['state_dict'])
    model.eval()
    return model


def box_iou_np(a, b):
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    inter = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])).prod(-1)
    area_a = np.maximum(0, a[:, 2:] - a[:, :2]).prod(-1)
    area_b = np.maximum(0, b[:, 2:] - b[:, :2]).prod(-1)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def diou_nms(boxes, scores, iou_thres, beta=0.6, max_det=300):
    """Suppress by IoU - beta*(center_distance/diag)^2 instead of plain IoU, so two boxes with
    high IoU but far-apart centers (plausible distinct side-by-side people) survive more often
    than two boxes with high IoU AND near-identical centers (plausible duplicate detections).
    beta is a local linear weight, not the generalized-DIoU exponent; beta=1 is ordinary DIoU.
    """
    order = np.argsort(-scores)
    boxes, scores = boxes[order], scores[order]
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    center_dist2 = (cx[:, None] - cx[None, :]) ** 2 + (cy[:, None] - cy[None, :]) ** 2
    x1 = np.minimum(boxes[:, 0][:, None], boxes[:, 0][None, :])
    y1 = np.minimum(boxes[:, 1][:, None], boxes[:, 1][None, :])
    x2 = np.maximum(boxes[:, 2][:, None], boxes[:, 2][None, :])
    y2 = np.maximum(boxes[:, 3][:, None], boxes[:, 3][None, :])
    diag2 = np.maximum((x2 - x1) ** 2 + (y2 - y1) ** 2, 1e-9)
    diou = box_iou_np(boxes, boxes) - beta * (center_dist2 / diag2)
    suppressed = np.zeros(len(boxes), dtype=bool)
    keep = []
    for i in range(len(boxes)):
        if suppressed[i]:
            continue
        keep.append(i)
        if len(keep) >= max_det:
            break
        suppressed |= diou[i] > iou_thres
        suppressed[i] = False
    return boxes[keep], scores[keep]
