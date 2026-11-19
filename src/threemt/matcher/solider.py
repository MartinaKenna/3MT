"""SOLIDER ReID model."""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from threemt.matcher.swin import SwinTransformer

# Input size (height, width) used by SOLIDER-REID at test time
INPUT_SIZE = (384, 128)
# Weight human-semantic info (e.g. body structure)
SEMANTIC_WEIGHT = 1.0


class SoliderReID:
    """Embed crops with SOLIDER Swin-Tiny."""

    def __init__(self, weights="models/solider_swin_tiny_msmt17.pth"):
        self.model = SwinTransformer(semantic_weight=SEMANTIC_WEIGHT)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict({k.removeprefix("base."): v for k, v in state.items() if k.startswith("base.")})
        self.model.cuda().eval()

    @torch.inference_mode()
    def embed(self, crops):
        """Return normalized embeddings."""
        # Resize, BGR to RGB, scale to [-1, 1], channels first
        batch = np.stack([cv2.resize(c, INPUT_SIZE[::-1], interpolation=cv2.INTER_CUBIC)[:, :, ::-1] for c in crops])
        batch = torch.from_numpy(batch.copy()).cuda().permute(0, 3, 1, 2).float().div(255).sub(0.5).div(0.5)

        with torch.autocast("cuda", dtype=torch.float16):
            feats = self.model(batch)
        return F.normalize(feats.float(), dim=1).cpu().numpy()
