"""SOLIDER (Swin-Tiny, MSMT17-pretrained) as an optional, zero-shot appearance encoder --
never fine-tuned on MTMMC, so it carries none of the identity-leakage risk D92 flagged for the
MTMMC-finetuned OSNet encoder (reid/appearance.py). The checkpoint is not auto-downloaded (no
pinned hash exists for the official Google Drive release): place it at the path given to
`SoliderReID` yourself.

Adapted from this project's own `francesco-integration/src/threemt/matcher/solider.py`
worktree, which itself adapts SOLIDER-REID (https://github.com/tinyvision/SOLIDER-REID),
MIT License, Copyright (c) 2021 heshuting555. Interface matches `reid.appearance.PersonAppearance`
(`.encode(image, detections) -> np.ndarray`), so it is a drop-in for `AppearanceSubsequenceScorer`.
"""

from pathlib import Path

import numpy as np

from reid.solider_swin import SwinTransformer

# Input size (height, width) used by SOLIDER-REID at test time.
INPUT_SIZE = (384, 128)
# Weight human-semantic info (e.g. body structure) vs. appearance; 1.0 is SOLIDER-REID's own default.
SEMANTIC_WEIGHT = 1.0


class SoliderReID:
    """Embed person crops with SOLIDER Swin-Tiny. Zero-shot: never trained on MTMMC."""

    def __init__(self, path: Path, device: str = '0'):
        import torch
        self.torch = torch
        self.device = torch.device('cpu' if device == 'cpu' else f'cuda:{device}')
        self.model = SwinTransformer(semantic_weight=SEMANTIC_WEIGHT)
        state = torch.load(Path(path), map_location='cpu', weights_only=True)
        self.model.load_state_dict({k.removeprefix('base.'): v for k, v in state.items() if k.startswith('base.')},
                                   strict=True)
        self.model.to(self.device).eval()
        self.calls = 0

    def encode(self, image: Path, detections) -> np.ndarray:
        from PIL import Image
        if not detections:
            return np.zeros((0, 768), np.float32)
        with Image.open(image) as source:
            source = source.convert('RGB')
            crops = []
            for detection in detections:
                x1, y1, x2, y2 = detection.bbox
                box = (max(0, int(x1)), max(0, int(y1)), min(source.width, int(np.ceil(x2))), min(source.height, int(np.ceil(y2))))
                if box[2] <= box[0] or box[3] <= box[1]:
                    raise ValueError('Person crop has no visible area')
                # INPUT_SIZE is (height, width); PIL's resize takes (width, height).
                crop = source.crop(box).resize((INPUT_SIZE[1], INPUT_SIZE[0]), Image.Resampling.BICUBIC)
                crops.append(np.asarray(crop, dtype=np.float32).transpose(2, 0, 1))
        outputs = []
        with self.torch.inference_mode():
            for start in range(0, len(crops), 32):
                batch = self.torch.from_numpy(np.stack(crops[start:start + 32])).to(self.device)
                # [0, 255] -> [-1, 1], SOLIDER-REID's own normalization.
                batch = batch.div(255).sub(0.5).div(0.5)
                features = self.model(batch)
                outputs.append(self.torch.nn.functional.normalize(features, dim=1).float().cpu().numpy())
        self.calls += 1
        return np.concatenate(outputs)
