"""Bootstrap Rank-1/MRR over crop-sampling draws for a fine-tuned appearance checkpoint,
same convention D37 used for weights/osnet-wildtrack-finetuned-v2.pt (results/
bootstrap_v2_crop_sampling.json): track_embedding pools up to 8 random crops per track, so a
single evaluation run is noisy at this sample size (81 test identities); re-seeding Python's
global `random` module 8 times and reporting mean +/- std is the honest way to report a number
this sensitive to which crops happened to get drawn.

Generalized to take --checkpoint and --seed (the identity-split seed, not a bootstrap draw
seed) so the same protocol can be applied to any fine-tuned checkpoint and its own held-out
split -- used here for weights/osnet-wildtrack-finetuned-v2-seed1.pt (D44/D46's second
identity-split robustness check), whose test identities differ from seed=0's.

Development-set diagnostic. No claim of validated cross-camera identity recognition.
"""

import argparse
import json
from pathlib import Path
import random

import numpy as np

from finetune_appearance_wildtrack import ROOT, collect_crops, rank1_mrr, split_identities
from reid.appearance import PersonAppearance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/wildtrack_full_c1c2')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--split-seed', type=int, default=0,
                        help='Identity-split seed used when this checkpoint was fine-tuned '
                             '(train/test identities are disjoint by this seed).')
    parser.add_argument('--min-per-camera', type=int, default=3)
    parser.add_argument('--train-fraction', type=float, default=.7)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    cameras = (1, 2)
    by_person = collect_crops(args.data, cameras)
    _, test_ids = split_identities(by_person, cameras, args.min_per_camera, args.train_fraction, args.split_seed)
    print(f'{len(test_ids)} held-out test identities (split seed={args.split_seed})', flush=True)

    encoder = PersonAppearance(args.checkpoint, args.device, verify=False)
    model, device, mean, std = encoder.model, encoder.device, encoder.mean, encoder.std
    model.eval()

    rank1_draws, mrr_draws = [], []
    for draw in range(args.draws):
        random.seed(draw)
        result = rank1_mrr(model, test_ids, by_person, args.data, cameras, mean, std, device)
        rank1_draws.append(result['rank1'])
        mrr_draws.append(result['mrr'])
        print(f'draw {draw}: rank1={result["rank1"]:.4f} mrr={result["mrr"]:.4f}', flush=True)

    report = dict(
        schema_version=1, note=__doc__.strip(), checkpoint=str(args.checkpoint),
        split_seed=args.split_seed, test_identities=len(test_ids), draws=args.draws,
        rank1_per_seed=rank1_draws, mrr_per_seed=mrr_draws,
        mean_rank1=float(np.mean(rank1_draws)), std_rank1=float(np.std(rank1_draws)),
        mean_mrr=float(np.mean(mrr_draws)), std_mrr=float(np.std(mrr_draws)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if 'per_seed' not in k}, indent=2), flush=True)


if __name__ == '__main__':
    main()
