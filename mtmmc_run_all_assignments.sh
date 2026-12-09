#!/bin/bash
# Run the MTMMC GT-oracle evaluation under all three Matcher assignment modes
# sequentially, reusing the extracted-image cache across runs (only the first run
# pays the tar-extraction cost). Meant to run ON moro43 via srun.
set -e
cd ~/mtmmc-project
for mode in independent hungarian clustering; do
  out="results/mtmmc_eval_${mode}"
  # Check for run.json specifically, not just a non-empty directory -- an interrupted
  # earlier attempt can leave a partial directory (e.g. just an observer/ folder) that a
  # bare non-empty check would wrongly treat as a completed run.
  if [ -f "$out/run.json" ]; then
    echo "SKIP $mode: $out/run.json already exists"
    continue
  fi
  rm -rf "$out"
  echo "=== Running $mode ==="
  .venv/bin/python mtmmc_gt_appearance_matching_eval.py \
    --tar data/train/s01.tar \
    --frame-start 1000 --frame-end 1500 \
    --checkpoint weights/osnet-wildtrack-finetuned-v2.pt \
    --device cpu \
    --assignment "$mode" \
    --work-dir data/mtmmc_work \
    --output "$out"
  echo "=== $mode done ==="
done
echo "ALL_ASSIGNMENTS_COMPLETE"
