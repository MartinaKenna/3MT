#!/usr/bin/env bash
# Run the stack, stop it a fixed time after the cameras finish
# One camera container is created for every camera dir in the dataset dir

# Usage: run_all.sh [--dataset-dir DIR] [--delay SECONDS] [--gt]
DATASET_DIR=data/wildtrack_common
DELAY=30
export USE_GT=0

while [ $# -gt 0 ]; do
    case "$1" in
        --dataset-dir) DATASET_DIR=$2; shift 2 ;;
        --delay) DELAY=$2; shift 2 ;;
        --gt) USE_GT=1; shift ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# Create the camera services
python3 scripts/gen_cameras_compose.py "$DATASET_DIR" || exit 1
export COMPOSE_FILE=compose.yaml:compose.cameras.yaml
CAMERAS=$(docker compose config --services | grep '^camera-')

docker compose up --build --force-recreate -d
# Show and save the logs
docker compose --ansi always logs -f 2>&1 | tee output/run.log &
# Block until all cameras exit
docker compose wait $CAMERAS
# Wait delay
sleep "$DELAY"
# Shut down containers (this also ends the log stream)
docker compose down
