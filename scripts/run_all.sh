#!/usr/bin/env bash
# Run the stack, stop it a fixed time after the cameras finish
# One camera container is created for every camera dir in the dataset dir

DATASET_DIR=${1:-data/wildtrack_common}
DELAY=${2:-30}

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
