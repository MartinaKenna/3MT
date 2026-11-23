#!/usr/bin/env bash
# Run the stack, and stop it when the cameras and the matcher have reported that they are done
# One camera container is created for every camera dir in the dataset dir

# Usage: run_all.sh [--dataset-dir DIR] [--timeout SECONDS] [--gt] [--one-fps]
DATASET_DIR=data/wildtrack_common
TIMEOUT=3600
export USE_GT=0
EVAL_ARGS=

while [ $# -gt 0 ]; do
    case "$1" in
        --dataset-dir) DATASET_DIR=$2; shift 2 ;;
        --timeout) TIMEOUT=$2; shift 2 ;;
        --gt) USE_GT=1; shift ;;
        --one-fps) EVAL_ARGS=--one-fps; shift ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# Create the camera services
python3 scripts/gen_cameras_compose.py "$DATASET_DIR" || exit 1
export COMPOSE_FILE=compose.yaml:compose.cameras.yaml

docker compose up --build --force-recreate -d
# Show and save the logs
docker compose --ansi always logs -f 2>&1 | tee output/run.log &

# Wait until the tuple center says that camera and matchers are done
# Give up if a container exits or the timeout passes
EXIT_CODE=0
START=$SECONDS
# Check for completion signal
until curl -sf http://127.0.0.1:8000/status | grep -q '"complete":true'; do
    # Check for crashes
    if [ -n "$(docker compose ps --status exited -q)" ]; then
        echo "A container exited before the run was complete"
        EXIT_CODE=1
        break
    fi
    # Check for timeout
    if [ $((SECONDS - START)) -gt "$TIMEOUT" ]; then
        echo "Timed out after $TIMEOUT s"
        EXIT_CODE=1
        break
    fi
    sleep 5
done

# Shut down containers (this also ends the log stream)
docker compose down

# Evaluate the run if it completed
if [ $EXIT_CODE -eq 0 ]; then
    python3 scripts/evaluate.py "$DATASET_DIR" output $EVAL_ARGS || EXIT_CODE=1
fi
exit $EXIT_CODE
