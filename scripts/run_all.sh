#!/usr/bin/env bash
# Run the stack, and stop it when the cameras and the matcher have reported that they are done
# One camera container is created for every camera dir in the dataset dir
# Optionally train detector and reid model, and fit calibration models

# Usage: run_all.sh [--timeout SECONDS] [--train] [--calibrate]

TIMEOUT=3600
TRAIN=0
CALIBRATE=0

while [ $# -gt 0 ]; do
    case "$1" in
        --timeout) TIMEOUT=$2; shift 2 ;;
        --train) TRAIN=1; shift ;;
        --calibrate) CALIBRATE=1; shift ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# Load the shared settings
source .env

# Fine-tune YOLO and OSNet with QAT. Each exports models/<model name>_qat.engine,
# so the model names come from the engines the cameras use
if [ $TRAIN -eq 1 ]; then
    export CC=gcc-14 CXX=g++-14
    python3 scripts/finetune_yolo.py \
        --dataset "$YOLO_DATASET" \
        --yolo-model "$YOLO_BASE_WEIGHTS" \
        --model-name "$(basename "$YOLO_WEIGHTS" _qat.engine)" \
        --imgsz "$DETECTOR_IMGSZ" \
        --qat || exit 1
    python3 scripts/finetune_osnet.py $TRAIN_DIR \
        --weights "$OSNET_BASE_WEIGHTS" \
        --model-name "$(basename "$OSNET_WEIGHTS" _qat.engine)" \
        --qat || exit 1
fi

# Fit the calibrations after training, as they depend on the detector and OSNet
if [ $CALIBRATE -eq 1 ]; then
    python3 scripts/fit_calibration.py $TRAIN_DIR || exit 1
fi

# If the matcher is off, do not review edges
[ "$MATCHER" = 1 ] || export REVIEW_MARGIN=0

# Create the camera services
python3 scripts/gen_cameras_compose.py "$TEST_DIR" || exit 1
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
    python3 scripts/evaluate.py "$TEST_DIR" output --eval-fps "$EVAL_FPS" || EXIT_CODE=1
fi

# Delete the saved frames
rm -rf output/*/frames
exit $EXIT_CODE
