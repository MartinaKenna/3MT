#!/usr/bin/env bash
# docker-less run_all.sh

# Usage: run_native.sh [--timeout SECONDS] [--train] [--calibrate]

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

# One camera per camera dir of the dataset, each on its own port
CAMERA_IDS=$(for f in "$TEST_DIR"/*/camera.json; do basename "$(dirname "$f")"; done)
CAMERAS=""
i=0
for c in $CAMERA_IDS; do
    CAMERAS="$CAMERAS${CAMERAS:+,}$c=http://127.0.0.1:$((18001 + i))"
    i=$((i + 1))
done

# Run a service in the background, its log lines prefixed with its name as in docker compose logs
service() {
    local name=$1; shift
    (exec env LOG_LEVEL=INFO "$@") 2>&1 | sed -u "s/^/$name | /" >> output/run.log &
}

mkdir -p output
: > output/run.log

service tuple-center CALIBRATION="$CENTER_CALIBRATION" INDEX_WINDOW="$INDEX_WINDOW" INDEX_TOP_K="$INDEX_TOP_K" \
    REVIEW_MARGIN="$REVIEW_MARGIN" REFINE_INTERVAL="$REFINE_INTERVAL" \
    CAMERAS="$CAMERAS" uvicorn threemt.tuple_center.server:app --host 127.0.0.1 --port 8000
until curl -sf http://127.0.0.1:8000/health > /dev/null; do sleep 1; done

service matcher TUPLE_CENTER_URL=http://127.0.0.1:8000 REID_WEIGHTS="$SOLIDER_WEIGHTS" CALIBRATION="$MATCHER_CALIBRATION" \
    BATCH_SIZE="$MATCHER_BATCH_SIZE" POLL_INTERVAL="$MATCHER_POLL_INTERVAL" python3 -m threemt.matcher.matcher

i=0
for c in $CAMERA_IDS; do
    service camera-$c CAMERA_ID=$c SRC_PATH="$TEST_DIR/$c" CAMERA_PORT=$((18001 + i)) USE_GT="$USE_GT" \
        SYNC_CAMERAS="$SYNC_CAMERAS" MODEL_PATH="$YOLO_WEIGHTS" DETECTOR_IMGSZ="$DETECTOR_IMGSZ" DETECTOR_CONF="${DETECTOR_CONF:-0.25}" DETECTOR_LATENCY=0.012 \
        REID_WEIGHTS="$OSNET_WEIGHTS" REID_LATENCY=0.002 PATIENCE="$PATIENCE" MAX_FRAMES="$MAX_FRAMES" \
        TUPLE_CENTER_URL=http://127.0.0.1:8000 python3 -m threemt.camera.camera
    i=$((i + 1))
done

# Show the logs
tail -f output/run.log &

# Wait until the tuple center says that camera and matchers are done
# Give up if a service exits or the timeout passes
SERVICES=$(($(echo $CAMERA_IDS | wc -w) + 2))
EXIT_CODE=0
START=$SECONDS
until curl -sf http://127.0.0.1:8000/status | grep -q '"complete":true'; do
    # Check for crashes: the services and the log tail run as background jobs
    if [ "$(jobs -pr | wc -l)" -lt $((SERVICES + 1)) ]; then
        echo "A service exited before the run was complete"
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

# Stop the services and the log tail
kill $(jobs -p)
wait

# Evaluate the run if it completed
if [ $EXIT_CODE -eq 0 ]; then
    python3 scripts/evaluate.py "$TEST_DIR" output --eval-fps "$EVAL_FPS" || EXIT_CODE=1
fi

# Delete the saved frames
rm -rf output/*/frames
exit $EXIT_CODE
