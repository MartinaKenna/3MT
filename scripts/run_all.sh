#!/usr/bin/env bash
# Run the stack, stop it a fixed time after the cameras finish

DELAY=${1:-30}

docker compose up --build --force-recreate -d
# Show and save the logs
docker compose --ansi always logs -f 2>&1 | tee output/run.log &
# Block until both cameras exit
docker compose wait camera1 camera3
# Wait delay
sleep "$DELAY"
# Shut down containers (this also ends the log stream)
docker compose down
