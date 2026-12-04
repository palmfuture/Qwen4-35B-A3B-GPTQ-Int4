#!/usr/bin/env bash
# stop.sh: stop and remove the server container started by start.sh (NAME, default qwen4). The checkpoint, the
# compile caches in ~/.cache/qwen4-vllm and patches/build/ stay.
NAME="${NAME:-qwen4}"
if docker ps -a -q -f "name=^${NAME}$" | grep -q .; then
  docker rm -f "$NAME" >/dev/null && echo "stopped and removed $NAME"
else
  echo "no container named $NAME"
fi
