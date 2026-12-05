#!/bin/bash
# Serve Qwen4-35B-A3B with the DFlash2 drafter (or MTP, or no speculation) in the
# vllm/vllm-openai:qwen4 image, after applying the patches from this folder.
#
# Usage: ./run.sh [dflash|mtp|none]
#
# Environment (defaults in brackets):
#   MODELS     host folder that holds TARGET and DRAFTER            (required)
#   TARGET     target checkpoint folder name   [Qwen4-35B-A3B-int4-AutoRound]
#   DRAFTER    drafter checkpoint folder name  [Qwen4-35B-A3B-Dflash2]
#   GPUS       docker --gpus device list       [0,1]
#   TP         tensor parallel size            [2]
#   MAXLEN     --max-model-len                 [262144]
#   SEQS       --max-num-seqs                  [16]
#   GMU        --gpu-memory-utilization        [0.92]
#   PORT       host port                       [8000]
#   NAME       container name                  [dflash2-qwen4]
#   TAP        DFLASH_TAP for patch_dflash2.py [blockin]
#   K          draft tokens for dflash         [7]
#   IMAGE      vLLM image                      [vllm/vllm-openai:qwen4]
#   EXTRA      extra vLLM arguments            []
#
# One RTX 3090 (24 GB): GPUS=0 TP=1 MAXLEN=12288 SEQS=4 EXTRA='--language-model-only
#   --compilation-config {"max_cudagraph_capture_size":32}' GMU=0.97
set -eu
MODE=${1:-dflash}
: "${MODELS:?set MODELS to the folder that holds the checkpoints}"
TARGET=${TARGET:-Qwen4-35B-A3B-int4-AutoRound}
DRAFTER=${DRAFTER:-Qwen4-35B-A3B-Dflash2}
HERE=$(cd "$(dirname "$0")" && pwd)

case $MODE in
  dflash) SPEC="{\"method\":\"dflash\",\"model\":\"/models/$DRAFTER\",\"num_speculative_tokens\":${K:-7}}" ;;
  mtp)    SPEC='{"method":"mtp","num_speculative_tokens":3}' ;;
  none)   SPEC=none ;;
  *) echo "usage: $0 [dflash|mtp|none]" >&2; exit 2 ;;
esac

docker rm -f "${NAME:-dflash2-qwen4}" >/dev/null 2>&1 || true
docker run -d --name "${NAME:-dflash2-qwen4}" --gpus "\"device=${GPUS:-0,1}\"" --ipc=host --shm-size 16g \
  -p "${PORT:-8000}:8000" \
  -e SPEC="$SPEC" -e DFLASH_TAP="${TAP:-blockin}" -e TARGET="$TARGET" -e TP="${TP:-2}" \
  -e MAXLEN="${MAXLEN:-262144}" -e SEQS="${SEQS:-16}" -e GMU="${GMU:-0.92}" -e EXTRA="${EXTRA:-}" \
  -v "$MODELS":/models:ro -v "$HERE":/recipe:ro \
  --entrypoint bash "${IMAGE:-vllm/vllm-openai:qwen4}" -c '
python3 /recipe/patch_lmhead.py || exit 1
python3 /recipe/patch_dflash2.py || exit 1
set --
[ "$SPEC" != none ] && set -- --speculative-config "$SPEC"
exec python3 -m vllm.entrypoints.openai.api_server --model "/models/$TARGET" --served-model-name q4 --port 8000 \
  --trust-remote-code --tensor-parallel-size "$TP" --max-model-len "$MAXLEN" \
  --gpu-memory-utilization "$GMU" --max-num-seqs "$SEQS" --kv-cache-dtype auto "$@" $EXTRA \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 \
  --engram-config "{\"disk_offload\": true}"'

echo "started ${NAME:-dflash2-qwen4} ($MODE); waiting for http://localhost:${PORT:-8000}/v1/models"
for _ in $(seq 1 90); do
  if curl -sf "localhost:${PORT:-8000}/v1/models" >/dev/null; then
    docker logs "${NAME:-dflash2-qwen4}" 2>&1 | grep -E "patch_|KV cache size|Maximum concurrency" | tail -6
    echo ready
    exit 0
  fi
  [ "$(docker inspect -f '{{.State.Running}}' "${NAME:-dflash2-qwen4}" 2>/dev/null)" = true ] || break
  sleep 10
done
docker logs "${NAME:-dflash2-qwen4}" 2>&1 | tail -40
echo "server did not come up" >&2
exit 1
