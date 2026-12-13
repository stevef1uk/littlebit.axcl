# Usage & OpenAI-Compatible API

## Starting the 14B TP-4 HTTP Server

Launch from OMEN (or a coordinator node with passwordless SSH to the four Pis):

```bash
python3 -u server/tp14b_http_server_20261213.py \
  --tokenizer models/qwen2.5-coder-14b-instruct-bf16-20261213/tokenizer.json \
  --model-config qwen2_5_coder_14b \
  --model-id qwen2.5-coder-14b-int4-tp4 \
  --host 127.0.0.1 --port 18891 \
  --base-port 19860 --max-pos 512 --max-slots 4 \
  --prefill-chunk 16 --max-batch-tokens 16 --max-queue 4 --threads 4 \
  --rank-spec "0,stevef@192.168.10.6,192.168.10.6,/home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon,/home/stevef/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r0_20261213" \
  --rank-spec "1,pi@192.168.10.3,192.168.10.3,/home/pi/dev/littlebit.axcl/multiseq-build-20261213/tp-daemon,/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r1_20261213" \
  --rank-spec "2,pi@192.168.10.4,192.168.10.4,/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon,/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r2_20261213" \
  --rank-spec "3,pi@192.168.10.2,192.168.10.2,/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon,/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r3_20261213"
```

## Endpoints

- `GET /health` — cluster readiness, active/queued slots, aggregate throughput, mean/p95 TTFT, and error/cancel counts.
- `GET /v1/models` — active model ID.
- `POST /v1/chat/completions` — OpenAI chat completions (`stream: true|false`, `max_tokens`).
- `POST /v1/completions` — raw prompt completions (`stream: true|false`, `max_tokens`).
- `POST /v1/requests/<request_id>/cancel` — cancel an in-flight prefill or decode request and immediately release its KV slot.

## Streaming Examples

### Live terminal streaming script
```bash
python3 scripts/stream_14b_demo.py "Write a Python function to merge overlapping intervals."
```

### `curl` with JSON file
```bash
curl -N http://127.0.0.1:18891/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d @scripts/story.json
```

## 7B Pipeline HTTP Server (High-Concurrency 7B Alternative)

The independent 2-replica depth-2 pipeline service for `Qwen2.5-Coder-7B-Instruct` lives in [server/multiseq_http_server_20261213.py](../server/multiseq_http_server_20261213.py) (validated by [results/cpu7b_http_multiseq_acceptance_20261213.py](../results/cpu7b_http_multiseq_acceptance_20261213.py)).
