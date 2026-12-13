# Experimental distributed 7B API

This adapter provides `/health`, `/v1/models` and
`/v1/chat/completions` using the existing CPU HTTP handler. It connects the
experimental native 0.5B NPU draft to the 7B target split over two CPU Pis.
The prototype also loads its CPU draft for its startup parity check and matched
comparison machinery. It is not the M63 7B-on-NPU server.

The current coordinator and model paths are specific to the tested deployment.
It requires the existing 7B CPU shards and batch-prototype workers on rpi5d
and rpi58, the native NPU draft binary and model on rpi8c, and the matching
tokenizer. Model files, vendor SDK components and binaries are not included
in this repository. The native draft source is
[`npu05b_native_worker_20261211.cpp`](../results/npu05b_native_worker_20261211.cpp);
building it requires a separately approved compiler job and the vendor SDK.

## Starting the tested deployment

Use three terminals. Do not start these commands if the ports or NPU are already
in use; check device, thermal, power and memory health first.

On rpi58:

```sh
OMP_NUM_THREADS=4 /home/pi/dev/littlebit.axcl/cpu7b-batch-proto-src-20261211-1507/build/littlebit-worker \
  --model-dir /home/pi/dev/littlebit.axcl/cpu7b-stage1-20261211-1441 \
  --model-config qwen2_5_coder_7b --layers 14:28 --head \
  --listen 192.168.1.74:17971 --data-listen 192.168.10.3:17972 \
  --threads 4 --max-pos 512 --name rpi58
```

On rpi5d:

```sh
OMP_NUM_THREADS=4 /home/stevef/dev/littlebit.axcl-7b-batch-proto-bin-20261211-1507/littlebit-worker \
  --model-dir /home/stevef/dev/littlebit.axcl/models/cpu_qwen7b_full_cpu_20261211_1422 \
  --model-config qwen2_5_coder_7b --layers 0:14 --embed \
  --listen 192.168.1.70:17970 --next 192.168.10.3:17972 \
  --threads 4 --max-pos 512 --name rpi5d
```

On rpi8c, after both target workers are listening:

```sh
cd ~/dev/littlebit.axcl
/usr/bin/python3 -u ~/dev/littlebit.axcl-distributed-api-20261211-1642/server/distributed_server.py
```

The server defaults to `127.0.0.1:8081` and model
`qwen2.5-coder-7b-distributed`. The command uses the isolated deployment tested
on rpi8c; its coordinator and model dependencies remain in
`~/dev/littlebit.axcl`.
Set `LITTLEBIT_API_KEY` before starting the server for bearer authentication.
The API and worker links use unencrypted network connections; use them only on
a trusted private network, or use SSH forwarding. Do not expose them publicly.

For example, forward the API to OMEN in a separate terminal:

```sh
ssh -N -L 8081:127.0.0.1:8081 stevef@192.168.1.60
```

Then on OMEN:

```sh
curl -sS http://127.0.0.1:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen2.5-coder-7b-distributed","messages":[{"role":"user","content":"Say hello."}],"max_tokens":32}'
```

If `LITTLEBIT_API_KEY` was set, also provide `Authorization: Bearer <key>`.
Requests are serialized; context is limited to 512 tokens. SSE responses are
compatible with `stream: true`, but the experimental coordinator currently
buffers generated text until completion rather than delivering tokens
incrementally. `/health` confirms that the coordinator process is alive; it is
not a continuous worker, power or thermal check. Monitor device health during
use and stop on power, thermal, memory or I/O errors.

To shut down gracefully, send `POST /shutdown` to the loopback API (with the
bearer header if configured), or interrupt the server. It shuts down both
target workers and the draft. Check `/usr/bin/axcl/axcl-smi` on rpi8c and
confirm CMM is back to its idle value and the AXCL process table is empty.
The workers must be started again for the next server session.

The HTTP endpoints, a non-streaming response, an SSE response and cleanup
were tested on the physical cluster on 2026-12-11. Broader reliability and
coding quality are not established.

## Opt-in parallel prefill

An experimental coordinator pipelines 32-token target chunks and overlaps
target and NPU draft prefill. The default server remains unchanged. To test
the isolated build on the current deployment, use the same rpi58/rpi5d
commands above but substitute these worker paths:

- rpi58: `/home/pi/dev/littlebit.axcl-parallel-src-20261211-1702/build/littlebit-worker`
- rpi5d: `/home/stevef/dev/littlebit.axcl-parallel-bin-20261211-1702/littlebit-worker`

On rpi8c, start the isolated API with:

```sh
/usr/bin/python3 -u ~/dev/littlebit.axcl-distributed-api-20261211-1642/server/distributed_server.py \
  --coordinator-script ~/dev/littlebit.axcl-parallel-src-20261211-1702/results/cpu7b_parallel_prefill_20261211.py
```

The normal shutdown and health precautions apply. This path passed two
bounded coding-prompt token-parity comparisons and one live HTTP completion;
it has not passed broad context, disconnect or failure testing.

## Experimental two-replica queue

The separate [`distributed_replicas_server.py`](../server/distributed_replicas_server.py)
accepts two independent native CPU coordinator endpoint lists. Both coordinators
and their CPU 0.5B drafts run on the server host; each target replica has its
own workers and KV cache. The bounded queue assigns requests to the least
loaded live replica, counting active and queued requests. `--max-pending`
limits total admitted requests, including active requests; a full queue returns
HTTP 503. Locally, `/health` reports failure if either coordinator process has
exited or a replica has been quarantined after a generation error. Subsequent
requests go only to non-quarantined replicas; requests already queued on a
failed replica fail rather than being silently replayed. A partial streamed
response is not replayed. This change has not been deployed to the isolated
Pi service.

Health does not proactively verify target-worker connections: a lost worker
may still go undetected until a request fails. It is not a continuous
hardware-health check, and workers and replicas do not restart automatically.

The local native coordinator accepts `--prefill-chunk N` to pipeline target
prefill in chunks with at most two requests in flight. The two-replica entry
point defaults to chunk 16 and forwards it to both coordinators. Specify
`--prefill-chunk 0` for unchunked prefill; the native coordinator itself
still defaults to 0. Chunking requires a coordinator built from the updated
source. See the [four-Pi baseline](four-pi-baseline.md) for measurements and
limitations.

The replacement rpi4-4 has the CPU source subset, 7B target and 0.5B draft
under `/home/pi/dev/littlebit.axcl`. Its newly built prefill-capable
coordinator is `bin/littlebit-coordinator-prefill-20261212`; the matching
worker is `bin/littlebit-worker-prefill-20261212`. Run the HTTP adapter with
`.venv-cpu-service-20261212/bin/python`. See the
[deployment record](cpu-only-fork/VALIDATION.md#replacement-node-cpu-deployment)
and [short inference comparison](cpu-only-fork/VALIDATION.md#two-replica-prefill-comparison-on-four-wired-pi-5s).

The isolated experiment used rpi5d/rpi58 for the first 14/14 target split and
rpi8c/rpi5b for the second. Both coordinators and drafts were on rpi8c; the
second target link used Wi-Fi. Each worker used four configured threads and
each draft used two. The rpi5b tail is
`/home/pi/dev/littlebit.axcl/cpu7b-replica-tail-20261211-2335`; layers 14–18
there are links to the previously verified shard. The complete tail checksum
matched rpi58.

The first physical run stopped on an rpi8c undervoltage event. After the owner
changed its power arrangement, a monitored short retest completed concurrency
levels one through four without a reported power error. This does not establish
long-term power stability. A later 15.6-minute bounded run completed longer
requests, but stopping one target worker exposed a health-check failure:
`/health` still returned OK after an affected request failed. There was no
automatic recovery; restarting the temporary processes restored both replicas.
See the [validation record](cpu-only-fork/VALIDATION.md#sustained-two-replica-workload-and-worker-failure).
This prototype is not a production-ready inference service.
