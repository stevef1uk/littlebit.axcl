# M49 evaluation review candidate v0.1

Review tasks.py and evaluate.py before collecting responses. No model adapter is included yet. Twelve equally weighted tasks: nine Python functions and three exact-answer reasoning tasks. This is a small smoke benchmark, likely to have ceiling effects; not HumanEval or a comprehensive ranking. Cases are finite and do not prove general correctness. Raw code or a single fenced Python block is accepted; other prose is not stripped. Reasoning answers require the requested exact format. No timing score.

## Safety
Generated code is untrusted. Do not execute it on the host or in the GPU container with the repository mounted. The worker limits CPU, address space and file size but is not a security sandbox. Use a disposable restricted container, no network, no secrets, no GPU, no writable host mounts. Example using the existing local image (no pull): from the extracted m49 directory on OMEN:

```sh
docker run --rm --pull=never --network none --read-only --cap-drop ALL --security-opt no-new-privileges --pids-limit 32 --memory 1g --cpus 1 --user 65534:65534 -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/review:ro" -w /review --entrypoint python3 pulsar2:4.2 evaluate.py --self-test
```

This Docker invocation has not been tested here. If it fails, do not relax isolation automatically. The local self-test was run on trusted reference code only. Candidate code could manipulate its own scoring process; this is not an adversarial-code-proof evaluator. Review generated answers before execution. For stronger isolation use a disposable VM.

## Interface
`python3 evaluate.py --prompts` exports task IDs and prompts. Future adapters must see only these prompts, not reference solutions or test cases. Responses JSON is an array of objects with `id`, `answer`, optional `error`; exactly one per task. Keep raw text and generation metadata separately or as extra fields. `--responses responses.json` scores offline in the restricted environment. Infrastructure failures are not model failures; do not compare aggregate scores when any occur. Model adapter, token recording, generation limits and prompt-template validation are pending review. No models have been evaluated by this version.
