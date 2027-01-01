# Adaptive speculative depth

The TP4 prefix-cache daemon accepts `--draft-k adaptive` (or
`LITTLEBIT_DRAFT_K=adaptive`) as an opt-in alternative to fixed depths and
the existing model-specific `auto` setting. The default remains `0`.
It still requires a draft model and operates only for a single active
request in decode, using the existing target verification and KV handling.

Each request starts at depth 2, bounded to 1 through 4. Two fully accepted
full-length rounds raise the depth by one; a rejection reduces it, bounded
by the number accepted plus one. Truncated rounds and rounds ending with
an EOS proposal do not update the policy. State belongs to the request and
is discarded when it ends. Concurrency transitions continue to use the
existing non-speculative batching path.

This is an experimental heuristic, not a measured speedup. Local synthetic
policy tests do not establish end-to-end output parity or performance.
Before deployment, run exact-token and KV rollback tests against the
existing fixed-depth and non-speculative paths, then obtain approval for
representative four-Pi measurements.
