# M34B Device-Cache Verification

M34B passed the layer-0 gate and then passed all 28 target layers using the
39-token `add_numbers` coding prompt and candidate IDs
`[73594, 12669, 198, 750]`.

- Hidden states: exact for all 28 layers and 4 positions.
- K/V entries: exact for all 28 layers and 4 positions, read from device
  cache buffers.
- Vocabulary logits: exact for all 4 positions.
- Committed device cache: unchanged after verification.
- Outputs: finite at every checked layer.
- CMM: 4511 MiB resident with dedicated group-4 IO; 18 MiB after cleanup.
- Sequential decode: approximately 232.7 ms per candidate.
- Vocabulary head: approximately 27.9 ms per call.
- Early-rejection accounting: first rejection at candidate index 0, therefore
  1 head call versus 4 conservative calls.

No M33 projection fields were updated. M34 and both existing runtimes were
preserved. Full results are in `m34b_full_results.json`; cleanup is recorded
in `m34b_full_cleanup.json`.
