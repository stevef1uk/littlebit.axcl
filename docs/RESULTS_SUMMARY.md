# Results summary — 1 December 2026

| Experiment | Result | Scope |
|---|---|---|
| Conventional Pi hybrid | 0.915 tok/s | 42 NPU layers, six CPU layers |
| Persistent device KV | 1.772–1.774 tok/s | Initial addition validation; 12 matched logit comparisons exactly equal |
| Physical layer-zero MLP | 68.860 ms; 12.872% teacher-relative error | 4096 validation rows |
| Layer-one compressed MLP | 54.936 MiB calculated payload; 15.878% test error | Software simulation, not physical deployment |
| Two-layer cumulative block | 8.633% relative error | Development test split |
| Progressive compensation | 0.100% relative improvement | Not adopted by default |
| Two-layer full-model coding | 4/5; 377 tokens; 816.019 s | OMEN, manual smoke-test assessment |

The historical BF16 score is 4/5, but its JSON is incomplete. Recover the surviving log before claiming exact response equivalence. The five prompts and repeatedly examined development corpus do not establish general coding quality. Extended Pi validation remains outstanding. The 48-layer payload extrapolation is not a measured full-model footprint.

See [DESIGN](DESIGN.md) for methods, evidence paths and historical results, and [OVERVIEW](OVERVIEW.md) for architecture.
