# M22 checkpoint cleanup ledger

Date: 2026-12-02

This ledger records the selectively rejected checkpoint weights authorized for
deletion. Reports, JSON metrics, histories, scripts, configurations, seeds,
manifests, corpus files, activation datasets, M22I FP32 references, M22J/M22K
selected results, and deployed V1 assets are retained.

## Retained replacements and dependencies

- **Authoritative M22F historical control:** `results/m22f/projections/A_gate/`,
  `results/m22f/projections/A_up/`, `results/m22f/joint/A/checkpoint/`, and
  `results/m22f/down/A/`. These are the V1/V1 control used for comparison.
- **Selected M22G layer-04 candidate:** all weights in
  `results/m22g/gate_D/`, `results/m22g/joint/D/checkpoint/`, and
  `results/m22g/down/D/`. `results/m22g/joint/D/evaluation/configuration.json`
  records the dependency on `results/m22f/projections/A_up/best_training.pt`.
- **M22H historical difficult-layer controls:** the V1 projection, joint, and
  down artifacts under `results/m22h/` for layers 06 and 42 remain.
- Histories and result metadata remain beside every deleted weight. Deleted
  weights can be regenerated with `m22f_gate_weighted_diagnostics.py`,
  `m22f_down_compensation.py`, `m22g_gate_training.py`,
  `train_swiglu_joint_ab.py`, and `regenerate_layer_activations.py`, subject
  to the corpus and activation provenance recorded in M22H.

## Exact deletion set

Allocated size measured before deletion: **31,671,713,792 bytes
(29.49 GiB)** across 53 files. The following exact files are deleted:

- `results/m22f/projections/B_gate/{best.pt,best_training.pt,final.pt,final_training.pt}`
- `results/m22f/projections/C_up/{best.pt,best_training.pt,final.pt,final_training.pt}`
- `results/m22f/projections/D_gate/{best.pt,best_training.pt,final.pt,final_training.pt}`
- `results/m22f/projections/D_up/{best.pt,best_training.pt,final.pt,final_training.pt}`
- `results/m22f/joint/B/checkpoint/{best.pt,final.pt}`
- `results/m22f/joint/C/checkpoint/{best.pt,final.pt}`
- `results/m22f/joint/D/checkpoint/{best.pt,final.pt}`
- `results/m22f/down/B/{best_fp32.pt,best_int4_g32.pt,final_fp32.pt}`
- `results/m22f/down/C/{best_fp32.pt,best_int4_g32.pt,final_fp32.pt}`
- `results/m22f/down/D/{best_fp32.pt,best_int4_g32.pt,final_fp32.pt}`
- `results/m22g/gate_C/{best.pt,best_training.pt,final.pt}`
- `results/m22g/joint/C/checkpoint/{best.pt,final.pt}`
- `results/m22g/down/C/{best_fp32.pt,best_int4_g32.pt,final_fp32.pt}`
- `results/m22h/projections/layer_6_nonlinear_gate/{best.pt,best_training.pt,final.pt}`
- `results/m22h/projections/layer_42_nonlinear_gate/{best.pt,best_training.pt,final.pt}`
- `results/m22h/joint/layer_6_nonlinear/checkpoint/best.pt`
- `results/m22h/joint/layer_42_nonlinear/checkpoint/best.pt`
- `results/m22h/down/layer_6_nonlinear/{best_fp32.pt,best_int4_g32.pt,final_fp32.pt}`
- `results/m22h/down/layer_42_nonlinear/{best_fp32.pt,best_int4_g32.pt,final_fp32.pt}`

The paths above are relative to `research/m22c_energy_aware/`.

## Pre-deletion SHA-256 manifest

The following hashes were recorded immediately before deletion:

```text
7709276a78125946ab18f0d6a758d841c4e40155a143362f627938ee04f1e8da  results/m22f/down/B/best_fp32.pt
8b2c9d8442c9533c39f05b07dd8b528fa46f36cab4cdbdf1c9438063682804f3  results/m22f/down/B/best_int4_g32.pt
83237e67bede7c10a8749980dd0fb1f21d1ce3830db547efac261b4a77c430ef  results/m22f/down/B/final_fp32.pt
f0f38be170ea4eb045eb330522b9aa527cddec986e4557473b2422492f57ae87  results/m22f/down/C/best_fp32.pt
50adadf48a5436c31d70937fbd09c366c702f97c9676cbbb29e59d076fdef6a3  results/m22f/down/C/best_int4_g32.pt
079fe3759332685cb5d170905725d1abadbbc2ac797d9b15bf3921ad38363634  results/m22f/down/C/final_fp32.pt
b046692147545457ff80fcb2fdc85fdc0da8950a805aff3a003ebcc0746287c5  results/m22f/down/D/best_fp32.pt
3c53433d72773f19dae9c964cfb33f727ed0110e653a5b40d948b92bbb4d54b4  results/m22f/down/D/best_int4_g32.pt
9dda6de0333d2e3becc28297f06a40996fc2621abf9d61cebd00aa072a5c0490  results/m22f/down/D/final_fp32.pt
e2564dea6f3230e602006dfd423d1fb14d8a4ff9c96f8426bc019d6ce720a251  results/m22f/joint/B/checkpoint/best.pt
4aa613fb253ec2061a92aac8e1d7280a8984dca103d0b38f9517d7978c0f3717  results/m22f/joint/B/checkpoint/final.pt
696db2a8dc7d8890b72dea45811f908835d3f847788180cf2e1564ffaefcfa16  results/m22f/joint/C/checkpoint/best.pt
77df98acb5f552ae788f4e34c4c02cd4a5451e52235026ee77dced59f3b1a930  results/m22f/joint/C/checkpoint/final.pt
74f60f025131121de3b03ca927e8d953d879e2bd6b38e79c6182b403fcb6ce86  results/m22f/joint/D/checkpoint/best.pt
87863420669c3af9a2e4392d1e249a68938d016db902fcb81afede4e3d379f45  results/m22f/joint/D/checkpoint/final.pt
da23ff252b5e977d41288001396493f183a513af218f1dfe960cd482cd733bd2  results/m22f/projections/B_gate/best.pt
8e85492ba40102bf00dc7f7cd1f6606e323ff9e844042e0a92ffaa987b119878  results/m22f/projections/B_gate/best_training.pt
3f9e047a4a1d38867dee6013dffc75a15e28bfbdcb781e34105e462337ebd4ba  results/m22f/projections/B_gate/final.pt
0786abd1584c2ceff8ba07739f7efa212c55679ffddd917d41818db691720451  results/m22f/projections/B_gate/final_training.pt
3e68549b188e25eeeb811968e8d081a18af23cf3efbdb8ac8283fe432ca61f59  results/m22f/projections/C_up/best.pt
892c205ad3ad812a4696e1807842a057099646b11de59aa00b6e29f9a32d94f7  results/m22f/projections/C_up/best_training.pt
3136fe8260e0ec775a4d876c3c7c4567456b1c063685ce7e2fd247842a22f25b  results/m22f/projections/C_up/final.pt
26e179c773198230c3dfcb22683ab80fb710eb48ec662905a48149fa3898cc63  results/m22f/projections/C_up/final_training.pt
da23ff252b5e977d41288001396493f183a513af218f1dfe960cd482cd733bd2  results/m22f/projections/D_gate/best.pt
8e85492ba40102bf00dc7f7cd1f6606e323ff9e844042e0a92ffaa987b119878  results/m22f/projections/D_gate/best_training.pt
3f9e047a4a1d38867dee6013dffc75a15e28bfbdcb781e34105e462337ebd4ba  results/m22f/projections/D_gate/final.pt
0786abd1584c2ceff8ba07739f7efa212c55679ffddd917d41818db691720451  results/m22f/projections/D_gate/final_training.pt
3e68549b188e25eeeb811968e8d081a18af23cf3efbdb8ac8283fe432ca61f59  results/m22f/projections/D_up/best.pt
892c205ad3ad812a4696e1807842a057099646b11de59aa00b6e29f9a32d94f7  results/m22f/projections/D_up/best_training.pt
3136fe8260e0ec775a4d876c3c7c4567456b1c063685ce7e2fd247842a22f25b  results/m22f/projections/D_up/final.pt
26e179c773198230c3dfcb22683ab80fb710eb48ec662905a48149fa3898cc63  results/m22f/projections/D_up/final_training.pt
ff89fd7dc77a7b5c43f09781cb8da548b66e91737f429c151ab2e32eeb3c1f1d  results/m22g/down/C/best_fp32.pt
17acf0689314e38ab56e92d04b1387c7998e173db77324edede959ea8ff8b1b4  results/m22g/down/C/best_int4_g32.pt
112804e0e1fbe6c5af3af19640adfa31f8b45f6feb6c7b780095130fbe701d63  results/m22g/down/C/final_fp32.pt
0ed3a8e14c5d79c79317355199d0774ee1334c0fb5910e0591f9045770ab228b  results/m22g/gate_C/best.pt
e56030212828bda7cd057de61cd367bfca8e2e045645a47081ed62a5ace5b655  results/m22g/gate_C/best_training.pt
f95250f47ed478c395521d5597c534966e3e1b2256fd8b2291895ceb68c8ddee  results/m22g/gate_C/final.pt
5e860dd7b5865704bbe6b4f9e184b82c0956cb96f3eee5387050409e8a728df8  results/m22g/joint/C/checkpoint/best.pt
eed7c4561baa4771022cbea9aa313cb45f50cd5a419ca73d71d30ccdde336b7a  results/m22g/joint/C/checkpoint/final.pt
2f07e2f1ff0b853732f1eaab575e2b0aa1307501df171502424f7575783102dd  results/m22h/down/layer_42_nonlinear/best_fp32.pt
187e182ad919c2e99fdb5efc4a3c709d87dda0ab7e37031bcce653487aa835a3  results/m22h/down/layer_42_nonlinear/best_int4_g32.pt
0a22f7f88c6726438bd99e3a5351d49baff2ea608c2a84a53254f0b6677e0dd2  results/m22h/down/layer_42_nonlinear/final_fp32.pt
887c3f1a111fc607a3d12215b9d9f1409e34e60b28abf714e68d1ad5e0c8c9cf  results/m22h/down/layer_6_nonlinear/best_fp32.pt
a2ca7c970a2e29983d5e9a48d5261ce54bd76fcf7257850d5247ecd986416ffb  results/m22h/down/layer_6_nonlinear/best_int4_g32.pt
97475bf60636bf034749d4f3911246da0f595815b607912c1ec00621c0e644a9  results/m22h/down/layer_6_nonlinear/final_fp32.pt
74d8767a7c5f9d2a628e1ff04ef91848879cffb51f3163e9d72be4d5595535e0  results/m22h/joint/layer_42_nonlinear/checkpoint/best.pt
3bc41d9e7c94101da5a5e98191a517b93308408a88dea470d016e634c6d83133  results/m22h/joint/layer_6_nonlinear/checkpoint/best.pt
a3c1c7cda944a10f7b6a6f4645c0825ff6c9eea9b6c2e0a7404ac6e2c42257e0  results/m22h/projections/layer_42_nonlinear_gate/best.pt
24794164b05f2b6f0ad2f6f7ca08c2c161365c10ec9c80bdba91f20be75a5aee  results/m22h/projections/layer_42_nonlinear_gate/best_training.pt
1d4de2d69eff15b3d276faacf4c85676e8c8cf08172b6d453a6eac128c11faf4  results/m22h/projections/layer_42_nonlinear_gate/final.pt
2261e448b7fe52bc880380742c30d0a9cdc06872e986d51f14b1dcf485edb626  results/m22h/projections/layer_6_nonlinear_gate/best.pt
26d4a83826ef8d4b9869fd2747f1cdc45c9e1840b2ff27ea1a2b0bf1256e18fb  results/m22h/projections/layer_6_nonlinear_gate/best_training.pt
0aeeaaa0bea36c5162ddd9f7e04c0b76c17ee898f558f5d33b2576386bbafb59  results/m22h/projections/layer_6_nonlinear_gate/final.pt
```

## Post-deletion verification

After deletion, verify that all 53 paths are absent, all retained replacement
paths and metadata remain, the cleanup ledger is readable, and filesystem
available space is measured with `df -h` and `stat`, not apparent size alone.

Verification completed 2026-12-02:

- All 53 deletion paths are absent.
- Allocated project space fell from `182,767,112,192` to
  `151,095,508,992` bytes: **31,671,603,200 bytes recovered**.
- Root filesystem availability is `95,479,873,536` bytes (approximately
  **88.93 GiB**, 83% used).
- Retained result-tree allocations are:
  - M22F: `7,711,404,032` bytes;
  - M22G: `5,133,447,168` bytes;
  - M22H: `10,695,749,632` bytes.
- Retained controls verified present: M22F-A gate/up, joint and down;
  M22G-D gate/joint/down; and M22H V1 layer-06/layer-42 controls.
- M22F, M22G and M22H reports, histories, configurations, activation data,
  corpus material, and this ledger remain present.
