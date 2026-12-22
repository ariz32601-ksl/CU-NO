# CU-NO Experiment 0 — Receipt & Artifact Schema Dictionary

Metadata and table-grain dictionary for all preserved Experiment 0 JSON/CSV receipts. Structured so both human reviewers and automated verification tools can audit joins, grains, units, and formulas directly.

---

## 1. `split_manifest.json` (`Re = 50,000, Sc = 2` Training Shard)
- **Grain:** 1 row per trajectory (`32` rows in `trajectories[]`).
- **Primary key:** `traj_idx` (`0..31`).
- **Key fields:**
  - `shard_path` (`string`), `shard_bytes` (`int`, `13421804600`), `shard_sha256` (`string`, local SHA-256).
  - `velocity_shape` (`[32, 200, 256, 512, 2]`), `velocity_dtype` (`"float32"`).
  - `splits` (`object`): disjoint ID arrays `{ "fit": [24], "tune": [4], "same_re_holdout": [4] }` covering `0..31` exactly once.
  - `trajectories[].width` (`float`), `n_shear` (`int`), `n_blobs` (`int`), `group_id` (`[width, n_shear, n_blobs]`).
  - `trajectories[].width_quartile` (`0..3`), `pos_in_quartile` (`0..7`), `split` (`"fit" | "tune" | "same_re_holdout"`).
  - `trajectories[].frame1_sha256` (`string`, duplicate check — frame 0 excluded), `finite_frames_1_to_199` (`bool`).

---

## 2. `pretest_summary.json` (`exp0-step4-pretest`, Fit/Tune Only)
- **Grain:** 1 summary object per pre-test verification run (`run-20261219T223517Z-15946`).
- **Key fields:**
  - `verdict` (`string`): must equal `"PRETEST GATES PASSED (MPS)"` before final holdout runs.
  - `checkpoint.checkpoint_sha256_verified` (`string`): SHA-256 verified *before* loading `best_fno.pt`.
  - `gate1_asymmetric_operator` / `gate1_adapter_and_eq10`: operator divergence, adapter round-trip (`< 1e-6`), float64 reference projection (`< 1e-6`), PCM-NO Eq. 10 affine projected-copy check.
  - `gate2_wiring_by_traj` / `gate2_ckpt_armA_repro`: full 20-step actual `x_in` history wiring and exact Step-3 Arm A reproduction.
  - `gate3_mutation_control`: verifies deliberate B overwrite triggers wiring failure codes (`AB_HISTORY_MISMATCH`, `AB_RAW_MISMATCH`, `AB_FB_MISMATCH`, `C_STEP1_NO_PROJ_FEEDBACK`).
  - `gate3_arm_order_control`: bitwise `(A,B,C)` vs `(C,B,A)` comparison across all steps and arms.
  - `gate4_tune_drift.drift_max` (`float64`): `max(|B_rep − B|, |B_id − B|)` across the 4 `tune` trajectories on `primary_5_24` (`6.5176040432712856e-09`).
  - `gate5_record_keys_ok` (`bool`): uniqueness of `(split, window, trajectory, arm)` keys (`20/20` on tune).

---

## 3. `holdout_summary.json` (`exp0-step5-holdout`)
- **Grain:** 4 `(split, window)` blocks in `blocks{}`; inside each block's `trajectories[]`, **1 row per `(split, window, trajectory)`** (`16` rows total = `48` `(split, window, trajectory, arm)` records).
- **Block keys:** `same_re_holdout__primary_5_24`, `shifted_re_test__primary_5_24`, `same_re_holdout__secondary_65_84`, `shifted_re_test__secondary_65_84`.
- **Top-level fields:** `run_id`, `run_mode` (`"MPS"`), `checkpoint`, `pretest_drift_source.drift_max`, `record_keys_verified` (`48`), `ic_overlap_audit`.
- **Per-block fields:** `completion` (`{A, B, C, total}`), `B_minus_A_median`, `B_minus_A_mean`, `C_minus_B_median`, `C_minus_B_mean`, `C_vs_B_sign_counts` (`{C_better_neg, C_worse_pos, tie}`), `verdict`, `verdict_reason`.
- **Per-trajectory fields:**
  - `traj_idx` (`int`), `ic_overlap_label` (`"distinct_from_fit_and_tune" | "overlaps_fit" | "overlaps_tune" | "overlaps_fit_and_tune"`).
  - `persistence_pooled` (`float`): pooled relative L2 error of repeating the last observed history frame across all 20 targets (physical units).
  - `E_A_pooled`, `E_B_pooled`, `E_C_pooled` (`float | null`): `‖u_pred[1:20] − u_ref[1:20]‖₂ / ‖u_ref[1:20]‖₂` in `float64` physical units.
  - `E_A_endpoint`, `E_B_endpoint`, `E_C_endpoint` (`float | null`): relative L2 error at step `k = 20`.
  - `B_minus_A` = `E_B_pooled − E_A_pooled` (output cleanup); `C_minus_B` = `E_C_pooled − E_B_pooled` (closed-loop feedback).
  - `BC_pooled_field_dist` (`float | null`): `‖u_C[1:20] − u_B[1:20]‖₂ / ‖u_ref[1:20]‖₂` (window-level field separation).

---

## 4. `holdout_step_diagnostics.csv` (`exp0-step5-holdout`)
- **Grain:** 1 row per **`(split, window, trajectory, arm, step)`** (`2 × 2 × 4 × 3 × 20 = 960` unique rows).
- **Composite primary key:** `(split, window, trajectory, arm, step)`.
- **Columns:**
  - `split` (`string`): `same_re_holdout` | `shifted_re_test`.
  - `window` (`string`): `primary_5_24` (hist `1..4` → targets `5..24`) | `secondary_65_84` (hist `61..64` → targets `65..84`, non-continuation).
  - `trajectory` (`int`): trajectory index inside its shard (`[5,17,20,29]` for 50k; `[0,1,2,3]` for 100k).
  - `arm` (`string`): `A` (raw/raw) | `B` (projected-scored/raw-fed-back) | `C` (projected/projected).
  - `step` (`int`): `1..20` within the window.
  - `rel_l2` (`float`): single-step physical-unit relative L2 error of the scored frame vs. `u_ref`.
  - `rel_delta_proj` (`float`): `‖P(û_k) − û_k‖₂ / ‖û_k‖₂` (magnitude of Leray projection correction on raw proposal).
  - `raw_rel_div`, `raw_rms_div` (`float`): discrete spectral relative/RMS divergence of raw proposal `û_k` before projection.
  - `fb_rel_div`, `fb_rms_div` (`float`): discrete divergence of the **actual tensor fed back** into the history buffer (post-`float32` cast and re-normalization).
  - `scored_rel_div`, `scored_rms_div` (`float`): discrete divergence of the scored output frame (`float64` projected for B and C).
  - `ke_pred`, `ke_ref` (`float`): domain-mean kinetic energy `0.5 * mean(vx² + vy²)` of scored prediction and reference.
  - `bc_step_field_dist` (`float` for B/C, empty string for A): single-step `‖u_C(k) − u_B(k)‖₂ / ‖u_ref(k)‖₂` (`0.0` at `step = 1`).

---

## 5. Locked Primary Decision Rule (`PLAN.md` §6)
Applied strictly to `primary_5_24` (secondary `65..84` is descriptive only):
1. All **4/4** B/C pairs completed.
2. At least **3/4** pairs agree in sign.
3. **`|median(C − B)| >= 0.001`** (practical engineering bar) **AND** **`|median(C − B)| > 10 × drift_max`** (`6.5176040432712856e-08`).
