# CU-NO Experiment 0 (Step 2) — Plan

**Status:** LOCKED (signed off before downloading the training shard, training any model, or opening the final test shard).  
**Experiment Type:** PCM-NO–motivated inference-time feedback ablation ([arXiv:2611.19753v1, Sec. 3 & 5](https://arxiv.org/html/2611.19753v1#S3)).

---

## 1. Scientific Question & Scope

**Core Question:**  
With the same frozen direct-state 2D FNO and the same discrete spectral Leray projection, does feeding the projected velocity back into the autoregressive history (**Arm C**) improve forecast accuracy over projecting only the scored outputs while feeding back raw predictions (**Arm B**)?

**Exact Relationship to PCM-NO (`arXiv:2611.19753v1`):**
- **Arm A (Raw Reference):** Unconstrained direct-state FNO rollout (analogous to PCM-NO's unconstrained FNO baseline, though trained here with 1-step teacher forcing rather than autoregressive rollout training).
- **Arm B (Scoring-Only Control):** Scores `P(u_hat)` but feeds raw `u_hat` back into history. This is our output-cleanup control, **not** PCM-NO's `FinalProj`.
- **Arm C (Inference-Time Closed-Loop Projection):** Scores `P(u_hat)` and feeds `P(u_hat)` back into history. Closest inference-time analogue to `FinalProj`. Unlike PCM-NO's controlled replay (which holds candidate updates fixed), both B and C let the same frozen model generate its own next prediction from each arm's history.
- **Out of Scope for Step 2 (Deferred to Arm D):** Full PCM-NO (learning a projected state increment inside an autoregressive multi-step training loop).
- **Interpretation Boundary:** A positive result (`C < B` with equal or better completion) shows corrected feedback can help this frozen model without retraining. A null or negative result (`C >= B`) does **not** refute PCM-NO.

---

## 2. Pinned Data, Splits, and Leakage Controls

All shard URLs are pinned to `The Well` commit `aac88c0b5eb9cbe4b7b2797eaaa550a43706fb44`:

| Role | Pinned Registry Source | Confirmed Size (HEAD) | Access Rule |
|---|---|---|---|
| Preflight (already on M5) | `valid/shear_flow_Reynolds_1e5_Schmidt_2e0.hdf5` (`registry.yaml#L866-L867`) | 1.68 GB (preflight passed) | **Preflight-only.** Never used for training, tuning, normalization, or rollout-window selection. |
| Fit / Tune / Same-Re Holdout | `Re = 50,000, Sc = 2` train shard (`registry.yaml#L844`) | `13,421,804,600` bytes (~13.42 GB) | Download to `.part`, validate header, record local SHA-256 before promoting. |
| Shifted-Re Final Test | `Re = 100,000, Sc = 2` test shard (`registry.yaml#L809`) | `1,677,753,144` bytes (~1.68 GB) | **Keep unopened** until model weights, runner, and scorer are frozen and all fit/tune gates pass. |

**Header & Split Rules:**
1. **Header inspection before fitting:** Verify actual train-shard dtype, shape `(32, 200, 256, 512, 2)` for `t1_fields/velocity`, spatial axes (`x ∈ [0, 1)`, `y ∈ [-1, 1)`, uniform spacing `dx = dy = 1/256` matching `Lx = 1`, `Ly = 2`), `spatial_dims == ['x', 'y']`, and per-trajectory metadata tuples `(scalars/width, scalars/n_shear, scalars/n_blobs)`. Use metadata tuples as group IDs and frame-1 hashes strictly as an intra-shard duplicate check (not proof of distinct starting conditions across Reynolds numbers).
2. **Deterministic width-balanced whole-trajectory split (never split by frame):** Once 32 distinct trajectory groups are confirmed, sort trajectories deterministically by `(width, n_shear, n_blobs, traj_idx)` and partition into 4 contiguous width quartiles of 8 trajectories each (`Q0..Q3`). Within each quartile, select deterministically:
   - `Q[i][1]` → **`tune`** (4 trajectories total, one per width quartile)
   - `Q[i][6]` → **`same_re_holdout`** (4 trajectories total, one per width quartile; kept out of model selection)
   - Remaining 6 per quartile → **`fit`** (24 trajectories total)  
   Write exact trajectory indices, metadata tuples, and quartile assignments to `split_manifest.json` before training. (If the train shard has fewer than 4 distinct `width` values or non-32 group count, stop and amend `split_manifest.json` explicitly before fitting.)
3. **Normalization:** Compute per-component `(vx, vy)` mean and standard deviation on the **24 `fit` trajectories only**, using **frames `1..199` only**.
4. **Frame-0 exclusion rule:** Keep frame `0` intact on disk, but exclude it from normalization, all training windows, and all rollout histories/targets.
5. **Cross-split IC overlap check (post-freeze):** Holding out `Re = 100,000` avoids the reported same-Re cross-Schmidt overlap (`the_well#106`), but does not guarantee unseen starting conditions. After weights and scorer are frozen, compare `(width, n_shear, n_blobs)` tuples of both holdouts against `fit` and `tune`, and label any overlap explicitly—never silently drop overlapping cases or call them unseen initial conditions. Do not attribute differences between `same_re_holdout` (`50k`) and `shifted_re_test` (`100k`) to Reynolds number alone.

---

## 3. Discrete Constraint Operator & Eq. 10 Verification

- **Implemented Operator (`divfree.py`):** 2D FFT in `float64` over the native rectangular grid `(nx, ny) = (256, 512)` with `x` at `axis=-2` (`Lx = 1.0`, `x ∈ [0, 1)`) and `y` at `axis=-1` (`Ly = 2.0`, `y ∈ [-1, 1)`). Angular wavenumbers `k = 2*pi*fftfreq(n, d=L/n)` with even Nyquist mode `k[n // 2] = 0.0` explicitly zeroed; modes with `kx^2 + ky^2 == 0` are left untouched by `leray_project`.
- **Operator & Reference Hygiene:**
  - Verify the implemented spectral divergence and Leray projector with an **asymmetric known field** (`kx != ky` on the rectangular `Lx = 1, Ly = 2` domain) to guarantee zero axis/component swaps.
  - Report `proj_rel_change = ||P(u_ref) - u_ref||_2 / ||u_ref||_2` on stored reference frames as a diagnostic.
  - Do **not** claim our discrete spectral operator is identical to the simulator's internal operator, and do **not** attribute the reference divergence residual to storage precision without direct evidence.
- **PCM-NO Eq. 10 Feasibility Check:** Perform the Eq. 10 bridge check on a **projected copy** (`u_feas = P(u_ref)`) as the feasible input. Leave the actual forecast histories unmodified.

---

## 4. Pinned Baseline Model, Training Budget & Checkpoint Gate

- **Model:** Direct-state 2D FNO (velocity-only `(vx, vy)`; no increment head, no tracer, no pressure, no `Re`/`Sc` conditioning).
  - **Input:** 4 consecutive normalized velocity frames → shape `(B, 8, 256, 512)` (native grid, no spatial downsampling).
  - **Output:** Next normalized velocity frame → shape `(B, 2, 256, 512)`.
  - **Architecture:** `width = 32`, `4` spectral 2D conv layers, Fourier modes `(modes_x = 16, modes_y = 32)`, GELU activations, pointwise `1×1` linear skip convolutions. Log exact parameter count before training.
- **Training Data:** Sliding 1-step windows `(t..t+3 -> t+4)` for `t = 1..195` on the 24 `fit` trajectories (`4,680` samples).
- **Seed & Optimization:**
  - Global seed: `20261218` (weights, DataLoader).
  - Loss: Relative velocity $L^2$ loss on normalized `(vx, vy)`.
  - Optimizer: `AdamW(lr=1e-3, weight_decay=1e-4)`, cosine annealing schedule to `1e-5`, gradient norm clipping `1.0`.
  - Batch size: `8` (or `4` with 2× grad accumulation if required by the fit-side memory probe).
  - Budget: **30 epochs** max.
- **Machine Selection Gate:** Run a small fit-side timing and peak-memory probe (10 batches) before committing the full 30-epoch run to M5 Max (MPS) or DGX Spark (CUDA).
- **Strict Tune-Only Checkpoint Selection Gate:** After each epoch, score **only Arm A (raw)** on the 4 `tune` trajectories over the primary 20-step window (`frames 5–24`).
  - Consider **only** epochs where raw Arm A completes all 4 primary `tune` rollouts with finite values.
  - Select the qualifying epoch minimizing mean pooled 20-step Arm A relative $L^2$ error, and require that mean pooled error to **strictly beat last-frame persistence** (repeating frame 4 for steps 5–24) on those same 4 `tune` trajectories.
  - **Hard Stop Rule:** If **no** epoch completes all 4 `tune` rollouts and beats persistence, **STOP**—do **not** fall back to 1-step loss and do **not** open `same_re_holdout` or `shifted_re_test`.
  - **Never evaluate Arm B or Arm C during checkpoint selection.** Freeze the winning checkpoint (`best_fno.pt` + SHA-256).

---

## 5. Rollout Runner Invariants & Pre-Test Stop Rules

All arms start from identical physical histories. Projection always runs in physical units (`float64` via `divfree.leray_project`), and Arm C re-normalizes `P(u_hat)` before feeding it back into the FNO.

**Mandatory Pre-Test Gates (run on `fit`/`tune` only; if ANY fails, STOP and do not open `Re = 100k` test or score holdouts):**
1. **Adapter round-trip on real `tune` ground truth:** Push real `u_true` through `norm -> FNO tensor layout -> denorm -> leray_project -> re-norm`; require `max_abs(denorm(norm(u_true)) - u_true) < 1e-6`, projected divergence `< 1e-6`, and `proj_rel_change` consistent with the reference floor.
2. **Full-horizon A/B/C wiring invariants on real model outputs:**
   - B and C produce identical step-1 scored outputs.
   - A and B have **identical raw predicted states and identical fed-back histories across all 20 steps** (`k = 1..20`), not just at step 2.
   - C alone receives the projected velocity whenever projection changes the state.
3. **Mutation & arm-order controls:** Confirm a deliberate B-buffer overwrite is caught by the verifier; run arms in both `(A, B, C)` and `(C, B, A)` orders and assert agreement, proving zero shared mutable state.
4. **Repeat-B and Identity-Feedback (`B_id`) Numerical Drift Controls (on `tune`):**
   - Run **Repeat-B (`B_rep`)** to verify run-to-run determinism.
   - Run **Identity-Feedback (`B_id`)**: score like B, while passing its feedback through C's exact full numerical round trip (`denorm -> float64 -> 2D FFT/IFFT identity without subtracting the gradient -> float32 -> re-norm`). On the primary window across all 4 `tune` trajectories, compute `drift_max = max(|E_pooled(B_rep) - E_pooled(B)|, |E_pooled(B_id) - E_pooled(B)|)` as the executable numerical drift floor.
5. **Step-by-step correction magnitude logging:** Log `rel_delta_proj_k = ||P(u_hat_k) - u_hat_k||_2 / ||u_hat_k||_2` at every step `k = 1..20`. A very large or tiny step-1 value is a **flag to investigate**, not a diagnosis.

---

## 6. Evaluation Windows, Metrics, and Decision Rules

**Fixed Rollout Windows (locked a priori; 20 steps = pilot horizon, not a replication of PCM-NO's 50-step test horizon):**
- **Primary window (early):** History frames `1–4` → score frames `5–24`.
- **Secondary window (fixed later window):** History frames `61–64` → score frames `65–84`.

**Primary Readout:**  
For each trajectory and arm, pooled 20-step relative velocity $L^2$ error in physical units (guarding against zero reference norm):
$$E_{\text{pooled}} = \frac{\sqrt{\sum_{k=1}^{20} \|\hat{u}_k - u_k\|_2^2}}{\sqrt{\sum_{k=1}^{20} \|u_k\|_2^2}}$$
- Contrasts: `B - A` (output cleanup) and `C - B` (closed-loop feedback); negative means lower error.
- Keep `same_re_holdout` (`50k`) and `shifted_re_test` (`100k`) strictly separate. Report every trajectory individually.

**Required Diagnostics (logged per trajectory and per step `k = 1..20`):**
- Step-20 endpoint relative $L^2$ (`e_20`) and mean per-step relative $L^2$.
- Divergence **before** scoring projection (raw output), divergence of the state **actually fed back**, and **scored** divergence.
- Projection correction magnitude `rel_delta_proj_k` at every step `k = 1..20`.
- Forecast vs. reference kinetic energy.
- **Inter-arm field distance (`B` vs. `C`):** `||u_hat_C - u_hat_B||_2 / ||u_ref||_2` computed directly from the same prediction arrays (distinguishes identical forecasts from equally wrong different forecasts).
- Finite completion count through step 20 and exact first failed step (`NaN`/`Inf`) for any failure; reject duplicate or missing `(split, window, trajectory, arm)` records.

**Pairing & Pilot Decision Bar:**
- Compute `C - B` and `B - A` strictly on trajectories where **both** arms stayed finite through step 20. Lower error on survivors with worse completion is reported as a **tradeoff, not a win**.
- **Pilot Decision Bar (primary window only; secondary window `65–84` stays descriptive):** Require all **4 completed B/C pairs** in a split, at least **3 of 4** agreeing in direction, and a signed median `C - B` in that direction whose magnitude is **`>= 0.001`** (practical bar) **and `> 10 × drift_max`**, where `drift_max` is the largest absolute pooled-score difference from `B_rep` or `B_id` versus `B` across the 4 `tune` trajectories on the primary window. (The `10×` multiplier is a conservative pilot rule, not a statistical confidence claim.) Report smaller effects or split directions as **below the pilot's decision bar**.
- With 4 trajectories per split, this is a directional pilot—report direction and magnitude, not statistical equivalence or a general performance claim.

---

## 7. Next Operational Step (Only After Sign-Off)

1. Stage (`curl` to `.part`) and verify **only** the pinned `Re = 50,000, Sc = 2` training shard (`13,421,804,600` bytes) from `registry.yaml#L844`, validate its header, record its local SHA-256, and generate `split_manifest.json`.
2. Run the 10-batch fit-side timing/memory probe before committing to a machine.
3. Do **not** download or open the `Re = 100,000, Sc = 2` test shard (`1,677,753,144` bytes) until all Section 4–5 gates pass.
