# CU-NO: Experiment 0 Reproducibility Companion

**Scoring Cleanup Is Not Closed-Loop Feedback: Isolating Inference-Time Leray Projection Effects in Autoregressive Neural Operators**

Chun Tang | Kunpeng Sovereign Lab (KSL)

[Read the preprint on Zenodo](https://doi.org/10.5281/zenodo.25470954) · December 20, 2026

**Release scope:** saved-output replay of Experiment 0 (pre-replication pilot). This companion allows readers to inspect the experimental protocol, audit the recorded results, and regenerate the result tables and diagnostic figures without downloading the simulation data or loading a neural-network checkpoint. It is not an end-to-end training or inference reproduction package.

## Research question

Does applying an incompressibility projection to a neural operator's forecast improve accuracy because it cleans up the scored output, because it changes the next prediction through feedback, or both?

Experiment 0 uses a one-step-trained 2D Fourier Neural Operator (FNO) with frozen weights and four-frame input histories, evaluated autoregressively on periodic incompressible shear flow from [The Well, shear_flow v2](https://polymathic-ai.org/the_well/datasets/shear_flow/). The same discrete spectral Leray projector is used where projection is enabled.

| Arm | Scored output | State fed into next prediction |
| --- | --- | --- |
| A | Raw | Raw |
| B | Projected | Raw |
| C | Projected | Projected |

Lower pooled relative L2 error is better. For a given trajectory and window:

`E_C − E_A = (E_B − E_A) + (E_C − E_B)`

The first contrast isolates scoring cleanup; the second isolates the closed-loop feedback effect when both arms score projected outputs. The identity holds for individual paired scores (and paired means), not in general for independently computed medians.

## Results at a glance

| Primary 20-step holdout | Median B − A | Median C − B | C worse than B |
| --- | ---: | ---: | ---: |
| Same Re (50,000) | −0.000008 | +0.000616 | 3/4 |
| Shifted Re (100,000) | −0.000160 | +0.002152 | 4/4 |

The shifted-Re primary result exceeds the locked practical decision bar of 0.001 and ten times the measured tune drift floor. The same-Re primary result is below the practical bar. All three arms outperform last-frame persistence on all eight primary trajectory-windows; the later descriptive windows have exceptions.

Across the 16 trajectory-windows, B improves on A in 16/16, while C is worse than B in 15/16. B and C tie at step 1, as their starting histories are identical and both score projected forecasts. The later error separation occurs after feedback differs.

![Per-step separation on shifted-Re primary trajectory 0](fig1_per_step_separation.svg)

![Paired contrasts across the pilot](fig2_paired_contrasts.svg)

### Scope and limitations

- One FNO training run (30 epochs; selected epoch 29), not a multi-seed replication.
- The four same-Re holdout trajectories have initial-condition parameter tuples distinct from fitting and tuning. All four shifted-Re trajectories share tuples with the fitting set; the comparison does not establish unseen-initial-condition generalization or isolate the effect of Reynolds number alone.
- Primary window: observe frames 1–4, forecast 5–24. Secondary window: observe frames 61–64, forecast 65–84. The secondary window is a separate restart, not an extension of the primary rollout.
- The experiment measures a feedback effect for this frozen model. It does not establish a physical mechanism, prove that projection is generally harmful, or test PCM-NO-style training through projection.

## Repository contents

| File | Purpose |
| --- | --- |
| `PLAN.md` | Locked pilot design and decision rule. |
| `split_manifest.json` | Fit, tune and same-Re holdout assignments and local dataset fingerprints. |
| `pretest_summary.json` | Five tune-only verification gates, including projector/adapter checks, feedback wiring, mutation/order controls and numerical drift measurement. |
| `holdout_summary.json` | Recorded pooled and endpoint scores, paired contrasts, completion counts and initial-condition overlap audit. |
| `holdout_step_diagnostics.csv` | 960 per-step records, indexed by split, window, trajectory, arm and step. |
| `SCHEMA.md` | Field definitions, table grain, keys and metrics. |
| `replay_pilot_outputs.py` | Read-only verifier, report and figure generator, with synthetic positive and negative self-tests. |
| `fig1_per_step_separation.svg` | Per-step diagnostic plot. |
| `fig2_paired_contrasts.svg` | Paired trajectory contrasts. |
| `LICENSE` | License for the original companion software. |
| `CITATION.cff` | Citation metadata with the preferred preprint citation. |

## Replay the saved results

Requires Python 3.10 or later. The core replay and SVG generation use the standard library; Matplotlib is optional for PNG output. No GPU, MPS device, HDF5 data, model weights or training environment is required.

From the repository root, use an unused output directory:

```bash
python replay_pilot_outputs.py --holdout-dir . --pretest-json pretest_summary.json --out-dir replay-out
```

On macOS/Linux use `python3` if the interpreter is named that instead. The single-line command also works in Windows PowerShell with the appropriate Python executable.

The script generates `REPLAY_REPORT.md` (Tables 3 and 4 and a trajectory-0 walkthrough) and the two SVG figures in the output directory. If Matplotlib is available, it also generates PNGs. A failed integrity check returns a nonzero exit status; do not treat a failed replay report as verified.

Expected checks for these pilot receipts:

- 48/48 summary arm keys and exactly 960 per-step keys.
- Recorded pretest checkpoint digest and drift consistency against the independent pretest receipt.
- Paired contrasts, summary statistics and the locked primary decision rule recomputed from the saved summary scores.
- Step-1 B/C equality on all 16 trajectory-windows.

To run the built-in tests with synthetic inputs, use a **different** output directory:

```bash
python replay_pilot_outputs.py --self-test --out-dir replay-selftest
```

The tests include a passing synthetic fixture and failures for a corrupted step-1 comparison, an unexpected step key with unchanged row count, and a mismatched pretest drift value. Synthetic outputs are not experimental evidence.

## Independent score audit

The pooled error is computed over the entire scored window rather than averaging the 20 individual relative errors. It can also be reconstructed from the saved per-step fields:

`E_pooled = sqrt(sum(ke_ref[k] * rel_l2[k]^2) / sum(ke_ref[k]))`

Here `ke_ref[k]` is the spatially averaged reference kinetic energy and `rel_l2[k]` is the scored frame's relative L2 error. The formula applies to this fixed spatial grid and velocity representation. Group the CSV by split, window, trajectory and arm, and compare the result to the corresponding pooled summary score. This is a separate consistency check on saved outputs; it does not regenerate the underlying velocity fields.

## Provenance and integrity

- Training run: `run-20261219T203556Z-15407`
- Pretest run: `run-20261219T223517Z-15946`
- Holdout run: `run-20261219T230751Z-16125`
- Exploratory forensics run (described in the preprint): `run-20261220T184301Z-21520`
- Recorded frozen checkpoint SHA-256: `27489faefef87d73aed4d39a04586624b8c5c608683586e5a0e1d85b382df267`
- Measured tune drift: `6.5176040432712856e-09`; ten-fold drift floor: `6.5176040432712856e-08`.

The checkpoint digest identifies the model recorded in the original experiment. The checkpoint itself is not included in this companion, so the replay checks recorded digest consistency rather than hashing or loading the actual weights. Dataset fingerprints in the manifest are local measurements, not independently authenticated upstream checksums. Original HDF5 fields are not included.

## Citation and licensing

Please cite:

Tang, C. (2026). *Scoring Cleanup Is Not Closed-Loop Feedback: Isolating Inference-Time Leray Projection Effects in Autoregressive Neural Operators*. Zenodo preprint. [10.5281/zenodo.25470954](https://doi.org/10.5281/zenodo.25470954).

The companion's original software is provided under the MIT license (see [LICENSE](LICENSE)). Third-party datasets, software and the manuscript retain their respective terms. See the preprint for related work, experimental methods, limitations and the AI-assistance disclosure.

Future experiments will be separately versioned. The published Experiment 0 evidence is preserved even if later results differ.
