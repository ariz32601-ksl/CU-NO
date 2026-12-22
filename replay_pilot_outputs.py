#!/usr/bin/env python3
"""CU-NO Experiment 0 — Saved-Output Replay, Verification, Walkthrough & Figures.

Read-only replay of preserved Experiment 0 receipts (`holdout_summary.json` and
`holdout_step_diagnostics.csv`). Never reads HDF5 shards or model checkpoints.

Verifies:
  1. 48 unique (split, window, trajectory, arm) records in holdout_summary.json
     and exact expected 960 CSV keys for every arm at steps 1..20 (zero missing,
     zero unexpected, zero duplicate, zero NaN/non-finite diagnostic values).
  2. Independent match of copied drift_max, pretest_run_id, and checkpoint SHA-256
     against the original pretest_summary.json receipt.
  3. Exact recomputation of per-trajectory (B - A), (C - B), block medians, block
     means, sign counts, and the locked primary_5_24 decision rule (vs. tol=1e-12).
  4. Step-1 B/C identity across all 16 holdout trajectory-windows directly from
     the per-step CSV (|rel_l2(C,1) - rel_l2(B,1)| < 1e-15 and bc_step_field_dist == 0).

Outputs:
  - REPLAY_REPORT.md (Tables 3 & 4 + end-to-end 1-claim walkthrough for defense prep)
  - fig1_per_step_separation.svg (+ .png if matplotlib is installed)
  - fig2_paired_contrasts.svg (+ .png if matplotlib is installed)

Core replay + SVG generation uses only the Python standard library so it runs on
any Python 3.10+ environment (including M5 venvs without matplotlib).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile

DEFAULT_HOLDOUT_DIR = (
    Path.home()
    / "CUNO-Report"
    / "exp0-step5-holdout"
    / "run-20261219T230751Z-16125"
)
DEFAULT_PRETEST_JSON = (
    Path.home()
    / "CUNO-Report"
    / "exp0-step4-pretest"
    / "run-20261219T223517Z-15946"
    / "pretest_summary.json"
)
DEFAULT_OUT_DIR = Path.home() / "CUNO-Report" / "exp0-replay-real"

BLOCK_ORDER = (
    ("same_re_holdout", "primary_5_24", "same_re_holdout (50k) | primary_5_24"),
    ("shifted_re_test", "primary_5_24", "shifted_re_test (100k) | primary_5_24"),
    ("same_re_holdout", "secondary_65_84", "same_re_holdout (50k) | secondary_65_84"),
    ("shifted_re_test", "secondary_65_84", "shifted_re_test (100k) | secondary_65_84"),
)

# Palette aligned with Paper 1 / KSL visual system
TEAL = "#0B6E6E"
INK = "#142230"
BODY = "#243442"
MUTED = "#526575"
CARD_FILL = "#F1F5F7"
CARD_BORDER = "#D5E0E6"
GRID = "#E2E8EC"
BLUE = "#2B5C8F"
OCHRE = "#B85A1B"
CRIMSON = "#B83232"
TRAJ_COLORS = ("#2B5C8F", "#0B6E6E", "#7C6A9A", "#B85A1B")


def _fmt_opt(val: float | None, spec: str = ".6f") -> str:
    if val is None or not math.isfinite(val):
        return "INCOMPLETE"
    return format(val, spec)


def _xml_esc(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def evaluate_primary_verdict(
    cb_pairs: list[float],
    comp_b: int,
    comp_c: int,
    drift_max: float,
) -> tuple[str, str]:
    """Recompute the locked PLAN.md §6 primary-window decision rule."""
    if len(cb_pairs) < 4:
        tradeoff = comp_c != comp_b
        verdict = "INCOMPLETE / TRADEOFF" if tradeoff else "INCOMPLETE (< 4/4 B/C pairs)"
        return verdict, f"Completed B/C pairs = {len(cb_pairs)}/4 (comp_B={comp_b}, comp_C={comp_c})."
    cb_med = float(statistics.median(cb_pairs))
    c_better = sum(1 for d in cb_pairs if d < 0.0)
    c_worse = sum(1 for d in cb_pairs if d > 0.0)
    c_tie = sum(1 for d in cb_pairs if d == 0.0)
    meets_practical = abs(cb_med) >= 0.001
    meets_drift = abs(cb_med) > (10.0 * drift_max)
    if c_better >= 3 and cb_med < 0.0 and meets_practical and meets_drift:
        return (
            "DIRECTIONAL IMPROVEMENT (C < B; meets pilot decision bar)",
            f"4/4 pairs, {c_better}/4 negative, signed median={cb_med:+.6f}.",
        )
    if c_worse >= 3 and cb_med > 0.0 and meets_practical and meets_drift:
        return (
            "DIRECTIONAL DEGRADATION (C > B; meets pilot decision bar)",
            f"4/4 pairs, {c_worse}/4 positive, signed median={cb_med:+.6f}.",
        )
    reasons = []
    if max(c_better, c_worse) < 3:
        reasons.append(f"sign split ({c_better} neg / {c_worse} pos / {c_tie} tie; need >= 3/4)")
    if not meets_practical:
        reasons.append(f"|median|={abs(cb_med):.6f} < 0.001 practical bar")
    if not meets_drift:
        reasons.append(f"|median|={abs(cb_med):.3e} <= 10*drift_max ({10.0 * drift_max:.3e})")
    return "BELOW PILOT DECISION BAR", "; ".join(reasons)


def load_and_verify(
    holdout_dir: Path,
    pretest_json_path: Path | None = None,
    tol: float = 1e-12,
) -> dict[str, object]:
    """Load holdout receipts + original pretest_summary.json and run all integrity checks."""
    json_path = holdout_dir / "holdout_summary.json"
    csv_path = holdout_dir / "holdout_step_diagnostics.csv"
    if not json_path.is_file():
        raise RuntimeError(f"Missing holdout_summary.json: {json_path}")
    if not csv_path.is_file():
        raise RuntimeError(f"Missing holdout_step_diagnostics.csv: {csv_path}")

    summary = json.loads(json_path.read_text(encoding="utf-8"))
    failures: list[str] = []

    run_mode = str(summary.get("run_mode", "unknown"))
    ckpt_sha_holdout = str(summary.get("checkpoint", {}).get("checkpoint_sha256_verified", ""))
    pt_src = summary.get("pretest_drift_source", {})
    drift_raw = pt_src.get("drift_max")
    if drift_raw is None or not math.isfinite(float(drift_raw)):
        raise RuntimeError(f"Invalid drift_max in holdout_summary.json: {drift_raw!r}")
    drift_max = float(drift_raw)
    ten_x_drift = 10.0 * drift_max

    # Independent cross-check against original pretest_summary.json
    pretest_verified = False
    pretest_path_used = str(pretest_json_path) if pretest_json_path is not None else "NOT_PROVIDED"
    if pretest_json_path is None:
        failures.append("PRETEST JSON MISSING: --pretest-json is required to verify drift_max independently.")
    elif not pretest_json_path.is_file():
        failures.append(f"PRETEST JSON NOT FOUND: {pretest_json_path}")
    else:
        pretest = json.loads(pretest_json_path.read_text(encoding="utf-8"))
        expected_verdict = (
            "SYNTHETIC_TEST"
            if run_mode == "SYNTHETIC_TEST"
            else "PRETEST GATES PASSED (MPS)"
        )
        pt_verdict = str(pretest.get("verdict", ""))
        if pt_verdict != expected_verdict:
            failures.append(
                f"PRETEST VERDICT MISMATCH: pretest_summary.json has {pt_verdict!r}, expected {expected_verdict!r}"
            )
        pt_run_id = str(pretest.get("run_id", ""))
        ho_pt_run_id = str(pt_src.get("pretest_run_id", ""))
        if ho_pt_run_id and pt_run_id != ho_pt_run_id:
            failures.append(
                f"PRETEST RUN ID MISMATCH: pretest={pt_run_id!r} vs holdout pretest_drift_source={ho_pt_run_id!r}"
            )
        pt_sha = str(pretest.get("checkpoint", {}).get("checkpoint_sha256_verified", ""))
        if pt_sha.lower() != ckpt_sha_holdout.lower():
            failures.append(
                f"PRETEST CKPT SHA MISMATCH: pretest={pt_sha!r} vs holdout={ckpt_sha_holdout!r}"
            )
        pt_drift_raw = pretest.get("gate4_tune_drift", {}).get("drift_max")
        if pt_drift_raw is None or not math.isfinite(float(pt_drift_raw)):
            failures.append(f"PRETEST DRIFT INVALID: {pt_drift_raw!r}")
        else:
            pt_drift = float(pt_drift_raw)
            if abs(pt_drift - drift_max) > 1e-18:
                failures.append(
                    f"PRETEST DRIFT MISMATCH: pretest_summary.json drift_max={pt_drift:.17g} "
                    f"vs holdout_summary.json drift_max={drift_max:.17g}"
                )
            else:
                pretest_verified = (pt_verdict == expected_verdict and pt_sha.lower() == ckpt_sha_holdout.lower())

    blocks = summary.get("blocks", {})
    seen_summary_keys: set[tuple[str, str, int, str]] = set()
    dup_summary_keys = 0
    recomputed_blocks: dict[str, dict[str, object]] = {}

    total_traj_windows = 0
    ba_neg_count = 0
    cb_pos_count = 0
    ba_neg_100k = 0
    cb_pos_100k = 0
    prim_all_beat_pers = 0
    prim_total = 0
    sec_pers_misses: list[str] = []

    for split_name, win_name, _ in BLOCK_ORDER:
        bkey = f"{split_name}__{win_name}"
        if bkey not in blocks:
            failures.append(f"Missing block {bkey!r} in holdout_summary.json")
            continue
        blk = blocks[bkey]
        trajs = blk.get("trajectories", [])

        ba_pairs: list[float] = []
        cb_pairs: list[float] = []
        comp_a = comp_b = comp_c = 0
        recomp_rows: list[dict[str, object]] = []

        for r in trajs:
            tid = int(r["traj_idx"])
            for arm in ("A", "B", "C"):
                rk = (split_name, win_name, tid, arm)
                if rk in seen_summary_keys:
                    dup_summary_keys += 1
                seen_summary_keys.add(rk)

            ca = bool(r["completed_A"])
            cb = bool(r["completed_B"])
            cc = bool(r["completed_C"])
            comp_a += int(ca)
            comp_b += int(cb)
            comp_c += int(cc)

            ea = float(r["E_A_pooled"]) if r["E_A_pooled"] is not None else None
            eb = float(r["E_B_pooled"]) if r["E_B_pooled"] is not None else None
            ec = float(r["E_C_pooled"]) if r["E_C_pooled"] is not None else None
            pers = float(r["persistence_pooled"])

            ba = (eb - ea) if (ea is not None and eb is not None) else None
            cb_d = (ec - eb) if (eb is not None and ec is not None) else None

            if r["B_minus_A"] is not None and ba is not None:
                if abs(ba - float(r["B_minus_A"])) > tol:
                    failures.append(
                        f"B-A mismatch in {bkey} traj={tid}: recomputed={ba:.15g} vs saved={r['B_minus_A']}"
                    )
            if r["C_minus_B"] is not None and cb_d is not None:
                if abs(cb_d - float(r["C_minus_B"])) > tol:
                    failures.append(
                        f"C-B mismatch in {bkey} traj={tid}: recomputed={cb_d:.15g} vs saved={r['C_minus_B']}"
                    )

            if ba is not None:
                ba_pairs.append(ba)
            if cb_d is not None:
                cb_pairs.append(cb_d)

            total_traj_windows += 1
            if ba is not None and ba < 0.0:
                ba_neg_count += 1
                if split_name == "shifted_re_test":
                    ba_neg_100k += 1
            if cb_d is not None and cb_d > 0.0:
                cb_pos_count += 1
                if split_name == "shifted_re_test":
                    cb_pos_100k += 1

            if win_name == "primary_5_24":
                prim_total += 1
                if ea is not None and eb is not None and ec is not None and max(ea, eb, ec) < pers:
                    prim_all_beat_pers += 1
            else:
                misses = []
                if ea is not None and ea >= pers:
                    misses.append(f"A={ea:.6f}")
                if eb is not None and eb >= pers:
                    misses.append(f"B={eb:.6f}")
                if ec is not None and ec >= pers:
                    misses.append(f"C={ec:.6f}")
                if misses:
                    sec_pers_misses.append(f"{split_name} traj={tid} (pers={pers:.6f}): {', '.join(misses)}")

            recomp_rows.append(
                {
                    "traj_idx": tid,
                    "ic_overlap_label": str(r["ic_overlap_label"]),
                    "persistence_pooled": pers,
                    "E_A_pooled": ea,
                    "E_B_pooled": eb,
                    "E_C_pooled": ec,
                    "B_minus_A": ba,
                    "C_minus_B": cb_d,
                    "E_B_endpoint": float(r["E_B_endpoint"]) if r["E_B_endpoint"] is not None else None,
                    "E_C_endpoint": float(r["E_C_endpoint"]) if r["E_C_endpoint"] is not None else None,
                    "BC_pooled_field_dist": float(r["BC_pooled_field_dist"]) if r["BC_pooled_field_dist"] is not None else None,
                }
            )

        ba_med = float(statistics.median(ba_pairs)) if ba_pairs else None
        ba_mean = float(sum(ba_pairs) / len(ba_pairs)) if ba_pairs else None
        cb_med = float(statistics.median(cb_pairs)) if cb_pairs else None
        cb_mean = float(sum(cb_pairs) / len(cb_pairs)) if cb_pairs else None
        c_better = sum(1 for d in cb_pairs if d < 0.0)
        c_worse = sum(1 for d in cb_pairs if d > 0.0)
        c_tie = sum(1 for d in cb_pairs if d == 0.0)

        for lbl, rec_v, saved_v in (
            ("B_minus_A_median", ba_med, blk.get("B_minus_A_median")),
            ("B_minus_A_mean", ba_mean, blk.get("B_minus_A_mean")),
            ("C_minus_B_median", cb_med, blk.get("C_minus_B_median")),
            ("C_minus_B_mean", cb_mean, blk.get("C_minus_B_mean")),
        ):
            if rec_v is not None and saved_v is not None and abs(rec_v - float(saved_v)) > tol:
                failures.append(f"{bkey} {lbl} mismatch: recomputed={rec_v:.15g} vs saved={saved_v}")

        saved_sc = blk.get("C_vs_B_sign_counts", {})
        if (
            c_better != int(saved_sc.get("C_better_neg", -1))
            or c_worse != int(saved_sc.get("C_worse_pos", -1))
            or c_tie != int(saved_sc.get("tie", -1))
        ):
            failures.append(f"{bkey} sign count mismatch: recomputed=({c_better},{c_worse},{c_tie}) vs saved={saved_sc}")

        if win_name == "primary_5_24":
            verdict, v_reason = evaluate_primary_verdict(cb_pairs, comp_b, comp_c, drift_max)
            if verdict != str(blk.get("verdict", "")):
                failures.append(f"{bkey} verdict mismatch: recomputed={verdict!r} vs saved={blk.get('verdict')!r}")
        else:
            verdict = "DESCRIPTIVE_ONLY (secondary window)"
            v_reason = "PLAN.md §6 keeps secondary_65_84 descriptive."

        recomputed_blocks[bkey] = {
            "split": split_name,
            "window": win_name,
            "comp_A": comp_a,
            "comp_B": comp_b,
            "comp_C": comp_c,
            "n_total": len(trajs),
            "B_minus_A_median": ba_med,
            "B_minus_A_mean": ba_mean,
            "C_minus_B_median": cb_med,
            "C_minus_B_mean": cb_mean,
            "c_better": c_better,
            "c_worse": c_worse,
            "c_tie": c_tie,
            "verdict": verdict,
            "verdict_reason": v_reason,
            "rows": recomp_rows,
        }

    if dup_summary_keys > 0:
        failures.append(f"Duplicate keys found in holdout_summary.json: {dup_summary_keys}")
    if len(seen_summary_keys) != 48:
        failures.append(f"Expected 48 unique summary keys, found {len(seen_summary_keys)}")
    if int(summary.get("record_keys_verified", -1)) != 48:
        failures.append(f"holdout_summary.json record_keys_verified={summary.get('record_keys_verified')} != 48")

    # Verify per-step CSV
    step_data: dict[tuple[str, str, int, str, int], dict[str, float]] = {}
    dup_csv_keys = 0
    nonfinite_csv = 0
    req_float_cols = ("rel_l2", "raw_rel_div", "fb_rel_div", "scored_rel_div")
    trajs_by_block: dict[tuple[str, str], set[int]] = {}

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for line_no, row in enumerate(reader, start=2):
            sp = row["split"]
            win = row["window"]
            tid = int(row["trajectory"])
            arm = row["arm"]
            step = int(row["step"])
            ck = (sp, win, tid, arm, step)
            if ck in step_data:
                dup_csv_keys += 1
            trajs_by_block.setdefault((sp, win), set()).add(tid)

            parsed: dict[str, float] = {}
            for col in req_float_cols:
                v = float(row[col])
                if not math.isfinite(v):
                    nonfinite_csv += 1
                    failures.append(f"Non-finite {col} in CSV line {line_no}: {ck} = {row[col]!r}")
                parsed[col] = v
            raw_dist = row.get("bc_step_field_dist", "")
            parsed["bc_step_field_dist"] = float(raw_dist) if raw_dist != "" else float("nan")
            if raw_dist != "" and not math.isfinite(parsed["bc_step_field_dist"]):
                nonfinite_csv += 1
                failures.append(f"Non-finite bc_step_field_dist in CSV line {line_no}: {ck}")
            step_data[ck] = parsed

    if dup_csv_keys > 0:
        failures.append(f"Duplicate CSV rows found: {dup_csv_keys}")
    if nonfinite_csv > 0:
        failures.append(f"Found {nonfinite_csv} non-finite values in holdout_step_diagnostics.csv")

    # Require the EXACT expected CSV key set for every arm at steps 1..20 (not just count == 960)
    expected_csv_keys = {
        (sp, win, int(r["traj_idx"]), arm, step)
        for sp, win, _ in BLOCK_ORDER
        for r in recomputed_blocks.get(f"{sp}__{win}", {}).get("rows", [])
        for arm in ("A", "B", "C")
        for step in range(1, 21)
    }
    if len(expected_csv_keys) != 960:
        failures.append(f"Expected 960 derived CSV keys from summary, got {len(expected_csv_keys)}")
    actual_csv_keys = set(step_data.keys())
    missing_keys = sorted(expected_csv_keys - actual_csv_keys)
    unexpected_keys = sorted(actual_csv_keys - expected_csv_keys)
    if missing_keys or unexpected_keys:
        failures.append(
            f"EXACT CSV KEY-SET MISMATCH: missing={len(missing_keys)} (sample={missing_keys[:3]}), "
            f"unexpected={len(unexpected_keys)} (sample={unexpected_keys[:3]})"
        )

    # Verify Step-1 B/C identity across all 16 trajectory-windows
    step1_checks = 0
    step1_max_err_diff = 0.0
    step1_max_field_dist = 0.0
    for split_name, win_name, _ in BLOCK_ORDER:
        for tid in sorted(trajs_by_block.get((split_name, win_name), set())):
            kb = (split_name, win_name, tid, "B", 1)
            kc = (split_name, win_name, tid, "C", 1)
            if kb not in step_data or kc not in step_data:
                failures.append(f"Missing step-1 B or C row for {(split_name, win_name, tid)}")
                continue
            step1_checks += 1
            ediff = abs(step_data[kc]["rel_l2"] - step_data[kb]["rel_l2"])
            fdist_c = step_data[kc]["bc_step_field_dist"]
            step1_max_err_diff = max(step1_max_err_diff, ediff)
            if math.isfinite(fdist_c):
                step1_max_field_dist = max(step1_max_field_dist, abs(fdist_c))
            else:
                failures.append(f"Missing bc_step_field_dist at step 1 for C: {(split_name, win_name, tid)}")
                continue
            if ediff >= 1e-15:
                failures.append(
                    f"STEP-1 IDENTITY VIOLATION {(split_name, win_name, tid)}: "
                    f"|rel_l2(C,1) - rel_l2(B,1)| = {ediff:.3e} >= 1e-15"
                )
            if abs(fdist_c) != 0.0:
                failures.append(
                    f"STEP-1 FIELD DIST VIOLATION {(split_name, win_name, tid)}: "
                    f"bc_step_field_dist(C,1) = {fdist_c:.3e} != 0.0"
                )

    if step1_checks != 16:
        failures.append(f"Expected 16 step-1 B/C identity checks, ran {step1_checks}")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "holdout_dir": str(holdout_dir),
        "run_id": str(summary.get("run_id", "unknown")),
        "run_mode": str(summary.get("run_mode", "unknown")),
        "ckpt_sha256": str(summary.get("checkpoint", {}).get("checkpoint_sha256_verified", "unknown")),
        "ckpt_epoch": summary.get("checkpoint", {}).get("best_epoch"),
        "drift_max": drift_max,
        "ten_x_drift_max": ten_x_drift,
        "pretest_json_path": pretest_path_used,
        "pretest_independently_verified": pretest_verified,
        "n_summary_keys": len(seen_summary_keys),
        "n_csv_rows": len(step_data),
        "csv_exact_keyset_ok": (not missing_keys and not unexpected_keys and dup_csv_keys == 0),
        "step1_checks": step1_checks,
        "step1_max_err_diff": step1_max_err_diff,
        "step1_max_field_dist": step1_max_field_dist,
        "total_traj_windows": total_traj_windows,
        "ba_neg_count": ba_neg_count,
        "cb_pos_count": cb_pos_count,
        "ba_neg_100k": ba_neg_100k,
        "cb_pos_100k": cb_pos_100k,
        "prim_all_beat_pers": prim_all_beat_pers,
        "prim_total": prim_total,
        "sec_pers_misses": sec_pers_misses,
        "ic_overlap_audit": summary.get("ic_overlap_audit", {}),
        "blocks": recomputed_blocks,
        "step_data": step_data,
        "trajs_by_block": trajs_by_block,
    }


def _svg_fig1(res: dict[str, object], out_path: Path) -> None:
    """Stdlib-only vector SVG: Two-panel per-step rel_l2(C,k) - rel_l2(B,k) (primary_5_24)."""
    w, h = 980, 410
    step_data = res["step_data"]
    trajs_by_block = res["trajs_by_block"]

    panel_specs = [
        ("same_re_holdout", "same_re_holdout (Re = 50k) · primary_5_24", 72, 410),
        ("shifted_re_test", "shifted_re_test (Re = 100k) · primary_5_24", 540, 410),
    ]
    top_y, bot_y = 74, 338
    plot_h = bot_y - top_y

    # Shared symmetric/nice y range across both primary panels
    all_vals = [0.0]
    for sp, _, _, _ in panel_specs:
        for tid in sorted(trajs_by_block.get((sp, "primary_5_24"), set())):
            for k in range(1, 21):
                dc = step_data[(sp, "primary_5_24", tid, "C", k)]["rel_l2"]
                db = step_data[(sp, "primary_5_24", tid, "B", k)]["rel_l2"]
                all_vals.append(dc - db)
    ymin = min(-0.002, min(all_vals) * 1.12)
    ymax = max(0.004, max(all_vals) * 1.12)
    span = ymax - ymin

    def sy(v: float) -> float:
        return bot_y - ((v - ymin) / span) * plot_h

    def sx(x0: float, pw: float, k: int) -> float:
        return x0 + ((k - 1) / 19.0) * pw

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'font-family="Segoe UI, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>',
        f'<rect width="{w}" height="6" fill="{TEAL}"/>',
        f'<text x="32" y="34" font-size="15" font-weight="700" fill="{INK}">'
        'Figure 1. Per-step error separation: rel_l2(C, k) − rel_l2(B, k) across primary window (steps 1–20)</text>',
        f'<text x="32" y="52" font-size="11" fill="{MUTED}">'
        'Thin curves: individual trajectories · Bold curve: split median · Both arms identical at step 1 (0.000000)</text>',
    ]

    for sp, ptitle, x0, pw in panel_specs:
        parts.append(f'<text x="{x0}" y="{top_y - 10}" font-size="11.5" font-weight="700" fill="{INK}">{_xml_esc(ptitle)}</text>')
        parts.append(f'<rect x="{x0}" y="{top_y}" width="{pw}" height="{plot_h}" fill="#FFFFFF" stroke="{CARD_BORDER}" stroke-width="1"/>')

        # Y ticks (5 ticks)
        for i in range(5):
            tv = ymin + (i / 4.0) * span
            yy = sy(tv)
            parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
            parts.append(f'<text x="{x0 - 8}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="{MUTED}">{tv:+.4f}</text>')

        # Zero baseline
        y0 = sy(0.0)
        parts.append(f'<line x1="{x0}" y1="{y0:.1f}" x2="{x0 + pw}" y2="{y0:.1f}" stroke="{INK}" stroke-width="1.2" stroke-dasharray="4,3"/>')

        # X ticks
        for k in (1, 5, 10, 15, 20):
            xx = sx(x0, pw, k)
            parts.append(f'<line x1="{xx:.1f}" y1="{bot_y}" x2="{xx:.1f}" y2="{bot_y + 4}" stroke="{MUTED}" stroke-width="1"/>')
            parts.append(f'<text x="{xx:.1f}" y="{bot_y + 17}" text-anchor="middle" font-size="9.5" fill="{MUTED}">{k}</text>')
        parts.append(f'<text x="{x0 + pw / 2:.1f}" y="{bot_y + 34}" text-anchor="middle" font-size="10.5" font-weight="600" fill="{BODY}">Forecast step k</text>')

        # Curves
        tids = sorted(trajs_by_block.get((sp, "primary_5_24"), set()))
        by_step: dict[int, list[float]] = {k: [] for k in range(1, 21)}
        for idx, tid in enumerate(tids):
            col = TRAJ_COLORS[idx % len(TRAJ_COLORS)]
            pts = []
            for k in range(1, 21):
                diff = step_data[(sp, "primary_5_24", tid, "C", k)]["rel_l2"] - step_data[(sp, "primary_5_24", tid, "B", k)]["rel_l2"]
                by_step[k].append(diff)
                pts.append(f"{sx(x0, pw, k):.1f},{sy(diff):.1f}")
            parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.6" opacity="0.82" points="{" ".join(pts)}"/>')
            lx_lbl = x0 + 10 + idx * 58
            parts.append(f'<text x="{lx_lbl}" y="{bot_y + 52}" font-size="9.5" font-weight="600" fill="{col}">traj {tid}</text>')

        med_pts = [f"{sx(x0, pw, k):.1f},{sy(float(statistics.median(by_step[k]))):.1f}" for k in range(1, 21)]
        parts.append(f'<polyline fill="none" stroke="{INK}" stroke-width="2.6" points="{" ".join(med_pts)}"/>')
        parts.append(f'<circle cx="{sx(x0, pw, 1):.1f}" cy="{y0:.1f}" r="4.0" fill="{INK}"/>')
        parts.append(f'<line x1="{sx(x0, pw, 1):.1f}" y1="{y0:.1f}" x2="{sx(x0, pw, 1):.1f}" y2="{y0 - 44:.1f}" stroke="{INK}" stroke-width="0.9" opacity="0.65"/>')
        parts.append(f'<text x="{sx(x0, pw, 1) + 4:.1f}" y="{y0 - 48:.1f}" font-size="9" font-weight="700" fill="{INK}">k=1: B=C (0)</text>')
        parts.append(f'<text x="{x0 + 255}" y="{bot_y + 52}" font-size="9.5" font-weight="700" fill="{INK}">— Median</text>')

    parts.append("</svg>")
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _svg_fig2(res: dict[str, object], out_path: Path) -> None:
    """Stdlib-only vector SVG: Horizontal paired dot/strip plot of B−A and C−B across 4 blocks."""
    w, h = 980, 410
    x0, pw = 278, 662
    top_y, bot_y = 86, 330
    blocks = res["blocks"]

    all_x = [-0.002, 0.002]
    for sp, win, _ in BLOCK_ORDER:
        for r in blocks[f"{sp}__{win}"]["rows"]:
            if r["B_minus_A"] is not None:
                all_x.append(r["B_minus_A"])
            if r["C_minus_B"] is not None:
                all_x.append(r["C_minus_B"])
    xmin = min(all_x) - 0.0012
    xmax = max(all_x) + 0.0015
    span = xmax - xmin

    def sx(v: float) -> float:
        return x0 + ((v - xmin) / span) * pw

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'font-family="Segoe UI, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>',
        f'<rect width="{w}" height="6" fill="{TEAL}"/>',
        f'<text x="32" y="34" font-size="15" font-weight="700" fill="{INK}">'
        'Figure 2. Paired pooled error contrasts across all 16 holdout trajectory-windows</text>',
        f'<text x="32" y="52" font-size="11" fill="{MUTED}">'
        'Teal circles: B − A (output cleanup) · Ochre/crimson circles: C − B (feedback) · Diamonds: block median · Shaded band: ±0.001 practical bar</text>',
        f'<rect x="{x0}" y="{top_y}" width="{pw}" height="{bot_y - top_y}" fill="#FFFFFF" stroke="{CARD_BORDER}" stroke-width="1"/>',
    ]

    # Practical bar band [-0.001, +0.001]
    bx1, bx2 = sx(-0.001), sx(0.001)
    parts.append(f'<rect x="{bx1:.1f}" y="{top_y}" width="{bx2 - bx1:.1f}" height="{bot_y - top_y}" fill="{CARD_FILL}"/>')

    # Grid ticks
    step_tick = 0.002 if span <= 0.015 else 0.005
    t_start = math.ceil(xmin / step_tick) * step_tick
    tv = t_start
    while tv <= xmax + 1e-12:
        xx = sx(tv)
        parts.append(f'<line x1="{xx:.1f}" y1="{top_y}" x2="{xx:.1f}" y2="{bot_y}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{bot_y + 17}" text-anchor="middle" font-size="9.5" fill="{MUTED}">{tv:+.3f}</text>')
        tv += step_tick

    # Zero line
    xx0 = sx(0.0)
    parts.append(f'<line x1="{xx0:.1f}" y1="{top_y}" x2="{xx0:.1f}" y2="{bot_y}" stroke="{INK}" stroke-width="1.3" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{x0 + pw / 2:.1f}" y="{bot_y + 38}" text-anchor="middle" font-size="10.5" font-weight="600" fill="{BODY}">Pooled relative L2 error difference (negative = lower error)</text>')

    row_centers = [top_y + (i + 0.5) * ((bot_y - top_y) / 4.0) for i in range(4)]
    for i, (sp, win, label) in enumerate(BLOCK_ORDER):
        yc = row_centers[i]
        blk = blocks[f"{sp}__{win}"]
        if i % 2 == 1:
            parts.append(f'<rect x="{x0}" y="{yc - 30:.1f}" width="{pw}" height="60" fill="#F8FAFB" opacity="0.5"/>')
        sub_lbl = "Primary (decision rule)" if win == "primary_5_24" else "Secondary (descriptive)"
        parts.append(f'<text x="{x0 - 12}" y="{yc - 4:.1f}" text-anchor="end" font-size="10.2" font-weight="700" fill="{INK}">{_xml_esc(label)}</text>')
        parts.append(f'<text x="{x0 - 12}" y="{yc + 11:.1f}" text-anchor="end" font-size="9" fill="{MUTED}">{sub_lbl}</text>')

        y_ba, y_cb = yc - 10, yc + 10
        for r in blk["rows"]:
            if r["B_minus_A"] is not None:
                parts.append(f'<circle cx="{sx(r["B_minus_A"]):.1f}" cy="{y_ba:.1f}" r="4.0" fill="{TEAL}" opacity="0.72"/>')
            if r["C_minus_B"] is not None:
                parts.append(f'<circle cx="{sx(r["C_minus_B"]):.1f}" cy="{y_cb:.1f}" r="4.0" fill="{CRIMSON}" opacity="0.72"/>')
        if blk["B_minus_A_median"] is not None:
            mx = sx(blk["B_minus_A_median"])
            parts.append(f'<polygon points="{mx:.1f},{y_ba - 6:.1f} {mx + 6:.1f},{y_ba:.1f} {mx:.1f},{y_ba + 6:.1f} {mx - 6:.1f},{y_ba:.1f}" fill="{TEAL}" stroke="#FFFFFF" stroke-width="1"/>')
        if blk["C_minus_B_median"] is not None:
            mx = sx(blk["C_minus_B_median"])
            parts.append(f'<polygon points="{mx:.1f},{y_cb - 6:.1f} {mx + 6:.1f},{y_cb:.1f} {mx:.1f},{y_cb + 6:.1f} {mx - 6:.1f},{y_cb:.1f}" fill="{OCHRE}" stroke="#FFFFFF" stroke-width="1"/>')

    # Legend top-right
    parts.append(f'<circle cx="720" cy="72" r="4" fill="{TEAL}"/><text x="729" y="76" font-size="9.5" fill="{BODY}">B − A (cleanup)</text>')
    parts.append(f'<circle cx="828" cy="72" r="4" fill="{CRIMSON}"/><text x="837" y="76" font-size="9.5" fill="{BODY}">C − B (feedback)</text>')
    parts.append("</svg>")
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _try_matplotlib_pngs(res: dict[str, object], out_dir: Path) -> list[Path]:
    """Emit crisp 300-DPI PNG figures if matplotlib is installed; otherwise skip cleanly."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except Exception:
        return []

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "axes.unicode_minus": True,
    })
    written: list[Path] = []
    step_data = res["step_data"]
    trajs_by_block = res["trajs_by_block"]
    blocks = res["blocks"]

    # Fig 1: Per-step C - B error separation (primary_5_24)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True, facecolor="white")
    fig.subplots_adjust(left=0.085, right=0.97, top=0.77, bottom=0.19, wspace=0.08)
    fig.text(0.05, 0.935, "Per-step error separation: Arm C minus Arm B (primary window, steps 1–20)",
             fontsize=12.5, fontweight="bold", color=INK, parse_math=False)
    fig.text(0.05, 0.875, "Thin lines: individual trajectories  ·  Bold line: split median  ·  Both arms identical at step 1 (0.000000)",
             fontsize=8.6, color=MUTED, parse_math=False)

    steps = list(range(1, 21))
    panel_meta = (
        ("same_re_holdout", "same_re_holdout (Re = 50k) · IC-distinct"),
        ("shifted_re_test", "shifted_re_test (Re = 100k) · overlaps fit ICs"),
    )
    for ax, (sp, title) in zip(axes, panel_meta):
        ax.axhline(0.0, color=INK, linestyle="--", linewidth=1.0, zorder=2)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        tids = sorted(trajs_by_block.get((sp, "primary_5_24"), set()))
        by_step: dict[int, list[float]] = {k: [] for k in steps}
        for idx, tid in enumerate(tids):
            col = TRAJ_COLORS[idx % len(TRAJ_COLORS)]
            vals = [
                step_data[(sp, "primary_5_24", tid, "C", k)]["rel_l2"]
                - step_data[(sp, "primary_5_24", tid, "B", k)]["rel_l2"]
                for k in steps
            ]
            for k, v in zip(steps, vals):
                by_step[k].append(v)
            ax.plot(steps, vals, color=col, linewidth=1.45, alpha=0.85, label=f"traj {tid}", zorder=3)
        meds = [float(statistics.median(by_step[k])) for k in steps]
        ax.plot(steps, meds, color=INK, linewidth=2.5, label="Median", zorder=4)
        ax.scatter([1], [0.0], color=INK, s=26, zorder=5)
        ax.annotate("k=1: B = C (0)", xy=(1, 0.0), xytext=(1.35, 0.0046),
                    va="center", ha="left", fontsize=7.5, fontweight="bold", color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.8, alpha=0.65),
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=CARD_BORDER, lw=0.7),
                    zorder=6)
        ax.set_title(title, fontsize=9.8, fontweight="bold", color=INK, pad=8)
        ax.set_xlabel("Forecast step k", fontsize=9.0, color=BODY, fontweight="bold")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlim(0.6, 20.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(CARD_BORDER)
        ax.spines["bottom"].set_color("#94A3B8")
        ax.tick_params(labelsize=8.3, colors=MUTED)
        ax.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", edgecolor=CARD_BORDER, ncol=2)

    axes[0].set_ylabel("rel_l2(C, k) − rel_l2(B, k)", fontsize=9.0, color=BODY, fontweight="bold")
    p1 = out_dir / "fig1_per_step_separation.png"
    fig.savefig(p1, dpi=240, facecolor="white")
    plt.close(fig)
    written.append(p1)

    # Fig 2: Paired contrasts B - A and C - B across all 4 (split, window) blocks
    fig, ax = plt.subplots(figsize=(10.5, 4.3), facecolor="white")
    fig.subplots_adjust(left=0.30, right=0.96, top=0.76, bottom=0.17)
    fig.text(0.05, 0.935, "Paired pooled error contrasts across all 16 holdout trajectory-windows",
             fontsize=12.5, fontweight="bold", color=INK, parse_math=False)
    fig.text(0.05, 0.875, "Negative = lower error  ·  Shaded band = ±0.001 locked practical decision bar (primary windows only)",
             fontsize=8.6, color=MUTED, parse_math=False)

    ax.axvspan(-0.001, 0.001, color=CARD_FILL, zorder=0, label="±0.001 bar")
    ax.axvline(0.0, color=INK, linestyle="--", linewidth=1.1, zorder=1)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)

    y_positions = [3, 2, 1, 0]
    y_labels = []
    for y, (sp, win, lbl) in zip(y_positions, BLOCK_ORDER):
        blk = blocks[f"{sp}__{win}"]
        tag = "primary (rule)" if win == "primary_5_24" else "secondary (desc.)"
        y_labels.append(f"{sp}\n{win} [{tag}]")
        ba_vals = [r["B_minus_A"] for r in blk["rows"] if r["B_minus_A"] is not None]
        cb_vals = [r["C_minus_B"] for r in blk["rows"] if r["C_minus_B"] is not None]
        ax.scatter(ba_vals, [y + 0.14] * len(ba_vals), color=TEAL, alpha=0.75, s=34, zorder=3)
        ax.scatter(cb_vals, [y - 0.14] * len(cb_vals), color=CRIMSON, alpha=0.75, s=34, zorder=3)
        if blk["B_minus_A_median"] is not None:
            ax.scatter([blk["B_minus_A_median"]], [y + 0.14], color=TEAL, marker="D", s=62,
                       edgecolor="white", linewidth=0.9, zorder=4)
        if blk["C_minus_B_median"] is not None:
            ax.scatter([blk["C_minus_B_median"]], [y - 0.14], color=OCHRE, marker="D", s=62,
                       edgecolor="white", linewidth=0.9, zorder=4)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=8.3, color=INK, fontweight="bold")
    ax.set_xlabel("Pooled relative L2 error difference", fontsize=9.2, color=BODY, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(CARD_BORDER)
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(axis="x", labelsize=8.3, colors=MUTED)
    ax.tick_params(axis="y", length=0, pad=8)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TEAL, markersize=6, label="B − A (traj)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=TEAL, markeredgecolor="white", markersize=7, label="B − A (median)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CRIMSON, markersize=6, label="C − B (traj)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=OCHRE, markeredgecolor="white", markersize=7, label="C − B (median)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.13),
              ncol=4, frameon=False, fontsize=8.0, columnspacing=1.5)

    p2 = out_dir / "fig2_paired_contrasts.png"
    fig.savefig(p2, dpi=240, facecolor="white")
    plt.close(fig)
    written.append(p2)
    return written


def build_markdown_report(res: dict[str, object]) -> str:
    blocks = res["blocks"]
    step_data = res["step_data"]
    lines = [
        "# CU-NO Experiment 0 — Saved-Output Replay & Defense Walkthrough",
        "",
        f"- **Source holdout dir:** `{res['holdout_dir']}`",
        f"- **Run ID / Mode:** `{res['run_id']}` / `{res['run_mode']}`",
        f"- **Checkpoint:** epoch `{res['ckpt_epoch']}`, SHA-256 `{res['ckpt_sha256']}`",
        f"- **Pre-test `drift_max`:** `{res['drift_max']:.17g}` (`10 × drift_max = {res['ten_x_drift_max']:.17g}`) — independent check vs `{res['pretest_json_path']}`: **`{'MATCHED' if res['pretest_independently_verified'] else 'FAILED'}`**",
        f"- **Keys verified:** `{res['n_summary_keys']}/48` summary keys, `{res['n_csv_rows']}/960` per-step CSV rows (exact key set for all arms at steps 1–20: **`{'PASS' if res['csv_exact_keyset_ok'] else 'FAIL'}`**)",
        f"- **Step-1 B/C identity:** `{res['step1_checks']}/16` checked, `max |rel_l2(C,1) − rel_l2(B,1)| = {res['step1_max_err_diff']:.3e}`, `max |bc_step_field_dist(1)| = {res['step1_max_field_dist']:.3e}`",
        f"- **Global signs (16 traj-windows):** `B − A < 0` in **`{res['ba_neg_count']}/{res['total_traj_windows']}`**, `C − B > 0` in **`{res['cb_pos_count']}/{res['total_traj_windows']}`** (`Re=100k`: `{res['ba_neg_100k']}/8` and `{res['cb_pos_100k']}/8`)",
        f"- **Persistence check:** Primary `{res['prim_all_beat_pers']}/{res['prim_total']}` all-three-arms beat persistence; Secondary misses: {'; '.join(res['sec_pers_misses']) if res['sec_pers_misses'] else 'none'}",
        f"- **Status:** **{'ALL REPLAY CHECKS PASSED' if res['passed'] else 'FAILED'}**",
        "",
        "## Reproduced Table 3 — Paired Summary by Holdout & Window",
        "",
        "| Split & Window | Comp (A/B/C) | Med B−A | Mean B−A | Med C−B | Mean C−B | Sign (C<B / C>B) | Verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for sp, win, lbl in BLOCK_ORDER:
        b = blocks[f"{sp}__{win}"]
        lines.append(
            f"| `{sp}` \\| `{win}` | {b['comp_A']}/{b['n_total']}, {b['comp_B']}/{b['n_total']}, {b['comp_C']}/{b['n_total']} | "
            f"`{_fmt_opt(b['B_minus_A_median'], '+.6f')}` | `{_fmt_opt(b['B_minus_A_mean'], '+.6f')}` | "
            f"`{_fmt_opt(b['C_minus_B_median'], '+.6f')}` | `{_fmt_opt(b['C_minus_B_mean'], '+.6f')}` | "
            f"{b['c_better']} / {b['c_worse']} | {b['verdict']} |"
        )

    lines += [
        "",
        "## Reproduced Table 4 — Per-Trajectory Results",
        "",
        "| Split & Window | Traj | IC Audit | Pers | Arm A | Arm B | Arm C | B−A | C−B | Step-20 (B/C) | Pooled BC_dist |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for sp, win, _ in BLOCK_ORDER:
        short_sp = "50k" if sp == "same_re_holdout" else "100k"
        for r in blocks[f"{sp}__{win}"]["rows"]:
            lines.append(
                f"| `{short_sp}` \\| `{win}` | {r['traj_idx']} | `{r['ic_overlap_label']}` | "
                f"{r['persistence_pooled']:.6f} | {_fmt_opt(r['E_A_pooled'])} | {_fmt_opt(r['E_B_pooled'])} | {_fmt_opt(r['E_C_pooled'])} | "
                f"{_fmt_opt(r['B_minus_A'], '+.6f')} | {_fmt_opt(r['C_minus_B'], '+.6f')} | "
                f"{_fmt_opt(r['E_B_endpoint'], '.4f')} / {_fmt_opt(r['E_C_endpoint'], '.4f')} | {_fmt_opt(r['BC_pooled_field_dist'])} |"
            )

    # End-to-end 1-claim walkthrough anchored on shifted_re_test | primary_5_24 | traj=0
    b_sh = blocks["shifted_re_test__primary_5_24"]
    r0 = next((r for r in b_sh["rows"] if r["traj_idx"] == 0), None)
    lines += [
        "",
        "## End-to-End 1-Claim Walkthrough (`shifted_re_test | primary_5_24`, anchored on `traj 0`)",
        "",
    ]
    if r0 is not None:
        med_cb = b_sh["C_minus_B_median"]
        ratio = abs(med_cb) / res["ten_x_drift_max"] if res["ten_x_drift_max"] > 0 else float("inf")
        lines += [
            f"1. **Starting-condition check:** `traj 0` label is `{r0['ic_overlap_label']}` (not unseen IC).",
            f"2. **Baseline vs. arms (`traj 0`):** `pers = {r0['persistence_pooled']:.6f}`, `A = {r0['E_A_pooled']:.6f}`, `B = {r0['E_B_pooled']:.6f}`, `C = {r0['E_C_pooled']:.6f}`.",
            f"3. **Telescoping identity (`traj 0`):** `B − A = {r0['B_minus_A']:+.6f}` (cleanup), `C − B = {r0['C_minus_B']:+.6f}` (feedback), sum `C − A = {(r0['E_C_pooled'] - r0['E_A_pooled']):+.6f}`.",
            "4. **Per-step trace from `holdout_step_diagnostics.csv` (`traj 0`):**",
            "",
            "| Step `k` | `rel_l2(B)` | `rel_l2(C)` | `C − B` | `bc_step_field_dist` | `raw_rel_div(B)` | `raw_rel_div(C)` |",
            "|---|---|---|---|---|---|---|",
        ]
        for k in (1, 2, 5, 10, 15, 20):
            sb = step_data[("shifted_re_test", "primary_5_24", 0, "B", k)]
            sc = step_data[("shifted_re_test", "primary_5_24", 0, "C", k)]
            lines.append(
                f"| {k} | {sb['rel_l2']:.6f} | {sc['rel_l2']:.6f} | {sc['rel_l2'] - sb['rel_l2']:+.6f} | "
                f"{sc['bc_step_field_dist']:.6f} | {sb['raw_rel_div']:.3e} | {sc['raw_rel_div']:.3e} |"
            )
        lines += [
            "",
            f"5. **Split decision rule (`shifted_re_test | primary_5_24`):** `4/4` positive (`C > B`), signed median `C − B = {med_cb:+.6f}` vs. practical bar `0.001` and **`{ratio:,.0f}×`** above `10 × drift_max` (`{res['ten_x_drift_max']:.3e}`).",
            "6. **What this does NOT show:** It does **not** establish unseen-IC generalization or isolate Reynolds number alone (all four `Re=100k` tuples overlap `fit`). It does **not** test or contradict PCM-NO.",
        ]
    lines.append("")
    return "\n".join(lines)


def _write_synthetic_holdout(
    tmp_dir: Path,
    corrupt_step1: bool = False,
    corrupt_step_id: bool = False,
    corrupt_pretest_drift: bool = False,
) -> tuple[Path, Path]:
    """Create a realistic synthetic Experiment 0 receipt set purely for --self-test."""
    drift_max = 6.5176040432712856e-09
    ckpt_sha = "0" * 64
    specs = {
        ("same_re_holdout", "primary_5_24"): [
            (29, "distinct_from_fit_and_tune", 0.382542, 0.074595, 0.074324, 0.071351, 0.1020, 0.1010, 0.016754),
            (17, "distinct_from_fit_and_tune", 0.026798, 0.014392, 0.014389, 0.014498, 0.0233, 0.0236, 0.001293),
            (20, "distinct_from_fit_and_tune", 0.060672, 0.005406, 0.005399, 0.007453, 0.0093, 0.0129, 0.002986),
            (5, "distinct_from_fit_and_tune", 0.136540, 0.013344, 0.013335, 0.014457, 0.0193, 0.0210, 0.004013),
        ],
        ("shifted_re_test", "primary_5_24"): [
            (0, "overlaps_fit", 0.049995, 0.008070, 0.008057, 0.012333, 0.0125, 0.0295, 0.008389),
            (1, "overlaps_fit", 0.294989, 0.012461, 0.012191, 0.013883, 0.0210, 0.0253, 0.006580),
            (2, "overlaps_fit", 0.278837, 0.007266, 0.007212, 0.007709, 0.0122, 0.0150, 0.003931),
            (3, "overlaps_fit", 0.341707, 0.018412, 0.018145, 0.020757, 0.0265, 0.0335, 0.006991),
        ],
        ("same_re_holdout", "secondary_65_84"): [
            (29, "distinct_from_fit_and_tune", 0.022794, 0.060614, 0.060467, 0.068810, 0.1012, 0.1200, 0.016076),
            (17, "distinct_from_fit_and_tune", 0.002717, 0.014803, 0.014802, 0.014984, 0.0239, 0.0242, 0.001276),
            (20, "distinct_from_fit_and_tune", 0.026040, 0.004330, 0.004324, 0.005284, 0.0076, 0.0098, 0.002573),
            (5, "distinct_from_fit_and_tune", 0.007356, 0.003700, 0.003699, 0.003732, 0.0049, 0.0050, 0.000338),
        ],
        ("shifted_re_test", "secondary_65_84"): [
            (0, "overlaps_fit", 0.048799, 0.008323, 0.008315, 0.008917, 0.0134, 0.0154, 0.003680),
            (1, "overlaps_fit", 0.055722, 0.044899, 0.043881, 0.058322, 0.0950, 0.1315, 0.044538),
            (2, "overlaps_fit", 0.069037, 0.014029, 0.014009, 0.019001, 0.0211, 0.0440, 0.012148),
            (3, "overlaps_fit", 0.196843, 0.055471, 0.055279, 0.064535, 0.0741, 0.1132, 0.034113),
        ],
    }

    blocks = {}
    csv_rows = []
    for sp, win, _ in BLOCK_ORDER:
        entries = specs[(sp, win)]
        rows = []
        cb_pairs = []
        ba_pairs = []
        for tid, ic_lbl, pers, ea, eb, ec, e20b, e20c, bcd in entries:
            ba = eb - ea
            cb = ec - eb
            ba_pairs.append(ba)
            cb_pairs.append(cb)
            rows.append({
                "traj_idx": tid,
                "ic_overlap_label": ic_lbl,
                "persistence_pooled": pers,
                "completed_A": True,
                "completed_B": True,
                "completed_C": True,
                "E_A_pooled": ea,
                "E_B_pooled": eb,
                "E_C_pooled": ec,
                "E_B_endpoint": e20b,
                "E_C_endpoint": e20c,
                "B_minus_A": ba,
                "C_minus_B": cb,
                "BC_pooled_field_dist": bcd,
            })
            # Synthetic smooth per-step shapes matching step-1 B==C and endpoints
            for k in range(1, 21):
                frac = ((k - 1) / 19.0) ** 1.6
                base_b = 0.002 + (e20b - 0.002) * frac
                delta_cb = (e20c - e20b) * frac
                base_c = base_b + delta_cb
                dist_k = bcd * frac * 1.4
                if corrupt_step1 and sp == "shifted_re_test" and win == "primary_5_24" and tid == 0 and k == 1:
                    base_c += 1e-4
                    dist_k = 1e-4
                for arm_name, err_v, rdiv in (
                    ("A", base_b + 0.0001, 2.5e-3 + 1e-3 * k),
                    ("B", base_b, 2.5e-3 + 1e-3 * k),
                    ("C", base_c, 2.5e-3 + (3.8e-3 if sp == "shifted_re_test" else 1.1e-3) * k),
                ):
                    csv_rows.append({
                        "split": sp,
                        "window": win,
                        "trajectory": tid,
                        "arm": arm_name,
                        "step": (
                            21
                            if (corrupt_step_id and sp == "shifted_re_test" and win == "primary_5_24" and tid == 3 and arm_name == "C" and k == 20)
                            else k
                        ),
                        "rel_l2": err_v,
                        "rel_delta_proj": 3.5e-4,
                        "raw_rel_div": rdiv,
                        "raw_rms_div": rdiv * 0.5,
                        "fb_rel_div": rdiv if arm_name in ("A", "B") else 3e-6,
                        "fb_rms_div": rdiv * 0.5 if arm_name in ("A", "B") else 1.5e-6,
                        "scored_rel_div": rdiv if arm_name == "A" else 1e-14,
                        "scored_rms_div": rdiv * 0.5 if arm_name == "A" else 5e-15,
                        "ke_pred": 0.08,
                        "ke_ref": 0.08,
                        "bc_step_field_dist": "" if arm_name == "A" else dist_k,
                    })

        if win == "primary_5_24":
            verdict, v_reason = evaluate_primary_verdict(cb_pairs, 4, 4, drift_max)
        else:
            verdict = "DESCRIPTIVE_ONLY (secondary window)"
            v_reason = "descriptive"
        blocks[f"{sp}__{win}"] = {
            "split": sp,
            "window": win,
            "completion": {"A": 4, "B": 4, "C": 4, "total": 4},
            "B_minus_A_median": float(statistics.median(ba_pairs)),
            "B_minus_A_mean": float(sum(ba_pairs) / len(ba_pairs)),
            "C_minus_B_median": float(statistics.median(cb_pairs)),
            "C_minus_B_mean": float(sum(cb_pairs) / len(cb_pairs)),
            "C_vs_B_sign_counts": {
                "C_better_neg": sum(1 for d in cb_pairs if d < 0),
                "C_worse_pos": sum(1 for d in cb_pairs if d > 0),
                "tie": sum(1 for d in cb_pairs if d == 0),
            },
            "verdict": verdict,
            "verdict_reason": v_reason,
            "trajectories": rows,
        }

    summary = {
        "run_id": "SYNTHETIC-SELFTEST-ONLY",
        "run_mode": "SYNTHETIC_TEST",
        "checkpoint": {"best_epoch": 29, "checkpoint_sha256_verified": ckpt_sha},
        "pretest_drift_source": {
            "pretest_run_id": "SYNTHETIC-PRETEST-ONLY",
            "drift_max": drift_max,
            "ten_x_drift_max": 10.0 * drift_max,
        },
        "record_keys_verified": 48,
        "ic_overlap_audit": {},
        "blocks": blocks,
    }
    pretest_summary = {
        "run_id": "SYNTHETIC-PRETEST-ONLY",
        "verdict": "SYNTHETIC_TEST",
        "checkpoint": {"checkpoint_sha256_verified": ckpt_sha},
        "gate4_tune_drift": {
            "drift_max": drift_max * (1.01 if corrupt_pretest_drift else 1.0),
        },
    }
    tmp_dir.mkdir(parents=True, exist_ok=True)
    (tmp_dir / "holdout_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    pretest_path = tmp_dir / "pretest_summary.json"
    pretest_path.write_text(json.dumps(pretest_summary, indent=2) + "\n", encoding="utf-8")
    with (tmp_dir / "holdout_step_diagnostics.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    return tmp_dir, pretest_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay CU-NO Exp 0 receipts into tables, walkthrough, and figures.")
    parser.add_argument("--holdout-dir", type=Path, default=DEFAULT_HOLDOUT_DIR)
    parser.add_argument("--pretest-json", type=Path, default=DEFAULT_PRETEST_JSON)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--self-test", action="store_true", help="Run positive & negative checks on synthetic receipts.")
    args = parser.parse_args()

    if args.self_test:
        with tempfile.TemporaryDirectory() as td:
            good_dir, good_pt = _write_synthetic_holdout(Path(td) / "good")
            bad_s1_dir, bad_s1_pt = _write_synthetic_holdout(Path(td) / "bad_step1", corrupt_step1=True)
            bad_id_dir, bad_id_pt = _write_synthetic_holdout(Path(td) / "bad_step_id", corrupt_step_id=True)
            bad_dr_dir, bad_dr_pt = _write_synthetic_holdout(Path(td) / "bad_drift", corrupt_pretest_drift=True)

            res_good = load_and_verify(good_dir, pretest_json_path=good_pt)
            if not res_good["passed"]:
                print(f"[FAIL] Positive self-test failed unexpectedly: {res_good['failures']}", file=sys.stderr)
                return 1

            res_s1 = load_and_verify(bad_s1_dir, pretest_json_path=bad_s1_pt)
            if res_s1["passed"] or not any("STEP-1" in f for f in res_s1["failures"]):
                print(f"[FAIL] Negative self-test (step-1 B!=C) failed: {res_s1['failures']}", file=sys.stderr)
                return 1

            res_id = load_and_verify(bad_id_dir, pretest_json_path=bad_id_pt)
            if res_id["passed"] or not any("EXACT CSV KEY-SET MISMATCH" in f for f in res_id["failures"]):
                print(f"[FAIL] Negative self-test (bad step ID keeping 960 rows) failed: {res_id['failures']}", file=sys.stderr)
                return 1

            res_dr = load_and_verify(bad_dr_dir, pretest_json_path=bad_dr_pt)
            if res_dr["passed"] or not any("PRETEST DRIFT MISMATCH" in f for f in res_dr["failures"]):
                print(f"[FAIL] Negative self-test (mismatched pretest drift_max) failed: {res_dr['failures']}", file=sys.stderr)
                return 1

            args.out_dir.mkdir(parents=True, exist_ok=True)
            report = build_markdown_report(res_good)
            (args.out_dir / "SELFTEST_REPLAY_REPORT.md").write_text(report, encoding="utf-8")
            _svg_fig1(res_good, args.out_dir / "fig1_per_step_separation.svg")
            _svg_fig2(res_good, args.out_dir / "fig2_paired_contrasts.svg")
            pngs = _try_matplotlib_pngs(res_good, args.out_dir)

            print("[PASS] Positive self-test (48 keys, exact 960 CSV keys, pretest drift match, 16/16 step-1 B==C)")
            print(f"[PASS] Negative self-test 1 caught corrupted step-1 B!=C ({len(res_s1['failures'])} failure(s))")
            print(f"[PASS] Negative self-test 2 caught bad step ID (step=21, 960 rows preserved; {len(res_id['failures'])} failure(s))")
            print(f"[PASS] Negative self-test 3 caught mismatched pretest drift_max ({len(res_dr['failures'])} failure(s))")
            print(f"Wrote synthetic self-test outputs -> {args.out_dir} (report: SELFTEST_REPLAY_REPORT.md)")
            print(f"SVG figures: fig1_per_step_separation.svg, fig2_paired_contrasts.svg")
            print(f"PNG figures: {[p.name for p in pngs] if pngs else 'skipped (matplotlib not installed)'}")
            return 0

    res = load_and_verify(args.holdout_dir, pretest_json_path=args.pretest_json)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = build_markdown_report(res)
    report_path = args.out_dir / "REPLAY_REPORT.md"
    report_path.write_text(report, encoding="utf-8")
    print(report)

    if not res["passed"]:
        print("[FAIL] Replay integrity checks FAILED:", file=sys.stderr)
        for msg in res["failures"]:
            print(f"  - {msg}", file=sys.stderr)
        return 1

    _svg_fig1(res, args.out_dir / "fig1_per_step_separation.svg")
    _svg_fig2(res, args.out_dir / "fig2_paired_contrasts.svg")
    pngs = _try_matplotlib_pngs(res, args.out_dir)
    print(f"Saved report -> {report_path}")
    print(f"Saved SVGs   -> {args.out_dir / 'fig1_per_step_separation.svg'}, {args.out_dir / 'fig2_paired_contrasts.svg'}")
    print(f"Saved PNGs   -> {[str(p) for p in pngs] if pngs else 'skipped (matplotlib not installed)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
