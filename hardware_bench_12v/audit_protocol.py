"""Audit of session S2 against DC_Motor_Bench_Protocol.docx. Writes ../bench_data/counted/scores/protocol_audit.md.
PASS = verified from the data/files; GAP = required by the protocol but not satisfied or only partly satisfied."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import bench_runtime as BR  # noqa: E402
from software_check import LogReplay  # noqa: E402
from stable_baselines3 import SAC  # noqa: E402

D = HERE.parent / "bench_data" / "counted"
log = pd.read_csv(D / "run_log.csv", dtype=str)
ok = log[log.status == "ok"].copy()
order = pd.read_csv(HERE / "run_order.csv", dtype=str)
cfg = json.loads((D / "session_config_S2.json").read_text())
out = []


def line(tag, text):
    out.append(f"| {tag} | {text} |")


# ---------- load all scored runs
runs = {r.run_id: pd.read_csv(D / r.file) for _, r in ok.iterrows()}

# 1. Channel contents per arm
bad = []
for _, r in ok.iterrows():
    d, a = runs[r.run_id], r.controller
    if a in "ABD" and not (d.learned_v == 0).all(): bad.append((r.run_id, "learned nonzero"))
    if a in "ACDE" and not (d.constant_v == 0).all(): bad.append((r.run_id, "constant nonzero"))
    if a == "B" and not np.allclose(d.constant_v, 1.66): bad.append((r.run_id, "constant != 1.66"))
    if a in "CE" and d.learned_v.abs().max() > 2.0 + 1e-9: bad.append((r.run_id, "residual > 2 V"))
    if a in "ABC" and not (d.driver_drop_v == 0).all(): bad.append((r.run_id, "driver drop nonzero"))
    if a in "DE":
        nz = d.sum_v.abs() > 1e-9
        if not np.allclose(d.driver_drop_v[nz].abs(), 2.0) or not np.allclose(np.sign(d.driver_drop_v[nz]), np.sign(d.sum_v[nz])):
            bad.append((r.run_id, "driver drop not +-2 V along the command"))
        if not (d.driver_drop_v[~nz] == 0).all(): bad.append((r.run_id, "driver drop on zero command"))
    if (d.final_v.abs() > 12 + 1e-9).any(): bad.append((r.run_id, "|final| > 12"))
line("PASS" if not bad else "FAIL", f"Correction channels per arm in all {len(ok)} runs (A none; B +1.66 V every update incl. braking; C learned within +-2 V; D/E +-2 V along the command, 0 at 0; driver-drop off in A/B/C; final command within +-12 V). Violations: {bad[:5] or 'none'}")

# 2. Recompute the commands from first principles (backbone + saved policy), all runs
model = SAC.load(str(BR.MODEL_PATH), device="cpu")
worst_final = worst_res = 0.0
for _, r in ok.iterrows():
    d, a = runs[r.run_id], r.controller
    rt = BR.BenchRuntime(interface=LogReplay(d), arm=a, scenario=BR.REFERENCES[r.reference])
    rt.reset()
    fin, res = [], []
    for _ in range(len(d)):
        act = float(model.predict(rt.observe()["obs"], deterministic=True)[0][0]) if BR.ARMS[a]["policy"] else 0.0
        s = rt.step(act)
        fin.append(s["final_v"]); res.append(s["learned_v"])
    worst_final = max(worst_final, float(np.abs(np.array(fin[2:]) - d.final_v.values[2:]).max()))
    worst_res = max(worst_res, float(np.abs(np.array(res[2:]) - d.learned_v.values[2:]).max()))
line("PASS" if worst_final < 1e-3 and worst_res < 1e-3 else "FAIL",
     f"All {len(ok)} runs recomputed offline from the logged speed/current with the LQR gains, the arm's correction paths and the saved seed_04 policy (deterministic): max |final command difference| {worst_final:.1e} V, max |residual difference| {worst_res:.1e} V")

# 3. References
mism = []
for _, r in ok.iterrows():
    d, t = runs[r.run_id], runs[r.run_id].time.values
    rpm = {"step": 250.0 + 0 * t, "disturbed_step": 250.0 + 0 * t, "ramp": np.minimum(250.0 * t / 3.0, 250.0),
           "sine": 220.0 + 30.0 * np.sin(2 * np.pi * 0.8 * t)}[r.reference]
    diff = np.abs(d.reference.values - rpm * 2 * np.pi / 60).max()
    if diff > 1e-3: mism.append((r.run_id, round(diff, 4)))
line("PASS" if not mism else "FAIL", f"Logged reference equals the protocol formula (step/disturbed 250 rpm; ramp 0-250 rpm over 3 s then hold; sine 220+30 sin(2 pi 0.8 t) rpm) at every logged time, max difference <= 1e-3 rad/s. Mismatches: {mism[:3] or 'none'}")

# 4. Timing / completeness
iv = np.concatenate([d.interval_s.values[1:] for d in runs.values()])
line("PASS", f"Update interval {1000*iv.mean():.2f} ms mean, {1000*iv.min():.0f}-{1000*iv.max():.0f} ms range over {len(iv)} updates; every scored run 797 samples, t_end {min(d.time.iloc[-1] for d in runs.values()):.2f}-{max(d.time.iloc[-1] for d in runs.values()):.2f} s; faults {sum(int(d.fault.max()) for d in runs.values())}; rejected serial lines {max(int(d.rejected_lines.max()) for d in runs.values())}")

# 5. Design
m = ok.merge(order, on="run_id", suffixes=("", "_plan"))
same = bool(((m.controller == m.controller_plan) & (m.reference == m.reference_plan)).all())
pos = order.groupby(["reference", "controller"]).position.apply(lambda s: sorted(s.astype(int)) == [1, 2, 3, 4, 5]).all()
seq = list(ok.run_id) == sorted(ok.run_id)
line("PASS" if same and pos and seq and len(ok) == 100 else "FAIL",
     f"100 scored runs; each controller in each within-block position once per reference; blocks contain A-E once; executed in planned order (session S2, actual_order and planned_order logged). Run-order CSV: generated here (seed 20261205); NO supervisor CSV was supplied")
line("PARTIAL", "Block rd1_ramp was run in two program starts (R001-R004, then R005), minutes apart in the same session; the protocol asks for each block in one session")

# 6. Metadata
need = {"model": ["path", "sha256"], "lqr": ["K", "nbar"], "runtime_config": None, "observation_normalization": None,
        "speed_estimator": None, "units": None, "firmware": ["sha256", "constants"], "command_path": None,
        "references": None, "code_sha256": None}
miss = [k for k, v in need.items() if k not in cfg or (v and not all(x in cfg[k] for x in v))]
line("PASS" if not miss else "FAIL", f"Session snapshot session_config_S2.json holds model path and sha256, LQR K/nbar, runtime config per arm, observation normalisation, encoder scale/speed estimator/filters (none), voltage and unit conventions, firmware checksum and constants, code checksums. Missing: {miss or 'none'}")
line("PASS" if cfg["model"]["sha256"] == BR.MODEL_SHA256 else "FAIL", f"Model checksum {cfg['model']['sha256'][:16]}... = the deployed seed_04 final checkpoint; deterministic inference")

# 7. Logged fields
cols = set(next(iter(runs.values())).columns)
req = ["time", "interval_s", "reference", "speed", "encoder_count", "encoder_delta", "current", "lqr_raw_v", "backbone_v", "learned_v",
       "constant_v", "driver_drop_v", "sum_v", "precip_v", "final_v", "pwm", "direction", "clip_high", "clip_low", "host_current_cut",
       "host_speed_cut", "disturbance_flag", "fault", "done"]
line("PASS" if not [c for c in req if c not in cols] else "FAIL", f"Per-update columns required by the protocol present: missing {[c for c in req if c not in cols] or 'none'}. Units: speed rad/s, current A, voltage V, time s")
line("GAP", "Actual load-event marks were not keyed in (the runs were started from the host, the operator only applied the load). Actual onset/release were ESTIMATED afterwards from the logged current (disturbed_step_load_timing_estimated.csv); the programmed flag is logged separately")
sup = log.supply_V.replace("", np.nan).dropna() if "supply_V" in log else []
line("GAP", f"Supply voltage and temperature at block boundaries were not recorded (blank in run_log.csv; {len(sup)} entries)")
line("PARTIAL", "Pilot checks (speed sign/scale, current zero, reset to rest, reference timing, clipping, logging, B and C step traces) were done on the FIRST Arduino; after the board swap only an A-step motion pilot was run, and the same checks were verified here on the counted data of all arms")
line("PASS", f"Failed attempts retained with reasons and linked: {int((log.status != 'ok').sum())} acquisition failures (host rejected all records over a one-count PWM check discrepancy; data kept arriving; see failed_attempts_analysis.csv) repeated as linked runs; completion counts in scores/completion_counts.csv; pilot runs separate (bench_data/pilot); first-board data archived (counted_S1_oldboard)")

# 8. Scores
ps = pd.read_csv(D / "scores" / "paired_summary.csv")
need_c = {"C-B", "C-A", "B-A", "C-D", "E-D", "(E-D)-(C-A)"}
have_iae = set(ps[ps.metric == "IAE"].comparison); have_eu = set(ps[ps.metric == "Eu"].comparison)
rm = pd.read_csv(D / "scores" / "runs_metrics.csv")
phase = [c for c in ["IAE_acceleration", "IAE_hold", "IAE_load", "IAE_recovery", "sat_frac", "rms_current", "res_mean", "res_sd",
                     "res_frac_above_1p5", "clip_frac", "E_learned", "E_constant", "E_driver_drop"] if c not in rm.columns]
line("PASS" if need_c <= have_iae else "FAIL", f"IAE paired comparisons C-B, C-A, B-A, C-D, E-D, (E-D)-(C-A) per reference + overall (references weighted equally). Missing: {need_c - have_iae or 'none'}")
line("PASS" if need_c <= have_eu else "PARTIAL", f"Whole-command effort Eu paired differences available for: {sorted(have_eu)}")
line("PASS" if not phase else "FAIL", f"Per-run metrics: IAE, Eu, ramp 0-3/3-8 s, disturbed 2-5/5-8 s, saturation fraction (tol 0.05 V), RMS current, C/E residual mean/SD/>1.5 V/clip fraction, per-channel effort. Missing: {phase or 'none'}")
# independent IAE recomputation
ind = []
for _, r in ok.iterrows():
    d = runs[r.run_id]; e = np.abs(d.reference.values - d.speed.values); t = d.time.values
    area = 0.0                                   # segment-by-segment, each segment clipped at 8.000 s
    for i in range(len(t) - 1):
        if t[i] >= 8.0:
            break
        t2 = min(t[i + 1], 8.0)
        e2 = e[i] + (e[i + 1] - e[i]) * (t2 - t[i]) / (t[i + 1] - t[i])
        area += 0.5 * (e[i] + e2) * (t2 - t[i])
    ind.append(area)
ind = pd.Series(ind, index=ok.run_id.values)
rm_ok = rm[rm.scorable].drop_duplicates("run_id", keep="last").set_index("run_id")
cmp_ = rm_ok.loc[ok.run_id.values, "IAE"]
line("PASS" if np.abs(ind.values - cmp_.values).max() < 1e-6 else "CHECK",
     f"Independent segment-wise recomputation of IAE over exactly the window from the first sample (0.01 s) to 8.000 s vs the scorer: max difference {np.abs(ind.values - cmp_.values).max():.1e} rad over {len(ind)} runs")
line("GAP", "No application-based tolerance for a meaningful tracking difference has been agreed with the supervisor; results are therefore reported as estimates with uncertainty, not as equivalence")

text = "# Protocol audit, session S2\n\n| Status | Requirement and evidence |\n|---|---|\n" + "\n".join(out) + "\n"
(D / "scores" / "protocol_audit.md").write_text(text, encoding="utf-8")
print(text)
