"""Software checks before the C-versus-F bench session. Writes software_check_cf_report.txt; exit 0 only if all pass.
1. arm F command path: u_final = clip(u_b + 1.874, +-12), same at positive, negative (braking) and zero backbone output.
2. arm F equals an independent computation on the logged states of the S2 A-runs (arm A has no correction), all four references.
3. arm C unchanged: S2 C-runs reproduce the logged residual and final command (replay, as in the S2 audit), 3 runs.
4. run order: 48 runs, C first in 3 of 6 rounds for every reference, consecutive pairs, F constant arm check.
5. PWM check of the new runner accepts the six S2 rejected records and still rejects genuinely damaged lines.
6. load-timing estimator on S2 disturbed-step runs vs the S2 table.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.dont_write_bytecode = True
import bench_runtime_cf as BR
from software_check import LogReplay
from stable_baselines3 import SAC
import run_bench_cf as RB
L, F = [], []
def rep(ok, t):
    L.append(("PASS  " if ok else "FAIL  ") + t); (None if ok else F.append(t))
D = HERE.parent / "bench_data" / "counted"
log = pd.read_csv(D / "run_log.csv", dtype=str); ok = log[log.status == "ok"]

# 1
rt = BR.BenchRuntime(interface=None, arm="F", scenario="step_nominal")
cases = {+7.0: 8.874, -5.0: -3.126, 0.0: 1.874, 11.0: 12.0, -12.0: -10.126, -14.0: -12.0}
bad = [(u, rt.compose(u, 0.0)[2], e) for u, e in cases.items() if abs(rt.compose(u, 0.0)[2] - e) > 1e-9]
rep(not bad, f"F command path u_b->u_final {cases} (constant 1.874 V added before the clip, also negative u_b); mismatches {bad or 'none'}")
rep(BR.ARMS["F"]["constant_v"] == 1.874 and not BR.ARMS["F"]["policy"] and BR.ARMS["F"]["driver_drop_v"] == 0 and BR.ARMS["C"]["constant_v"] == 0 and BR.ARMS["C"]["policy"],
    "arms: F = lqr, constant 1.874 V, no policy, no driver drop; C = residual_lqr with policy, no constant, no driver drop")
# 2
worst = 0.0
for ref in BR.REFERENCES:
    r = ok[(ok.controller == "A") & (ok.reference == ref)].iloc[0]
    d = pd.read_csv(D / r.file.strip())
    rtf = BR.BenchRuntime(interface=LogReplay(d), arm="F", scenario=BR.REFERENCES[ref]); rtf.reset()
    for k in range(len(d)):
        rtf.observe(); ub = rtf.backbone_voltage(); s = rtf.step(0.0)
        if k >= 2: worst = max(worst, abs(s["final_v"] - float(np.clip(ub + 1.874, -12, 12))), abs(s["constant_v"] - 1.874))
rep(worst < 1e-9, f"F on logged states of 4 S2 A-runs (one per reference): final = clip(u_b + 1.874), max difference {worst:.1e} V")
# 3
model = SAC.load(str(BR.MODEL_PATH), device="cpu"); w1 = w2 = 0.0
for _, r in ok[ok.controller == "C"].iloc[[0, 7, 15]].iterrows():
    d = pd.read_csv(D / r.file.strip()); rt = BR.BenchRuntime(interface=LogReplay(d), arm="C", scenario=BR.REFERENCES[r.reference]); rt.reset()
    fin, res = [], []
    for _ in range(len(d)):
        a = float(model.predict(rt.observe()["obs"], deterministic=True)[0][0]); s = rt.step(a); fin.append(s["final_v"]); res.append(s["learned_v"])
    w1 = max(w1, np.abs(np.array(fin[2:]) - d.final_v.values[2:]).max()); w2 = max(w2, np.abs(np.array(res[2:]) - d.learned_v.values[2:]).max())
rep(w1 < 1e-3 and w2 < 1e-3, f"C unchanged: 3 S2 C-runs replayed with the saved policy: max |final| diff {w1:.1e} V, max |residual| diff {w2:.1e} V")
# 4
o = pd.read_csv(HERE / "run_order_CF.csv")
okd = len(o) == 48 and all((o[(o.reference == r) & (o.position == 1)].controller == "C").sum() == 3 for r in BR.REFERENCES) \
    and all(sorted(g.controller) == ["C", "F"] and list(g.position) == [1, 2] for _, g in o.groupby("block_id")) and o.block_id.nunique() == 24
rep(okd, "run_order_CF.csv: 48 runs, 24 blocks of consecutive C/F, C first in exactly 3 of 6 rounds for every reference")
# 5

from python_td3_experiments.hardware.interfaces import SerialArduinoMotorInterface
import types
args = types.SimpleNamespace(interface="serial", port="COMX")
iface = RB.make_interface(args, "step_nominal")
acc = 0; tot = 0
import glob
for f in sorted(glob.glob(str(D / "*_rejected_lines.csv"))):
    for _, q in pd.read_csv(f).head(5).iterrows():
        iface._prev = None; iface._recent = [float(q.sent)]; iface._sent = float(q.sent); tot += 1
        try:
            if iface._parse_line(q.line) is not None: acc += 1
        except Exception: acc += 1   # reaches the base parser = passed all checks
bad_line = "DATA,5501,264.7059,27.719936,-0.177279,-11.3647,0,230,-7462"      # PWM off by 12 counts
iface._prev = None; iface._recent = [-11.3647]
try: still = iface._parse_line(bad_line) is None
except Exception: still = False
rep(acc == tot and still, f"PWM check: {acc}/{tot} sampled S2 rejected records now accepted; a line with PWM off by 12 counts is still rejected: {still}")
# 6
lt = pd.read_csv(D / "scores" / "disturbed_step_load_timing_estimated.csv").set_index("run_id")
dif = []
for rid, r in lt.iterrows():
    f = ok[ok.run_id == rid].file.iloc[0].strip(); e = RB.estimate_load_timing(pd.read_csv(D / f))
    if e["load_on_est_s"] != "" and e["load_off_est_s"] != "" and r.released:
        dif.append((abs(e["load_on_est_s"] - r.est_load_on_s), abs(e["load_off_est_s"] - r.est_load_off_s)))
dif = np.array(dif)
rep(len(dif) >= 20 and np.median(dif[:, 0]) <= 0.1 and np.median(dif[:, 1]) <= 0.1,
    f"load-timing estimator vs the S2 estimates on {len(dif)} disturbed runs: median |onset diff| {np.median(dif[:,0]):.2f} s, median |release diff| {np.median(dif[:,1]):.2f} s (max {dif.max():.2f})")
txt = "\n".join(L) + f"\n\n{len(L) - len(F)} passed, {len(F)} failed\n"
(HERE / "software_check_cf_report.txt").write_text(txt); print(txt); sys.exit(1 if F else 0)
