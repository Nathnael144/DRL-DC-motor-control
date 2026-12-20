"""Software / replay checks required before the bench pilot (protocol section 2, "Pilot checks").

1. Voltage paths: arms A-E at positive, negative, zero and near-limit backbone commands, including the
   protocol's worked examples (+7 V -> B 8.66 / D 9; -5 V -> B -3.34 / D -7) and the host safety cut.
2. Equivalence: for A, C, D, E the new BenchRuntime issues exactly the same commands and observations
   as the July 2026 RealMotorRuntime, on a simulated Arduino with identical inputs.
3. Replay: the July 2026 bench logs (Session 2 without, Session 3 with driver-drop compensation) are fed
   through BenchRuntime and the saved policy; the logged residual and final commands must be reproduced.
4. Configuration: model checksum, compensation enabled only in D/E, deployed observation scaling.
Writes software_check_report.txt next to this file. Exit code 0 only if every check passes.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import bench_runtime as BR  # noqa: E402
from sim_arduino import SimArduino  # noqa: E402
from python_td3_experiments.dc_motor_env import MotorParams  # noqa: E402
from python_td3_experiments.hardware.interfaces import BaseMotorInterface, MotorSample  # noqa: E402
from python_td3_experiments.hardware.real_motor_env import RealMotorRuntime  # noqa: E402
from python_td3_experiments.hardware import reference_profiles as RP  # noqa: E402
from run_bench import sha256  # noqa: E402

LINES, FAILS = [], []


def report(ok: bool, text: str):
    LINES.append(("PASS  " if ok else "FAIL  ") + text)
    if not ok:
        FAILS.append(text)


def expected(arm, ub, du):
    s = ub + (du if BR.ARMS[arm]["policy"] else 0.0) + BR.ARMS[arm]["constant_v"]
    if BR.ARMS[arm]["driver_drop_v"] and s != 0.0:
        s = np.sign(s) * (abs(s) + BR.ARMS[arm]["driver_drop_v"])
    return float(np.clip(s, -12, 12))


# ---------------------------------------------------------------- 1. voltage paths
def check_paths():
    LINES.append("\n[1] Voltage paths (backbone u_b, learned du) -> final command sent")
    rts = {a: BR.BenchRuntime(interface=None, arm=a, scenario="step_nominal") for a in BR.ARMS}
    hdr = f"{'u_b':>7} {'du':>5} | " + " ".join(f"{a:>7}" for a in BR.ARMS)
    LINES.append("      " + hdr)
    for ub in (7.0, -5.0, 0.0, 0.5, -0.5, 11.0, -11.0, 11.9, -11.9, 15.0, -15.0, 250.0, -250.0):
        for du in (0.0, 1.5, -2.0):
            out = []
            for a, rt in rts.items():
                got = rt.compose(ub, du if BR.ARMS[a]["policy"] else 0.0)[2]
                exp = expected(a, ub, du)
                if abs(got - exp) > 1e-12:
                    report(False, f"path {a} u_b={ub} du={du}: got {got} expected {exp}")
                out.append(got)
            LINES.append("      " + f"{ub:7.2f} {du:5.1f} | " + " ".join(f"{v:7.2f}" for v in out))
    ex = [("B", 7.0, 8.66), ("D", 7.0, 9.0), ("B", -5.0, -3.34), ("D", -5.0, -7.0)]
    for a, ub, want in ex:
        got = rts[a].compose(ub, 0.0)[2]
        report(abs(got - want) < 1e-9, f"protocol example: {a} with u_b={ub:+} V -> {got:+.2f} V (protocol {want:+.2f})")
    report(rts["D"].compose(0.0, 0.0)[2] == 0.0 and rts["E"].compose(0.0, 0.0)[2] == 0.0,
           "zero-command convention kept in D and E (0 V stays 0 V)")
    report(rts["B"].compose(-1.66, 0.0)[2] == 0.0 and rts["B"].compose(-5.0, 0)[2] < 0,
           "B adds +1.66 V during braking as well (-5 V -> -3.34 V)")
    # host safety: |i| >= 4 A or |w| >= 60 rad/s -> 0 V in every arm
    for a, rt in rts.items():
        rt.sample = MotorSample(time_s=0.0, speed_rad_s=10.0, current_a=4.2)
        c1 = rt.compose(9.0, 1.0)[2]
        rt.sample = MotorSample(time_s=0.0, speed_rad_s=61.0, current_a=0.5)
        c2 = rt.compose(9.0, 1.0)[2]
        rt.sample = None
        report(c1 == 0.0 and c2 == 0.0, f"host current (4 A) and speed (60 rad/s) cut -> 0 V in arm {a}")
    for a in BR.ARMS:
        report(rts[a].cfg.driver_drop_compensation_v == BR.ARMS[a]["driver_drop_v"]
               and rts[a]._apply_driver_drop_compensation.__func__ is RealMotorRuntime._apply_driver_drop_compensation,
               f"arm {a}: driver-drop = {BR.ARMS[a]['driver_drop_v']} V via the existing (Session 3) function")


# ---------------------------------------------------------------- 2. legacy equivalence
def check_equivalence(model):
    LINES.append("\n[2] New runtime vs July 2026 runtime, simulated Arduino, identical inputs")
    for arm in ("A", "C", "D", "E"):
        for scen in ("step_nominal", "step_load_disturbance", "ramp"):
            win = RP.disturbance_window("loaded", scen) if scen == "step_load_disturbance" else None
            legacy = RealMotorRuntime(interface=SimArduino(win, seed=7), cfg=BR.runtime_config(arm, scen))
            new = BR.BenchRuntime(interface=SimArduino(win, seed=7), arm=arm, scenario=scen)
            legacy.reset(); new.reset()
            d_cmd = d_obs = 0.0
            n = 0
            while True:
                o1, o2 = legacy.observe()["obs"], new.observe()["obs"]
                d_obs = max(d_obs, float(np.abs(o1 - o2).max()))
                a1 = a2 = 0.0
                if BR.ARMS[arm]["policy"]:
                    a1 = float(model.predict(o1, deterministic=True)[0][0])
                    a2 = float(model.predict(o2, deterministic=True)[0][0])
                r1, r2 = legacy.step(a1), new.step(a2)
                d_cmd = max(d_cmd, abs(r1["requested_voltage"] - r2["final_v"]))
                n += 1
                if r1["done"] or r2["done"]:
                    break
            report(d_cmd == 0.0 and d_obs == 0.0 and n >= 790,
                   f"arm {arm} {scen:22s}: {n} updates, max |command diff| {d_cmd:.1e} V, max |obs diff| {d_obs:.1e}")


# ---------------------------------------------------------------- 3. July log replay
class LogReplay(BaseMotorInterface):
    """Feeds a July 2026 log to the runtime as if it came from the Arduino."""

    def __init__(self, df):
        self.df, self.k, self.sent = df.reset_index(drop=True), -1, []

    def connect(self): pass
    def close(self): pass
    def emergency_stop(self): pass
    def reset_faults(self): pass

    def write_voltage(self, v):
        self.sent.append(v)

    def read_sample(self):
        if self.k < 0:
            self.k = 0
            return MotorSample(time_s=0.0, speed_rad_s=0.0, current_a=0.0, voltage_cmd_v=0.0)
        r = self.df.iloc[min(self.k, len(self.df) - 1)]
        self.k += 1
        return MotorSample(time_s=float(r.time), speed_rad_s=float(r.speed), current_a=float(r.current),
                           voltage_cmd_v=float(r.command_voltage))


def check_replay(model):
    LINES.append("\n[3] Replay of July 2026 bench logs through BenchRuntime (+ saved policy for C/E)")
    H = BR.REPO / "python_td3_experiments" / "outputs" / "hardware"
    sets = [("A", "final_controller_benchmark", "lqr"), ("C", "final_controller_benchmark", "residual_lqr"),
            ("D", "retry_benchmark_20260725", "lqr"), ("E", "retry_benchmark_20260725", "residual_lqr")]
    for arm, folder, mode in sets:
        files = sorted(glob.glob(str(H / folder / f"{mode}_loaded_*" / f"{mode}_loaded_*.csv")))
        worst_cmd = worst_res = 0.0
        for f in files:
            df = pd.read_csv(f)
            scen = Path(f).stem.split("_loaded_")[1]
            rt = BR.BenchRuntime(interface=LogReplay(df), arm=arm, scenario=scen)
            rt.reset()
            res, cmd = [], []
            for _ in range(len(df)):
                a = 0.0
                if BR.ARMS[arm]["policy"]:
                    a = float(model.predict(rt.observe()["obs"], deterministic=True)[0][0])
                r = rt.step(a)
                res.append(r["learned_v"]); cmd.append(r["final_v"])
            # first two updates depend on the unlogged initial sample; compare from the third on
            worst_res = max(worst_res, float(np.abs(np.array(res[2:]) - df.residual_voltage.values[2:]).max()))
            worst_cmd = max(worst_cmd, float(np.abs(np.array(cmd[2:]) - df.requested_voltage.values[2:]).max()))
        report(len(files) == 4 and worst_res < 1e-4 and worst_cmd < 1e-4,
               f"arm {arm} vs {folder} ({len(files)} logs): max |residual diff| {worst_res:.1e} V, "
               f"max |final command diff| {worst_cmd:.1e} V")


# ---------------------------------------------------------------- 4. configuration
def check_config():
    LINES.append("\n[4] Configuration")
    s = sha256(BR.MODEL_PATH)
    report(s == BR.MODEL_SHA256, f"model {BR.MODEL_PATH.name} sha256 {s[:16]}... matches the deployed seed_04 checkpoint")
    p = MotorParams()
    report((p.i_max, p.omega_max, p.v_max) == (8.0, 150.0, 24.0),
           "observation scaling = previously deployed runtime scaling (8 A, 150 rad/s, 24 V)")
    rt = BR.BenchRuntime(interface=None, arm="A", scenario="step_nominal")
    g = rt.lqr_gains()
    report(np.allclose(g["K"], [0.09942727, 7.85946452], atol=1e-7) and abs(g["nbar"] - 7.88815855) < 1e-7,
           f"LQR K = [{g['K'][0]:.8f}, {g['K'][1]:.8f}], nbar = {g['nbar']:.8f} (as in Sessions 1-3)")
    off = [a for a in BR.ARMS if BR.ARMS[a]["driver_drop_v"] == 0]
    report(off == ["A", "B", "C"], f"driver-drop compensation disabled in {off}, enabled in D and E")
    report(BR.ARMS["C"]["constant_v"] == 0 and BR.ARMS["E"]["constant_v"] == 0 and BR.ARMS["B"]["constant_v"] == 1.66,
           "constant +1.66 V only in B; learning only in C and E")
    for ref, scen in BR.REFERENCES.items():
        dur = RP.scenario_duration("loaded", scen)
        report(dur == 8.0, f"{ref}: duration {dur} s, r(0.5 s)={RP.reference_value('loaded', scen, 0.5) * 60 / (2 * np.pi):.1f} rpm, "
                           f"r(4 s)={RP.reference_value('loaded', scen, 4.0) * 60 / (2 * np.pi):.1f} rpm")
    report(RP.disturbance_window("loaded", "step_load_disturbance") == (2.0, 5.0), "programmed load window 2-5 s")


def main():
    from stable_baselines3 import SAC
    model = SAC.load(str(BR.MODEL_PATH), device="cpu")
    check_config()
    check_paths()
    check_equivalence(model)
    check_replay(model)
    LINES.append(f"\n{len(FAILS)} failure(s)")
    txt = "\n".join(LINES)
    (HERE / "software_check_report.txt").write_text(txt, encoding="utf-8")
    print(txt)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
