"""C-versus-F bench comparison (advisor request, December 2026) on the 12 V motor.

C = LQR + deployed seed_04 SAC correction; F = LQR + fixed +1.874 V (before clipping, also while braking).
48 counted runs from run_order_CF.csv (6 rounds x 4 references x C,F consecutive). Derived from run_bench.py
(session S2, SHA-256 prefix 7e2280d2824c), which is kept unchanged. Differences from that version:
  1. arm F added (bench_runtime_cf.py);
  2. PWM redundancy check tolerates +-1 count (S2 version rejected records whose command lay on a half-count
     boundary: the host rounded the PRINTED 4-decimal voltage, the firmware rounded the unrounded one);
  3. estimated load onset/release and irregularity flags are computed from the current after each disturbed run;
  4. output folders CF_counted / CF_pilot, default order file run_order_CF.csv;
  5. cue window records the actual load times when the operator holds SPACE; the controller letter is hidden there;
  6. --load-meter allowed in counted runs (operator request);
  7. drive guard: the session halts when the motor current at full reverse shows missing reverse drive or a sagging supply;
  8. sensor guard: before every run the current at rest must be steady zero, otherwise the session halts;
  9. counted runs need a measured supply voltage within --supply-min/--supply-max (default 7.6-8.5 V, two cells; 12 V session: 11.4-12.7 V, three cells) (logged in supply_V);
  10. every program start archives its own code (code_snapshots/), so no runner version can be lost.

Original docstring of run_bench.py follows.

Run the A-E bench protocol (DC_Motor_Bench_Protocol.docx) on the 12 V motor.

Counted trials (follows run_order.csv, resumes automatically):
    python run_bench.py --session S1 --operator NB
Pilot runs (stored separately, never scored with the counted trials):
    python run_bench.py --session P1 --pilot --arms A B C D E --refs step
Dry run with the simulated Arduino (synthetic data, separate folder):
    python run_bench.py --session SIM --interface sim --no-prompt --max-runs 5

Keys during a run: L = mark additional load ON / OFF (disturbed step), X = abort this run (motor stops).
Ctrl+C stops the motor and ends the session; completed runs are kept.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import platform
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import bench_runtime_cf as BR  # noqa: E402
from reverse_drive_history import one as drive_check  # noqa: E402
from python_td3_experiments.dc_motor_env import MotorParams  # noqa: E402
from python_td3_experiments.hardware import reference_profiles as RP  # noqa: E402

FIRMWARE = BR.REPO / "arduino" / "uno_host_runtime" / "uno_host_runtime.ino"
SCORED = {"ok", "fault"}          # outcomes that count; others are repeated as linked runs
LOG_FIELDS = ["run_id", "attempt", "linked_to", "session", "operator", "interface", "planned_order",
              "actual_order", "round", "block_id", "position", "reference", "controller", "start_time",
              "end_time", "status", "reason", "n_samples", "t_end_s", "supply_V", "temperature_C",
              "load_on_s", "load_off_s", "rest_wait_s", "file", "model_sha256", "load_on_est_s", "load_off_est_s", "load_flags"]


# ------------------------------------------------------------------ helpers
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Keys:
    """Non-blocking single-key reader (Windows console). Inactive elsewhere or with --no-prompt."""

    def __init__(self, active: bool):
        self.ok = False
        if active:
            try:
                import msvcrt  # noqa: F401
                self.ok = True
            except ImportError:
                print("note: keyboard marks unavailable on this platform")

    def poll(self):
        if not self.ok:
            return None
        import msvcrt
        if msvcrt.kbhit():
            return msvcrt.getwch().lower()
        return None

    def flush(self):
        if self.ok:
            import msvcrt
            while msvcrt.kbhit():
                msvcrt.getwch()


def ask(prompt: str, args, default: str = "") -> str:
    if args.no_prompt:
        return default
    return input(prompt).strip() or default


def firmware_constants() -> dict:
    txt = FIRMWARE.read_text(errors="ignore")
    keys = ["SAMPLE_MS", "SUPPLY_VOLTAGE", "ENCODER_COUNTS_PER_REV", "ENCODER_DIRECTION_SIGN",
            "ACS712_SENSITIVITY_V_PER_A", "CURRENT_ZERO_SAMPLES", "CURRENT_LIMIT_A", "STARTUP_DELAY_MS"]
    out = {}
    for k in keys:
        m = re.search(rf"\b{k}\s*=\s*([^;]+);", txt)
        out[k] = m.group(1).strip() if m else None
    return out


def make_interface(args, scenario: str):
    if args.interface == "sim":
        from sim_arduino import SimArduino
        win = RP.disturbance_window(BR.REFERENCE_PROFILE, scenario) if scenario == "step_load_disturbance" else None
        return SimArduino(disturbance_window=win, seed=abs(hash((args.session, time.time()))) % 2**31)
    from python_td3_experiments.hardware.interfaces import SerialArduinoMotorInterface
    import subprocess
    import serial

    class RetryingSerial(SerialArduinoMotorInterface):
        """Same interface as July 2026; only the port opening is retried. On this PC the CH340 driver
        intermittently rejects port settings (Windows error 31); 'mode' clears it."""

        def connect(self):
            for attempt in range(10):
                try:
                    return super().connect()
                except serial.SerialException:
                    self.serial_handle, self.connected = None, False
                    subprocess.run(f"mode {self.port} BAUD=9600 PARITY=n DATA=8 STOP=1", shell=True,
                                   capture_output=True)
                    time.sleep(0.3)
            raise RuntimeError(f"could not open {self.port} after 10 attempts")

        def reset_faults(self):
            # firmware RESET restarts the clock and encoder count: forget the anchor before the command,
            # and again afterwards (the drain may have parsed a line sent just before the reset)
            self._prev = None
            super().reset_faults()
            self._prev = None

        def write_voltage(self, voltage_v):
            super().write_voltage(voltage_v)
            self._sent = float(np.clip(voltage_v, -12.0, 12.0))
            self._recent = (getattr(self, "_recent", []) + [self._sent])[-4:]   # echo may lag up to 3 updates

        def _parse_line(self, line):
            # A line damaged in transit is dropped and counted instead of being used for control:
            # 1) exact firmware format (Serial.print precisions 4/6/6/4);
            # 2) redundancy: omega = rpm*2pi/60, omega = -(count change)/408*2pi/dt (ENCODER_DIRECTION_SIGN=-1),
            #    time advances by 9-12 ms, applied voltage = last command sent (or 0 with a fault).
            if not line.startswith("DATA"):
                return super()._parse_line(line)
            ok = bool(DATA_LINE.match(line))
            if ok:
                p = line.split(",")
                t_ms, rpm, w, v, fault, cnt = int(p[1]), float(p[2]), float(p[3]), float(p[5]), p[6] == "1", int(p[8])
                pwm = int(p[7])
                # PWM check: +-1 count tolerance (the printed voltage has 4 decimals, the firmware rounds the unrounded one)
                ok = abs(w - rpm * 2 * np.pi / 60) <= 1e-3 + 1e-4 * abs(w) and abs(pwm - int(255.0 * abs(v) / 12.0 + 0.5)) <= 1
                prev = getattr(self, "_prev", None)
                if ok and prev is not None:
                    dt = t_ms - prev[0]
                    w_cnt = -(cnt - prev[1]) * 1000.0 / dt / 408.0 * 2 * np.pi
                    ok = 9 <= dt <= 12 and abs(w - w_cnt) <= 1e-3 + 1e-4 * abs(w)
                recent = getattr(self, "_recent", None)
                if ok and recent and not fault:
                    ok = abs(v) < 1e-3 or any(abs(v - c) < 1e-3 for c in recent)
                if ok:
                    self._prev = (t_ms, cnt)
            if not ok:
                self.rejected = getattr(self, "rejected", 0) + 1
                self.rejected_log = getattr(self, "rejected_log", [])
                self.rejected_log.append((line, getattr(self, "_sent", None), list(getattr(self, "_recent", [])),
                                          getattr(self, "_prev", None)))
                self._prev = None                  # re-anchor on the next line
                return None
            return super()._parse_line(line)

    return RetryingSerial(port=args.port)


# (time s, Hz, ms): short "get ready" pips 0.5 s before; apply the load at the long high beep (2 s),
# release it at the long low beep (5 s)
CUES = [(1.5, 1000, 80), (2.0, 1500, 300), (4.5, 1000, 80), (5.0, 600, 120), (5.15, 600, 120), (5.3, 600, 120)]


CUE_SIGNAL = HERE / "cue_signal.json"
CUE_MARKS = HERE / "cue_marks.jsonl"


def read_cue_marks(start: float) -> tuple[list, list]:
    on, off = [], []
    if CUE_MARKS.exists():
        for ln in CUE_MARKS.read_text().splitlines():
            m = json.loads(ln)
            if abs(m["start"] - start) < 1e-3 and m["t"] <= 9.0:
                (on if m["event"] == "on" else off).append(m["t"])
    return on, off


def archive_code(out_dir: Path, order: str) -> None:
    import shutil
    dst = out_dir / "code_snapshots" / f"{datetime.now():%Y%m%d_%H%M%S}"
    dst.mkdir(parents=True)
    for f in [*HERE.glob("*.py"), Path(order), FIRMWARE]:
        if f.exists():
            shutil.copy2(f, dst)
    print(f"code archived: {dst}")


def link_test(port: str, secs: float) -> tuple[int, int]:
    """Listen-only link check (no voltage sent): count valid and damaged DATA lines."""
    import subprocess
    import serial
    s = None
    for _ in range(10):
        try:
            s = serial.Serial(port, 115200, timeout=0.2)
            break
        except serial.SerialException:
            subprocess.run(f"mode {port} BAUD=9600 PARITY=n DATA=8 STOP=1", shell=True, capture_output=True)
            time.sleep(0.3)
    if s is None:
        return 0, 1
    try:
        time.sleep(3.0)                      # the Uno reboots when the port opens
        s.reset_input_buffer()
        s.readline()
        good = bad = 0
        t0 = time.time()
        while time.time() - t0 < secs:
            line = s.readline().decode("ascii", "replace").strip()
            if line.startswith("DATA"):
                if DATA_LINE.match(line):
                    good += 1
                else:
                    bad += 1
        s.write(b"STOP\n")
        return good, bad
    finally:
        s.close()


def start_cue_window():
    """Open the on-screen cue (separate process; it only reads CUE_SIGNAL)."""
    import subprocess
    CUE_SIGNAL.write_text(json.dumps(dict(start=0, ref="", arm="", run="")))
    exe = Path(sys.executable).with_name("pythonw.exe")
    subprocess.Popen([str(exe if exe.exists() else sys.executable), str(HERE / "cue_window_cf.py"), str(CUE_SIGNAL)])
    time.sleep(1.5)


LOAD_TARGET_A = (0.27, 0.43)   # practice band for the loaded current (0.3 s mean); target about 0.35 A


class LoadMeter:
    """Practice aid (pilot only): shares the 0.3 s mean current with the cue window from a background
    thread, so the control loop only appends one number per update."""

    def __init__(self, sig: dict):
        import collections
        import threading
        self.sig, self.buf, self.run = dict(sig), collections.deque(maxlen=30), True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def add(self, current: float):
        self.buf.append(current)

    def _loop(self):
        while self.run:
            if self.buf:
                s = dict(self.sig, current=sum(self.buf) / len(self.buf), band=LOAD_TARGET_A)
                try:
                    tmp = CUE_SIGNAL.with_suffix(".tmp")
                    tmp.write_text(json.dumps(s))
                    tmp.replace(CUE_SIGNAL)
                except OSError:
                    pass
            time.sleep(0.1)

    def stop(self):
        self.run = False


def beep(freq: int, ms: int) -> None:
    """Audible operator cue, played in a background thread so the 10 ms control loop is not delayed."""
    import threading
    try:
        import winsound
        threading.Thread(target=winsound.Beep, args=(freq, ms), daemon=True).start()
    except ImportError:
        print("\a", end="", flush=True)


DATA_LINE = re.compile(r"^DATA,\d+,-?\d+\.\d{4},-?\d+\.\d{6},-?\d+\.\d{6},-?\d+\.\d{4},[01],\d+,-?\d+$")
MAX_REJECTED_FRACTION = 0.01
REVERSE_MIN_A = 0.9       # halt if |current| at full reverse, 22-34 rad/s, is below this (July and 15 Dec 2026: 1.1-1.2 A; faulty S2: 0.2 A)


def find_port() -> str:
    import serial.tools.list_ports as lp
    ports = [p.device for p in lp.comports() if "CH340" in (p.description or "") or p.vid == 0x1A86]
    if len(ports) != 1:
        sys.exit(f"found {len(ports)} CH340 ports {ports}; pass --port explicitly")
    return ports[0]


def session_snapshot(args, out_dir: Path, model_sha: str) -> None:
    rt = BR.BenchRuntime(interface=None, arm="A", scenario="step_nominal")
    p = MotorParams()
    bench = json.loads((BR.REPO / "python_td3_experiments/hardware/hardware_scaled_benchmark.json").read_text())
    import stable_baselines3, torch, serial  # noqa: E401
    snap = dict(
        created=datetime.now().isoformat(timespec="seconds"), session=args.session, operator=args.operator,
        pilot=args.pilot, load_meter=args.load_meter, interface=args.interface, port=args.port if args.interface == "serial" else None,
        protocol="advisor request 2026-12-09/10: C (LQR + seed_04) vs F (LQR + fixed +1.874 V), 6 rounds x 4 references", run_order=str(args.order),
        run_order_sha256=sha256(Path(args.order)) if Path(args.order).exists() else None,
        model=dict(path=str(BR.MODEL_PATH), sha256=model_sha, deterministic=True,
                   description="12 V hardware-matched residual SAC-LQR, seed_04, final 100k checkpoint (sac_model.zip)"),
        arms=BR.ARMS,
        runtime_config={a: dataclasses.asdict(BR.runtime_config(a, "<reference>")) for a in BR.ARMS},
        lqr=dict(Q="diag(0.003, 2.8)", R="0.045", **rt.lqr_gains(),
                 law="u_b = -K [i, w]^T + nbar * r  (continuous CARE gains, benchmark motor model)"),
        command_path="u_sum=u_b+du_learned+du_const; u_comp=sign(u_sum)(|u_sum|+drop) if drop>0 and u_sum!=0; "
                     "u_final=clip(u_comp,+-12); u_final=0 if |i|>=4 A or |w|>=60 rad/s",
        observation_normalization=dict(i_max=p.i_max, omega_max=p.omega_max, v_max=p.v_max,
                                       note="previously deployed runtime scaling (MotorParams defaults); the policy "
                                            "was trained with 4 A, 43.658901 rad/s, 12 V. Obs[6] is the programmed "
                                            "0/1 disturbance flag (training used a continuous torque ratio)."),
        references=bench["reference_profiles"][BR.REFERENCE_PROFILE],
        disturbance_window_s=RP.disturbance_window(BR.REFERENCE_PROFILE, "step_load_disturbance"),
        speed_estimator="firmware: (encoder count difference x 1000 / dt_ms) / 408 x 2 pi, per 10 ms sample, no filter",
        units=dict(speed="rad/s", current="A", voltage="V", time="s (Arduino millis)"),
        firmware=dict(path=str(FIRMWARE), sha256=sha256(FIRMWARE), constants=firmware_constants()),
        code_sha256={f.name: sha256(f) for f in sorted(HERE.glob("*.py"))},
        software=dict(python=platform.python_version(), stable_baselines3=stable_baselines3.__version__,
                      torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__,
                      pyserial=serial.__version__, os=platform.platform()),
    )
    path = out_dir / f"session_config_{args.session}.json"
    if path.exists():
        old = json.loads(path.read_text())
        changed = [k for k in ("model", "arms", "runtime_config", "lqr", "firmware", "code_sha256", "load_meter")
                   if old.get(k) != snap.get(k)]
        if changed:
            print(f"WARNING: configuration differs from the earlier snapshot of session {args.session}: {changed}")
            path = out_dir / f"session_config_{args.session}_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(snap, indent=2, default=str))
    print(f"configuration snapshot: {path}")


def wait_for_rest(iface, timeout_s=15.0, need=50, tol=0.5):
    """Read samples until `need` consecutive samples have |speed| < tol rad/s."""
    t0, run = time.time(), 0
    iface.rest_current = []
    while time.time() - t0 < timeout_s:
        s = iface.read_sample()
        iface.rest_current.append(s.current_a)
        run = run + 1 if abs(s.speed_rad_s) < tol else 0
        if run >= need:
            return True, time.time() - t0
    return False, time.time() - t0


def pilot_checks(df: pd.DataFrame, arm: str) -> list[str]:
    msg = []
    a = BR.ARMS[arm]
    act = df[df.fault == 0]
    msg.append(f"interval mean {1000 * df.interval_s.mean():.2f} ms, max {1000 * df.interval_s.max():.1f} ms; "
               f"host loop max {1000 * df.host_loop_s.max():.1f} ms")
    start = df[df.time <= 0.05]
    rising = start.speed.iloc[-1] > start.speed.iloc[0]
    msg.append(f"speed sign: first 50 ms command {start.final_v.mean():+.1f} V, speed {start.speed.iloc[0]:.2f} -> "
               f"{start.speed.iloc[-1]:.2f} rad/s -> {'OK' if rising == (start.final_v.mean() > 0) else 'CHECK'}")
    ten = df[np.isclose(df.interval_s, 0.01)]
    steps = np.round(np.abs(ten.speed / ten.encoder_delta.replace(0, np.nan)).dropna(), 3)
    msg.append(f"speed per encoder count at 10 ms: {steps.median():.3f} rad/s (expected 1.540) -> "
               f"{'OK' if abs(steps.median() - 1.540) < 0.002 else 'CHECK'}")
    msg.append(f"rejected serial lines {int(df.rejected_lines.max()) if 'rejected_lines' in df else 0}; "
               f"speed at first sample {df.speed.iloc[0]:.2f} rad/s (reset to rest)")
    msg.append(f"reference at 1 s: {np.interp(1.0, df.time, df.reference):.3f} rad/s")
    if a["constant_v"]:
        ok = np.allclose(act.constant_v, a["constant_v"])
        msg.append(f"B constant requested {act.constant_v.min():.2f}..{act.constant_v.max():.2f} V -> {'OK' if ok else 'CHECK'}")
    else:
        msg.append(f"constant channel all zero -> {'OK' if (df.constant_v == 0).all() else 'CHECK'}")
    if a["policy"]:
        msg.append(f"learned residual {act.learned_v.min():+.2f}..{act.learned_v.max():+.2f} V, mean {act.learned_v.mean():+.2f} "
                   f"-> {'OK' if act.learned_v.abs().max() <= BR.RESIDUAL_LIMIT_V + 1e-9 else 'CHECK'}")
    else:
        msg.append(f"learned channel all zero -> {'OK' if (df.learned_v == 0).all() else 'CHECK'}")
    if a["driver_drop_v"]:
        nz = act[act.sum_v.abs() > 1e-9]
        ok = np.allclose(nz.driver_drop_v.abs(), a["driver_drop_v"])
        msg.append(f"driver-drop channel |2 V| on non-zero commands -> {'OK' if ok else 'CHECK'}")
    else:
        msg.append(f"driver-drop channel all zero -> {'OK' if (df.driver_drop_v == 0).all() else 'CHECK'}")
    msg.append(f"clipped updates {100 * (df.clip_high | df.clip_low).mean():.1f}%, host cuts "
               f"{int(df.host_current_cut.sum())} current / {int(df.host_speed_cut.sum())} speed, fault {int(df.fault.max())}")
    sent = df.final_v.clip(-12, 12).values
    echo = df.applied_v.values
    match = (np.abs(echo - sent) < 1e-3) | np.r_[False, np.abs(echo[1:] - sent[:-1]) < 1e-3] | (np.abs(echo) < 1e-3)
    msg.append(f"Arduino echo equals the command sent (same or previous update): {100 * match.mean():.1f}% -> "
               f"{'OK' if match.mean() > 0.99 else 'CHECK'}")
    return msg



def estimate_load_timing(df: pd.DataFrame) -> dict:
    """Load onset/release estimated from the logged current (same definition as session S2): the 0.3 s centred mean of
    the signed current crosses halfway between the no-load level (0.8-1.9 s) and the loaded level (2.6-4.9 s).
    A crossing counts only if the mean then stays on the new side for 0.3 s. Flags compare with the cues (2 s, 5 s)."""
    t = df.time.values
    i = df.current.rolling(30, center=True, min_periods=10).mean().values
    base = float(df.current[(t >= 0.8) & (t < 1.9)].mean())
    load = float(df.current[(t >= 2.6) & (t < 4.9)].mean())
    out = dict(load_on_est_s="", load_off_est_s="", load_flags="", base_A=round(base, 3), loaded_A=round(load, 3))
    flags, hold = [], 30
    if load - base < 0.08:
        out["load_flags"] = "no_clear_load"
        return out
    above = i > base + 0.5 * (load - base)
    stay = lambda k, v: k + hold <= len(t) and bool(np.all(above[k:k + hold] == v))  # noqa: E731
    on = next((k for k in range(len(t)) if t[k] >= 1.2 and stay(k, True)), None)
    off = next((k for k in range(len(t)) if t[k] >= 4.0 and stay(k, False)), None)
    if on is not None:
        out["load_on_est_s"] = round(float(t[on]), 2)
        flags += ["early_onset"] if t[on] < 1.8 else ["late_onset"] if t[on] > 3.0 else []
    if off is None:
        flags.append("not_released")
    else:
        out["load_off_est_s"] = round(float(t[off]), 2)
        flags += ["early_release"] if t[off] < 4.5 else ["late_release"] if t[off] > 5.9 else []
    late = float(df.current[(t >= 6.2) & (t < 7.9)].mean())          # contact again / still on after the release time
    if late > base + 0.5 * (load - base):
        flags.append(f"loaded_after_6.2s_{late:.2f}A")
    if not 0.265 <= load < 0.495:
        flags.append(f"load_level_{load:.2f}A")
    out["load_flags"] = " ".join(flags)
    return out


# ------------------------------------------------------------------ one run
def execute(args, model, row: dict, attempt: int, linked_to: str, out_dir: Path, actual_order: int,
            block_info: dict, keys: Keys) -> dict:
    arm, ref = row["controller"], row["reference"]
    scenario = BR.REFERENCES[ref]
    stamp = datetime.now()
    fname = f"{row['run_id']}_a{attempt}_{arm}_{ref}.csv"
    log = dict(run_id=row["run_id"], attempt=attempt, linked_to=linked_to, session=args.session, operator=args.operator,
               interface=args.interface, planned_order=row.get("planned_order", ""), actual_order=actual_order,
               round=row.get("round", ""), block_id=row.get("block_id", ""), position=row.get("position", ""),
               reference=ref, controller=arm, start_time=stamp.isoformat(timespec="seconds"),
               supply_V=block_info.get("supply_V", ""), temperature_C=block_info.get("temperature_C", ""),
               model_sha256=BR.MODEL_SHA256, file=fname, status="", reason="", load_on_s="", load_off_s="")
    rows, marks_on, marks_off = [], [], []
    cue_start = None
    rt = None
    iface = make_interface(args, scenario)
    try:
        iface.connect()
        at_rest, waited = wait_for_rest(iface)
        log["rest_wait_s"] = round(waited, 2)
        if not at_rest:
            log.update(status="not_at_rest", reason="wheel not at rest within 15 s")
            return log
        ic = np.array(iface.rest_current[-100:])              # motor off: the current sensor must read zero, steadily
        if args.interface == "serial" and (abs(ic.mean()) > 0.06 or ic.std() > 0.12 or np.abs(ic).max() > 0.5):
            log.update(status="sensor_unsteady", reason=f"current at rest: mean {ic.mean():+.3f} A, sd {ic.std():.3f} A, "
                       f"max {np.abs(ic).max():.2f} A (check the ACS712 wires); motor not started")
            return log
        rt = BR.BenchRuntime(interface=iface, arm=arm, scenario=scenario)
        keys.flush()
        rt.reset()
        load = 0
        cues = list(CUES) if (args.cue and ref == "disturbed_step") else []
        meter = None
        if args.cue:
            sig = dict(start=time.time(), ref=ref, arm=arm, run=row["run_id"])
            cue_start = sig["start"]
            CUE_SIGNAL.write_text(json.dumps(sig))
            if args.load_meter and ref == "disturbed_step":
                meter = LoadMeter(sig)
            beep(900, 120)                                   # motor start
        while True:
            if cues and rt.current_time_s() >= cues[0][0]:
                beep(*cues.pop(0)[1:])
            k = keys.poll()
            mark = ""
            if k == "x":
                log.update(status="aborted", reason="operator abort (X)")
                break
            if k == "l":
                load = 1 - load
                mark = "load_on" if load else "load_off"
                (marks_on if load else marks_off).append(round(rt.current_time_s(), 3))
                print(f"   {mark} at {rt.current_time_s():.2f} s", flush=True)
            action = 0.0
            if BR.ARMS[arm]["policy"]:
                action = float(np.asarray(model.predict(rt.observe()["obs"], deterministic=True)[0]).reshape(-1)[0])
            r = rt.step(residual_action=action)
            if meter is not None:
                meter.add(r["current"])
            # plant check: with a near-full forward command for the first second the wheel must move;
            # otherwise the motor has no power, is disconnected or blocked - stop instead of logging a valid run
            rows_so_far = rows + [r]
            if r["time"] >= 1.0 and len(rows_so_far) >= 90 and not getattr(rt, "_motion_ok", False):
                sp = max(abs(x["speed"]) for x in rows_so_far)
                cmd = np.mean([abs(x["final_v"]) for x in rows_so_far])
                if sp >= 5.0:
                    rt._motion_ok = True
                elif cmd > 6.0:
                    rows.append(r)
                    log.update(status="no_motion", reason=f"wheel did not turn: max speed {sp:.2f} rad/s under "
                               f"mean |command| {cmd:.1f} V in the first second (check 12 V, motor wires, blockage)")
                    break
            r["rejected_lines"] = getattr(iface, "rejected", 0)
            if r["rejected_lines"] > 3 and r["rejected_lines"] > MAX_REJECTED_FRACTION * (rt.step_count + 50):
                rows.append(r)
                log.update(status="acquisition_failure",
                           reason=f"serial link damaged {r['rejected_lines']} lines in {rt.step_count} updates")
                break
            r["load_mark"] = mark
            r["load_meter_shown"] = int(meter is not None)
            r["load_marked_on"] = load
            rows.append(r)
            if r["done"]:
                break
        if not log["status"]:
            df = pd.DataFrame(rows)
            if df.fault.any():
                log.update(status="fault", reason="controller trip: firmware fault latched (|i| >= 4 A)")
            elif df.time.iloc[-1] < 7.95:
                log.update(status="incomplete", reason=f"ended at {df.time.iloc[-1]:.2f} s")
            else:
                log["status"] = "ok"
    except KeyboardInterrupt:
        log.update(status="interrupted", reason="Ctrl+C")
        raise
    except Exception as exc:  # serial timeouts, port errors
        log.update(status="acquisition_failure", reason=f"{type(exc).__name__}: {exc}")
    finally:
        if meter is not None:
            meter.stop()
        try:
            (rt.shutdown() if rt is not None else (iface.emergency_stop(), iface.close()))
        except Exception:
            pass
        if getattr(iface, "rejected_log", None):
            pd.DataFrame(iface.rejected_log, columns=["line", "sent", "recent_sent", "prev_time_count"]).to_csv(
                out_dir / fname.replace(".csv", "_rejected_lines.csv"), index=False)
        if rows and cue_start is not None and ref == "disturbed_step":
            time.sleep(0.2)                                  # motor already stopped; let the last key-up arrive
            son, soff = read_cue_marks(cue_start)
            marks_on += son
            marks_off += soff
            for x in rows:
                x["load_marked_on"] = int(sum(m <= x["time"] for m in son) > sum(m <= x["time"] for m in soff))
            print(f"   SPACE marks: on {son or 'none'}, off {soff or 'none'}", flush=True)
        if rows:
            pd.DataFrame(rows).to_csv(out_dir / fname, index=False)
            if ref == "disturbed_step" and len(rows) > 400:
                try:
                    e = estimate_load_timing(pd.DataFrame(rows))
                    log.update(load_on_est_s=e["load_on_est_s"], load_off_est_s=e["load_off_est_s"], load_flags=e["load_flags"])
                    print(f"   estimated load: on {e['load_on_est_s']} s, off {e['load_off_est_s']} s, loaded {e['loaded_A']} A "
                          f"(baseline {e['base_A']} A) {e['load_flags']}", flush=True)
                except Exception as exc:  # estimation must never break logging
                    log["load_flags"] = f"estimate_failed:{type(exc).__name__}"
        else:
            log["file"] = ""
        log.update(end_time=datetime.now().isoformat(timespec="seconds"), n_samples=len(rows),
                   t_end_s=round(rows[-1]["time"], 3) if rows else "",
                   load_on_s=" ".join(map(str, marks_on)), load_off_s=" ".join(map(str, marks_off)))
        with open(out_dir / "run_log.csv", "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=LOG_FIELDS, extrasaction="ignore")
            if fh.tell() == 0:
                w.writeheader()
            w.writerow(log)
    return log


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True, help="session ID, e.g. S1 (new ID for each sitting/day)")
    ap.add_argument("--operator", default="")
    ap.add_argument("--interface", choices=("serial", "sim"), default="serial")
    ap.add_argument("--port", default="auto", help="serial port; 'auto' finds the CH340 Arduino")
    ap.add_argument("--order", default=str(HERE / "run_order_CF.csv"))
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--arms", nargs="+", default=list(BR.ARMS), help="pilot only")
    ap.add_argument("--refs", nargs="+", default=["step"], choices=list(BR.REFERENCES), help="pilot only")
    ap.add_argument("--rest", type=float, default=20.0, help="seconds between runs (same every time)")
    ap.add_argument("--max-runs", type=int, default=None)
    ap.add_argument("--supply-min", type=float, default=7.6, help="lowest accepted supply reading (V)")
    ap.add_argument("--supply-max", type=float, default=8.5, help="highest accepted supply reading (V)")
    ap.add_argument("--reverse-min", type=float, default=REVERSE_MIN_A, help="halt if |current| at full reverse is below this (A)")
    ap.add_argument("--supply-voltage", type=float, default=None,
                    help="multimeter reading at the driver's 12 V terminals at this start (V), motor at rest; required in counted runs")
    ap.add_argument("--no-prompt", action="store_true")
    ap.add_argument("--cue", action="store_true",
                    help="beeps + on-screen cue window: disturbed step load ON at 2 s, OFF at 5 s")
    ap.add_argument("--no-cue-window", action="store_true", help="beeps only, no cue window")
    ap.add_argument("--pause-before-disturbed", action="store_true",
                    help="stop before every disturbed-step block (after the first block of this start) so the "
                         "operator can get to the wheel; restart the same command to continue")
    ap.add_argument("--link-gate", action="store_true",
                    help="10 s listen-only link check before every block; pause if any damaged line")
    ap.add_argument("--load-meter", action="store_true",
                    help="live loaded-current meter in the cue window during the load window (counted runs: operator request; "
                         " same display for C and F)")
    args = ap.parse_args()
    if args.load_meter:
        args.cue = True
    if args.interface == "serial" and args.port == "auto":
        args.port = find_port()
        print(f"Arduino port: {args.port}")

    root = Path(args.data_dir) if args.data_dir else HERE.parent / "bench_data"
    if args.interface == "serial" and not args.pilot and not (args.supply_voltage and args.supply_min <= args.supply_voltage <= args.supply_max):
        ap.error(f"counted runs need --supply-voltage <multimeter reading>, between {args.supply_min} and {args.supply_max} V")
    sub = "CF_pilot" if args.pilot else ("CF_synthetic_sim" if args.interface == "sim" else "CF_counted")
    out_dir = root / sub
    out_dir.mkdir(parents=True, exist_ok=True)

    model_sha = sha256(BR.MODEL_PATH)
    if model_sha != BR.MODEL_SHA256:
        sys.exit(f"model checksum mismatch: {model_sha} != {BR.MODEL_SHA256}")
    from stable_baselines3 import SAC
    model = SAC.load(str(BR.MODEL_PATH), device="cpu")
    # warm-up: the first inference in a process takes ~50 ms (library initialisation), which would delay
    # the start of whichever policy run comes first; outputs of these calls are discarded
    for _ in range(5):
        model.predict(np.zeros(model.observation_space.shape, dtype=np.float32), deterministic=True)
    session_snapshot(args, out_dir, model_sha)
    archive_code(out_dir, args.order)
    if args.cue and not args.no_cue_window:
        start_cue_window()

    if args.pilot:
        plan = [dict(run_id=f"P_{args.session}_{a}_{r}", reference=r, controller=a, block_id=f"pilot_{r}")
                for r in args.refs for a in args.arms]
    else:
        plan = pd.read_csv(args.order, dtype=str).to_dict("records")
    logp = out_dir / "run_log.csv"
    prev = pd.read_csv(logp, dtype=str) if logp.exists() else pd.DataFrame(columns=LOG_FIELDS)
    done_ids = set(prev[prev.status.isin(SCORED)].run_id) if not args.pilot else set()
    todo = [r for r in plan if r["run_id"] not in done_ids]
    if args.max_runs:
        todo = todo[: args.max_runs]
    actual = len(prev)
    print(f"{len(done_ids)} runs already scored; {len(todo)} to do in this sitting -> {out_dir}")
    if todo and not args.pilot and todo[0].get("position") not in ("1", None):
        print(f"NOTE: resuming inside block {todo[0]['block_id']} (position {todo[0]['position']}); "
              f"the protocol prefers resuming at a block boundary.")
    keys = Keys(active=not args.no_prompt)
    block, block_info = None, {}
    first_block = True
    paused_ok = interrupted = False
    try:
        for row in todo:
            if row.get("block_id") != block:
                block = row.get("block_id")
                print(f"\n=== block {block}  ({row['reference']}) ===")
                if args.pause_before_disturbed and row["reference"] == "disturbed_step" and not first_block:
                    if args.cue:
                        CUE_SIGNAL.write_text(json.dumps(dict(start=0, feedback=f"DISTURBED-STEP BLOCK\n"
                                                              f"get ready at the wheel")))
                    print(f"\nPAUSE before disturbed-step block {block}: run the same command again when the operator "
                          f"is at the wheel (it resumes at this block).")
                    paused_ok = True
                    raise KeyboardInterrupt
                first_block = False
                if args.interface == "serial" and args.link_gate:
                    good, bad = link_test(args.port, 10.0)
                    print(f"  link check before block: {good} good, {bad} damaged lines in 10 s")
                    if bad > 0 or good < 900:
                        if args.cue:
                            CUE_SIGNAL.write_text(json.dumps(dict(start=0, feedback="PAUSED: data link degraded\n"
                                                                  "unplug USB 10 s, plug back in")))
                        print("\nSESSION PAUSED before this block: the USB data link is degrading. Unplug the Arduino "
                              "USB for about 10 s, plug it back in, then run the same command again (it resumes at "
                              "this block).")
                        raise KeyboardInterrupt
                block_info = dict(supply_V=args.supply_voltage if args.supply_voltage is not None else ask("  measured supply voltage at block start (V): ", args),
                                  temperature_C=ask("  temperature reading (C, blank if none): ", args))
            while True:
                actual += 1
                tries = prev[prev.run_id == row["run_id"]]
                attempt = len(tries) + 1
                linked = f"{row['run_id']}_a{len(tries)}" if len(tries) else ""
                extra = "  >>> apply the load at 2 s, release at 5 s; press L at onset and at release" \
                    if row["reference"] == "disturbed_step" else ""
                print(f"\n[{row['run_id']}] {row['controller']} ({BR.ARMS[row['controller']]['label']}), "
                      f"{row['reference']}{extra}")
                ask("  wheel at rest, fixture ready -> Enter to start ", args)
                if args.no_prompt and args.cue:
                    # unattended counted runs: same announcement + countdown before every run (consistent rest)
                    nxt = "DISTURBED STEP - get ready at the wheel" if row["reference"] == "disturbed_step" \
                        else f"{row['reference'].upper()} - no load, stand by"
                    CUE_SIGNAL.write_text(json.dumps(dict(start=0, feedback=f"NEXT: {row['run_id']}\n{nxt}")))
                    time.sleep(6.0)
                    for _ in range(3):
                        beep(700, 200)
                        time.sleep(0.8)
                log = execute(args, model, row, attempt, linked, out_dir, actual, block_info, keys)
                prev = pd.concat([prev, pd.DataFrame([log])], ignore_index=True)
                print(f"  -> {log['status']} {log['reason']}  ({log.get('n_samples')} samples, t_end {log.get('t_end_s')} s)")
                if args.pilot and log.get("file"):
                    for m in pilot_checks(pd.read_csv(out_dir / log["file"]), row["controller"]):
                        print("     " + m)
                if log["status"] == "sensor_unsteady":
                    print("\nSESSION HALTED: the current sensor is not steady at rest. Switch 12 V off, re-seat its wires, then "
                          "run the same command again (it resumes here).")
                    raise KeyboardInterrupt
                if log["status"] == "no_motion":
                    print("\nSESSION HALTED: the wheel did not turn. Check the 12 V supply, the motor wires and that the "
                          "wheel is free, then run the same command again (it resumes here).")
                    raise KeyboardInterrupt
                if log["status"] == "ok" and log.get("file") and args.interface == "serial":
                    h = drive_check(out_dir / log["file"])
                    weak = h is not None and h["n_rev"] >= 3 and abs(h["rev_A"]) < args.reverse_min
                    txt = "no full-reverse samples" if h is None or h["n_rev"] < 3 else f"current at full reverse {h['rev_A']:+.2f} A ({h['n_rev']} samples)"
                    print(f"   drive check: {txt} -> {'REVERSE DRIVE OR SUPPLY WEAK' if weak else 'OK'}", flush=True)
                    if weak:
                        print("\nSESSION HALTED: the motor is not driven properly in reverse (the run is kept). Check IN2/D6, OUT2 and the supply.")
                        raise KeyboardInterrupt
                if log["status"] in SCORED or args.pilot:
                    break
                # unattended: repeat an acquisition failure as a linked run, at most 2 repeats
                again = ask("  not scored; repeat now as a linked run? [Y/n] ", args,
                            ("y" if attempt < 3 else "n") if args.no_prompt else "y")
                if again.lower().startswith("n"):
                    break
            time.sleep(args.rest)
    except KeyboardInterrupt:
        interrupted = True
        print("\nsession stopped (Ctrl+C, link gate, no-motion halt or planned pause); motor stop sent; "
              "completed runs are saved.")
    print(f"\nrun log: {logp}")
    if interrupted and not paused_ok:
        sys.exit(2)                      # a halt: do not chain into another start


if __name__ == "__main__":
    main()
