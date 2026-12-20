"""Bench runtime for the A-E protocol (DC_Motor_Bench_Protocol.docx).

It extends the runtime that produced the July 2026 bench sessions
(python_td3_experiments/hardware/real_motor_env.py) without changing it:

* the backbone (LQR gains), observation, policy input scaling, driver-drop compensation,
  safety limits and clipping are the inherited, previously deployed functions;
* the only new element is arm B's constant correction, added at the summation stage;
* every correction channel, pre-clip command, limiter flag and Arduino field is logged.

Command path at every 10 ms update (same order as Session 3):
    u_b      = LQR(x, r)                                   raw backbone output
    u_sum    = u_b + du_learned + du_constant              summation stage
    u_comp   = sign(u_sum) * (|u_sum| + 2 V) if D/E        existing driver-drop function (0 stays 0)
    u_final  = clip(u_comp, +-12 V); 0 V if |i| >= 4 A or |w| >= 60 rad/s   (host safety)
    -> SETV,u_final to the Arduino (firmware clips again to +-12 V, latches at 4 A)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2] / "DRL-DC-motor-control-master"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from python_td3_experiments.dc_motor_env import MotorParams  # noqa: E402
from python_td3_experiments.hardware.real_motor_env import RealMotorRuntime, RuntimeConfig  # noqa: E402

MODEL_PATH = (REPO / "python_td3_experiments" / "outputs" / "residual_sac_lqr_hardware12v_loaded_10seeds_20260723"
              / "seed_04" / "sac_model.zip")
MODEL_SHA256 = "41417c909c7064d5a8bca025526019a9860e1f35811dd04eac6d5c96b3805716"

CONSTANT_BIAS_V = 1.66          # fixed before data collection (protocol section 1)
DRIVER_DROP_V = 2.0             # Session 3 value
RESIDUAL_LIMIT_V = 2.0          # +-2 V bound of the deployed policy
VOLTAGE_LIMIT_V = 12.0
CURRENT_LIMIT_A = 4.0
SPEED_LIMIT_RAD_S = 60.0
CONTROL_DT_S = 0.01
REFERENCE_PROFILE = "loaded"

# control_mode: backbone path of the existing runtime; policy: run the SAC policy;
# constant_v: arm-B summation term; driver_drop_v: existing compensation function
ARMS = {
    "A": dict(control_mode="lqr", policy=False, constant_v=0.0, driver_drop_v=0.0,
              label="LQR alone"),
    "B": dict(control_mode="lqr", policy=False, constant_v=CONSTANT_BIAS_V, driver_drop_v=0.0,
              label="LQR + constant +1.66 V"),
    "C": dict(control_mode="residual_lqr", policy=True, constant_v=0.0, driver_drop_v=0.0,
              label="LQR + learned residual"),
    "D": dict(control_mode="lqr", policy=False, constant_v=0.0, driver_drop_v=DRIVER_DROP_V,
              label="LQR + 2 V driver-drop compensation"),
    "E": dict(control_mode="residual_lqr", policy=True, constant_v=0.0, driver_drop_v=DRIVER_DROP_V,
              label="LQR + learned residual + 2 V driver-drop compensation"),
}
REFERENCES = {  # protocol name -> scenario name in reference_profiles.py
    "step": "step_nominal",
    "ramp": "ramp",
    "sine": "sine",
    "disturbed_step": "step_load_disturbance",
}


def runtime_config(arm: str, scenario: str) -> RuntimeConfig:
    a = ARMS[arm]
    return RuntimeConfig(
        control_mode=a["control_mode"], scenario_name=scenario, reference_profile=REFERENCE_PROFILE,
        control_dt=CONTROL_DT_S, residual_voltage_limit=RESIDUAL_LIMIT_V, voltage_limit=VOLTAGE_LIMIT_V,
        current_limit=CURRENT_LIMIT_A, speed_limit=SPEED_LIMIT_RAD_S, driver_drop_compensation_v=a["driver_drop_v"],
        forward_only=False)


class BenchRuntime(RealMotorRuntime):
    """RealMotorRuntime + arm-B constant + full channel logging. Observation scaling is the
    deployed one (MotorParams() ranges: 8 A, 150 rad/s, 24 V), as the protocol requires."""

    def __init__(self, interface, arm: str, scenario: str):
        super().__init__(interface=interface, cfg=runtime_config(arm, scenario), params=MotorParams())
        self.arm = arm
        self.constant_v = float(ARMS[arm]["constant_v"])
        self._last_count = None
        self._last_t = None

    def reset(self):
        out = super().reset()
        self._last_count = self.sample.extra.get("encoder_count") if self.sample else None
        self._last_t = self.sample.time_s if self.sample else None
        return out

    def compose(self, u_b: float, learned_v: float):
        """Pure command composition; identical order to RealMotorRuntime.step (+ constant)."""
        u_sum = u_b + learned_v + self.constant_v
        if self.cfg.forward_only:
            u_sum = max(0.0, u_sum)
        u_comp = self._apply_driver_drop_compensation(u_sum)
        u_final = self._apply_safety(u_comp)
        return u_sum, u_comp, u_final

    def step(self, residual_action: float = 0.0):
        host_t0 = time.perf_counter()
        self.observe()
        u_b = self.backbone_voltage()
        learned_v = 0.0
        if self.cfg.control_mode.startswith("residual_"):
            learned_v = float(np.clip(residual_action, -1.0, 1.0) * self.cfg.residual_voltage_limit)
        i_meas, w_meas = (self.sample.current_a, self.sample.speed_rad_s) if self.sample else (0.0, 0.0)
        u_sum, u_comp, u_final = self.compose(u_b, learned_v)
        vl = self.cfg.voltage_limit
        flags = dict(
            clip_high=int(u_comp > vl), clip_low=int(u_comp < -vl),
            host_current_cut=int(abs(i_meas) >= self.cfg.current_limit),
            host_speed_cut=int(abs(w_meas) >= self.cfg.speed_limit),
        )
        self.interface.write_voltage(u_final)
        self.sample = self.interface.read_sample()
        self.step_count += 1
        host_t1 = time.perf_counter()

        # ---- bookkeeping identical to RealMotorRuntime.step ----
        elapsed_s = self.current_time_s()
        applied_voltage = float(self.sample.voltage_cmd_v)
        reference = self.reference(elapsed_s)
        error = reference - self.sample.speed_rad_s
        self.integral_error += error * self.cfg.control_dt
        self.last_error_derivative = (error - self.prev_error) / self.cfg.control_dt
        self.last_reference_derivative = (reference - self.prev_reference) / self.cfg.control_dt
        sat_level = self._saturation_level(applied_voltage)
        self.high_voltage_dwell = 0.995 * self.high_voltage_dwell + sat_level
        self.prev_error = error
        self.prev_reference = reference
        self.prev_voltage = applied_voltage
        done = self.step_count >= self.max_steps or bool(self.sample.fault) or elapsed_s >= self.episode_duration

        ex = self.sample.extra or {}
        count = ex.get("encoder_count")
        d_count = (count - self._last_count) if (count is not None and self._last_count is not None) else None
        interval = (self.sample.time_s - self._last_t) if self._last_t is not None else None
        self._last_count, self._last_t = count, self.sample.time_s
        pwm = ex.get("pwm")
        return {
            "step": self.step_count,
            "time": elapsed_s,                              # s, Arduino clock, from episode start
            "arduino_time_ms": self.sample.time_s * 1000.0,
            "interval_s": interval,                         # actual update interval (Arduino clock)
            "host_loop_s": host_t1 - host_t0,
            "reference": reference,                         # rad/s
            "speed": self.sample.speed_rad_s,               # rad/s (firmware: counts/dt, no filter)
            "speed_rpm": ex.get("rpm"),
            "encoder_count": count,
            "encoder_delta": d_count,
            "current": self.sample.current_a,               # A (ACS712, zeroed at connect)
            "lqr_raw_v": u_b,                               # raw backbone output
            "backbone_v": u_b,                              # backbone voltage presented to summation
            "learned_v": learned_v,                         # requested learned correction (0 if off)
            "constant_v": self.constant_v,                  # requested constant correction (0 if off)
            "driver_drop_v": u_comp - u_sum,                # requested driver-drop correction (0 if off)
            "sum_v": u_sum,                                 # pre-clip command after summation
            "precip_v": u_comp,                             # pre-clip command after driver-drop function
            "final_v": u_final,                             # command sent to the driver (after host limiting)
            "applied_v": applied_voltage,                   # value echoed by the Arduino
            "pwm": pwm,
            "direction": int(np.sign(applied_voltage)) if pwm else 0,
            **flags,
            "fault": int(bool(self.sample.fault)),
            "disturbance_flag": self.disturbance_feature(elapsed_s),   # programmed 2-5 s window
            "tracking_error": error,
            "saturation_level": sat_level,
            "done": int(done),
            # columns with the July 2026 names, for the earlier analysis scripts
            "baseline_voltage": u_b, "residual_voltage": learned_v, "controller_voltage": u_sum,
            "requested_voltage": u_final, "command_voltage": applied_voltage,
        }

    def lqr_gains(self):
        b = self.backbone
        return dict(K=np.asarray(b.k).ravel().tolist(), nbar=float(b.nbar))
