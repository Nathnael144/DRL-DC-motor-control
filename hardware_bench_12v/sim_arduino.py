"""Software stand-in for the Arduino + L298N + motor, for dry runs only. NOT a model of the JGB37.

It mimics what the host sees from uno_host_runtime.ino: one DATA sample every 10 ms, speed computed
from encoder-count differences (408 counts/rev, so 1.54 rad/s steps), applied voltage clamped to +-12 V,
PWM 0-255, and a latched fault at |i| >= 4 A. The plant uses rough, output-shaft-referred guesses for a
12 V 400 rpm gear motor (not identified values) with a 2 V driver drop and a wheel load, chosen only so that
the loop, logging and limiters can be exercised. Data produced with it are synthetic.
"""
from __future__ import annotations

import math

import numpy as np

from bench_runtime import REPO  # noqa: F401  (puts the repo on sys.path)
from python_td3_experiments.dc_motor_env import MotorParams
from python_td3_experiments.hardware.interfaces import BaseMotorInterface, MotorSample

COUNTS_PER_REV = 408.0


class SimArduino(BaseMotorInterface):
    def __init__(self, disturbance_window=None, load_nm=0.12, dist_nm=0.03, drop_v=2.0, seed=0):
        # guessed gear-motor constants at the output shaft: 12 V -> ~42 rad/s no load, ~1.4 A stall-limited by load
        self.p = MotorParams(ra=7.0, la=2.0e-3, j=2.0e-4, bm=1e-4, kt=0.24, ke=0.24)
        self.dt, self.sub = 0.01, 100
        self.window, self.load, self.dist, self.drop = disturbance_window, load_nm, dist_nm, drop_v
        self.rng = np.random.default_rng(seed)
        self.connected = False

    # ---- firmware behaviour ----
    def connect(self):
        self.connected = True
        self._reset_state()

    def _reset_state(self):
        self.x = np.zeros(2)
        self.angle = 0.0
        self.count = 0
        self.last_count = 0
        self.t_ms = 0
        self.cmd = 0.0
        self.fault = False
        self.i_zero = self.rng.normal(0, 0.02)

    def reset_faults(self):
        self._reset_state()

    def close(self):
        self.cmd = 0.0
        self.connected = False

    def emergency_stop(self):
        self.cmd = 0.0

    def write_voltage(self, v):
        v = float(np.clip(v, -12.0, 12.0))
        self.cmd = 0.0 if self.fault else v

    def read_sample(self):
        t = self.t_ms / 1000.0
        tl = self.load + (self.dist if self.window and self.window[0] <= t < self.window[1] else 0.0)
        u = math.copysign(max(0.0, abs(self.cmd) - self.drop), self.cmd)
        h = self.dt / self.sub
        for _ in range(self.sub):
            ia, w = self.x
            fric = tl * np.sign(w) if abs(w) > 1e-3 else float(np.clip(self.p.kt * ia, -tl, tl))
            dia = (u - self.p.ra * ia - self.p.ke * w) / self.p.la
            dw = (self.p.kt * ia - self.p.bm * w - fric) / self.p.j
            self.x = self.x + h * np.array([dia, dw])
            self.angle += h * self.x[1]
        self.t_ms += 10
        self.count = int(math.floor(self.angle * COUNTS_PER_REV / (2 * math.pi)))
        cps = (self.count - self.last_count) / self.dt
        self.last_count = self.count
        omega = cps / COUNTS_PER_REV * 2 * math.pi
        cur = self.x[0] + self.i_zero + self.rng.normal(0, 0.03)
        if abs(cur) >= 4.0:
            self.fault = True
            self.cmd = 0.0
        pwm = int(255.0 * abs(self.cmd) / 12.0 + 0.5)
        return MotorSample(time_s=self.t_ms / 1000.0, speed_rad_s=omega, current_a=cur, voltage_cmd_v=self.cmd,
                           fault=self.fault, extra={"rpm": cps / COUNTS_PER_REV * 60.0, "pwm": pwm,
                                                    "encoder_count": self.count, "raw_line": "SIM"})
