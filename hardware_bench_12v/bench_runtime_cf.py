"""Runtime for the C-versus-F comparison requested by the advisor (December 2026).

It adds ONE arm to the A-E runtime without changing any of its functions:
    F  = LQR + a fixed +1.874 V correction, added at the summation stage before the usual voltage clipping
         (same stage as arm B's +1.66 V), also while braking (the sign of the command does not matter).
    C  = unchanged: LQR + deployed seed_04 SAC correction, same observation settings as the completed experiment.
Everything else (LQR gains, +-12 V limit, 4 A / 60 rad/s host cut, 10 ms update, observation scaling) is inherited.
"""
import bench_runtime as _base
from bench_runtime import *  # noqa: F401,F403  (BenchRuntime, REFERENCES, MODEL_PATH, MODEL_SHA256, REPO, ...)

CONSTANT_F_V = 1.874                       # from the previous session (advisor), fixed for the whole experiment
_base.ARMS["F"] = dict(control_mode="lqr", policy=False, constant_v=CONSTANT_F_V, driver_drop_v=0.0,
                       label="LQR + fixed +1.874 V")
ARMS = _base.ARMS                          # same dict object: BenchRuntime and runtime_config see arm F
