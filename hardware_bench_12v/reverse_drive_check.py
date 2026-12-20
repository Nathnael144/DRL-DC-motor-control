"""Did a full reverse command really drive the motor in reverse? Compares speed change and current under full reverse,
near-zero command (coasting) and full forward, at the same speed (24-34 rad/s), in every recorded session."""
import pandas as pd, numpy as np, glob, sys
D = "../bench_data/"
G = {"S1 old Arduino (pilot+counted)": glob.glob(D+"counted_S1_oldboard/*.csv"), "S2 100 runs (5 Dec)": glob.glob(D+"counted/R*.csv"),
     "CF1 (10 Dec)": glob.glob(D+"CF_counted_CF1_supply_failed/Q*.csv"), "CFB2 (10 Dec)": glob.glob(D+"CF_pilot/P_CFB2*.csv"),
     "CFB8 new driver, 3 cells": glob.glob(D+"CF_pilot/P_CFB8*.csv"), "CFB9 new driver, 8.1 V": glob.glob(D+"CF_pilot/P_CFB9*.csv")}
rows = []
for n, fs in G.items():
    X = []; neg = 0; mn = 0
    for f in fs:
        d = pd.read_csv(f)
        if not {"final_v", "speed", "current"} <= set(d.columns) or len(d) < 300: continue
        if "disturbed" in f: continue
        s, v, i = d.speed.values, d.final_v.values, d.current.values; mn = min(mn, s.min())
        for k in range(50, len(d)-2):
            if 24 <= s[k] <= 34:
                a = v[k:k+2]; kind = "reverse" if (a < -11.5).all() else "coast" if (abs(a) < 1.2).all() else "forward" if (a > 11.5).all() else None
                if kind: X.append((kind, (s[k+2]-s[k])/2, i[k+1]))
    X = pd.DataFrame(X, columns=["kind", "dw", "i"])
    if len(X): rows.append(dict(session=n, min_speed=round(mn, 1), **{f"{k}_{q}": round(X[X.kind == k][c].mean(), 2) for k in ("reverse", "coast", "forward") for q, c in (("dw", "dw"), ("A", "i"))}, n_rev=int((X.kind=="reverse").sum()), n_coast=int((X.kind=="coast").sum())))
print(pd.DataFrame(rows).set_index("session").T.to_string())
