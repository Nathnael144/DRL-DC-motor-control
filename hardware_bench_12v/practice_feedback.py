"""After a practice (pilot) disturbed-step run: judge onset, force and release, print it and show it in the
cue window. Usage: python practice_feedback.py <run csv>"""
import json
import sys
from pathlib import Path

import pandas as pd

LO, HI = 0.27, 0.43
f = Path(sys.argv[1])
d = pd.read_csv(f)
r = d.set_index("time")["current"].rolling(30, center=True).mean()
w = r[(r.index >= 2.5) & (r.index < 5)]
base = r[(r.index > 0.8) & (r.index < 1.9)].mean()
thr = base + 0.5 * (max(w.mean(), LO) - base)
t_on = r.index[(r.index > 1.5) & (r > thr).values]
on = t_on.min() if len(t_on) else float("nan")
post = d.current[(d.time >= 5.5) & (d.time < 8)].mean()
good = 100 * ((w >= LO) & (w <= HI)).mean()
msgs = []
msgs.append(f"ON {on:.1f} s " + ("OK" if 1.9 < on < 2.8 else "- earlier/later"))
if w.mean() > HI:
    msgs.append(f"FORCE {w.mean():.2f} A - TOO HEAVY, press lighter")
elif w.mean() < LO:
    msgs.append(f"FORCE {w.mean():.2f} A - TOO LIGHT, press harder")
elif good < 60:
    msgs.append(f"FORCE {w.mean():.2f} A avg but UNSTEADY ({good:.0f}% in band) - hold your hand still")
else:
    msgs.append(f"FORCE {w.mean():.2f} A - GOOD and steady ({good:.0f}% in band)")
msgs.append("RELEASE OK" if post < 0.15 else "NOT RELEASED at 5 s - lift off fully")
fb = "\n".join(msgs)
print(fb.replace("\n", " | "))
sig = Path(__file__).with_name("cue_signal.json")
try:
    s = json.loads(sig.read_text())
except Exception:
    s = {"start": 0}
s["feedback"] = fb
s.pop("current", None)
sig.write_text(json.dumps(s))
