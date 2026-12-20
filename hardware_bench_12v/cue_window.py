"""Large on-screen operator cue for the disturbed step (started by run_bench.py --cue).

Runs as its own process so it can never delay the 10 ms control loop. It polls a small signal file that
run_bench.py writes at the moment each run starts (wall-clock epoch, reference, run id) and shows:
    disturbed step: WAIT -> GET READY (1.5 s) -> LOAD ON (2.0 s) -> GET READY TO RELEASE (4.5 s)
                    -> LOAD OFF (5.0 s) -> FINISHED (8 s)
    other references: RUNNING - NO LOAD, with the clock
Usage (normally automatic):  python cue_window.py <signal_file>
"""
import json
import sys
import time
import tkinter as tk
from pathlib import Path

SIGNAL = Path(sys.argv[1])
PHASES = [  # (start s, text, background)
    (0.0, "WAIT\n(no load)", "#5a5a5a"),
    (1.5, "GET READY\nload at 2 s", "#d4a017"),
    (2.0, "LOAD ON", "#c0392b"),
    (4.5, "GET READY\nrelease at 5 s", "#d4a017"),
    (5.0, "LOAD OFF", "#1e8449"),
    (8.0, "FINISHED", "#2c3e50"),
]

root = tk.Tk()
root.title("Bench cue - disturbed step")
root.geometry("900x560+40+40")
root.attributes("-topmost", True)
root.configure(bg="#2c3e50")
big = tk.Label(root, text="IDLE\nwaiting for a run", font=("Segoe UI", 64, "bold"), fg="white", bg="#2c3e50")
big.pack(expand=True, fill="both")
clock = tk.Label(root, text="", font=("Consolas", 48, "bold"), fg="white", bg="#2c3e50")
clock.pack(fill="x")
meter = tk.Label(root, text="", font=("Segoe UI", 40, "bold"), fg="white", bg="#2c3e50")
meter.pack(fill="x")
info = tk.Label(root, text="", font=("Segoe UI", 16), fg="#dddddd", bg="#2c3e50")
info.pack(fill="x", pady=(0, 12))
state = {"mtime": 0.0, "sig": None}


def show_meter(sig, t):
    """Practice meter: 0.3 s mean current against the target band, while the load should be on."""
    if "current" not in sig or not (2.0 <= t < 5.0):
        meter.configure(text="", fg="white")
        return
    i, (lo, hi) = sig["current"], sig["band"]
    if i < lo:
        meter.configure(text=f"{i:.2f} A   PRESS HARDER  (target {lo:.2f}-{hi:.2f})", fg="#ffeb3b")
    elif i > hi:
        meter.configure(text=f"{i:.2f} A   PRESS LIGHTER  (target {lo:.2f}-{hi:.2f})", fg="#ffeb3b")
    else:
        meter.configure(text=f"{i:.2f} A   GOOD", fg="#b9f6ca")


def paint(text, bg, t, note):
    for w in (root, big, clock, meter, info):
        w.configure(bg=bg)
    big.configure(text=text, font=("Segoe UI", 64, "bold"))
    clock.configure(text=f"{t:5.2f} s" if t is not None else "")
    info.configure(text=note)


def tick():
    try:
        m = SIGNAL.stat().st_mtime
        if m != state["mtime"]:
            state["mtime"] = m
            state["sig"] = json.loads(SIGNAL.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    sig = state["sig"]
    if sig is None:
        paint("IDLE\nwaiting for a run", "#2c3e50", None, "")
    else:
        t = time.time() - sig["start"]
        note = f"{sig.get('run', '')}   controller {sig.get('arm', '')}   {sig.get('ref', '')}"
        if t > 9.0:
            fb = sig.get("feedback")
            paint(("LAST RUN\n" + fb) if fb else "IDLE\nwaiting for the next run", "#2c3e50", None, "last: " + note)
            big.configure(font=("Segoe UI", 34 if fb else 64, "bold"))
            meter.configure(text="")
        elif sig.get("ref") == "disturbed_step":
            text, bg = PHASES[0][1:], None
            for start, txt, col in PHASES:
                if t >= start:
                    text, bg = txt, col
            paint(text, bg, t, note)
            show_meter(sig, t)
        else:
            paint("RUNNING\nno load" if t < 8.0 else "FINISHED", "#34495e", t, note)
    root.after(30, tick)


tick()
root.mainloop()
