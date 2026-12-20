"""Wiring test (not an experiment): hold a steady half-power command while the operator measures with a multimeter.
usage: python hold_voltage.py <port> [seconds=30] [volts=6]   (motor stops at the end, on Ctrl-C and on error)"""
import sys, time, serial, winsound
port, secs, volts = sys.argv[1], min(float(sys.argv[2]) if len(sys.argv) > 2 else 30, 60), float(sys.argv[3]) if len(sys.argv) > 3 else 6.0
s = serial.Serial(port, 115200, timeout=.05)
hit, rows, last = [], 0, 0
try:
    t0 = time.time()
    while time.time() - t0 < 15 and b"READY" not in s.readline(): pass
    time.sleep(.5); winsound.Beep(900, 400); s.write(f"SETV,{volts:.3f}\n".encode())
    t0 = time.time()
    while time.time() - t0 < secs:
        p = s.readline().decode("ascii", "replace").strip().split(",")
        if p[0] != "DATA" or len(p) != 9: continue
        try: w, i, v, pwm = float(p[3]), float(p[4]), float(p[5]), int(p[7])
        except ValueError: continue
        rows += 1; t = time.time() - t0
        if abs(i) > .3 or abs(w) > 1:
            hit.append(t)
        if abs(i) > 1.2:
            print(f'OVER-CURRENT {i:+.2f} A at {t:.2f} s: stopping'); break
        if t - last >= (0.5 if secs <= 5 else 5): last = t; print(f"{t:4.0f} s  command {v:.1f} V pwm {pwm}  speed {w:.1f} rad/s  current {i:+.2f} A", flush=True)
finally:
    for _ in range(3): s.write(b"STOP\n"); s.flush(); time.sleep(.05)
    s.close(); winsound.Beep(500, 600)
print(f"{rows} samples; current or motion in {len(hit)} samples" + (f", first at {hit[0]:.1f} s, last at {hit[-1]:.1f} s" if hit else ""))
