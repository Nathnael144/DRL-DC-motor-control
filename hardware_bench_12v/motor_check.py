"""Wiring test (not an experiment): short steps in each direction with speed, current and encoder counts. Stops on over-current.
usage: python motor_check.py <port> [volts=4] [seconds=2]"""
import sys, time, serial
port = sys.argv[1]; V = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0; T = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
s = serial.Serial(port, 115200, timeout=.05); t = time.time()
while time.time() - t < 15:
    l = s.readline().decode("ascii", "replace").strip()
    if "zero" in l: print(l); break
try:
    for n, v, d in [("rest", 0, 2), ("forward", V, T), ("stop", 0, 2), ("backward", -V, T), ("stop", 0, 2)]:
        s.write((f"SETV,{v}\n" if v else "STOP\n").encode()); t = time.time(); R = []
        while time.time() - t < d:
            p = s.readline().decode("ascii", "replace").strip().split(",")
            if p[0] == "DATA" and len(p) == 9:
                try: R.append((int(p[1]) / 1000, float(p[3]), float(p[4]), int(p[7]), int(p[8])))
                except ValueError: continue
                if abs(R[-1][2]) > 1.5: print(f"OVER-CURRENT {R[-1][2]:+.2f} A: stopping"); raise SystemExit
        h = R[len(R) // 2:]; w = [r[1] for r in h]
        print(f"{n:9s} {v:+.1f} V pwm {R[-1][3]:3d}: speed {sum(w)/len(w):+6.1f} rad/s (min {min(w):+.1f}, max {max(w):+.1f}), current {sum(r[2] for r in h)/len(h):+.3f} A, "
              f"peak {max(abs(r[2]) for r in R):.2f} A, count rate {(h[-1][4]-h[0][4])/(h[-1][0]-h[0][0]):+.0f}/s", flush=True)
finally:
    for _ in range(3): s.write(b"STOP\n"); s.flush(); time.sleep(.05)
    s.close()
