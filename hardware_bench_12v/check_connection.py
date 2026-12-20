"""Listen-only connection check: opens the port, reads the Arduino for a few seconds, sends PING.
Never sends a voltage command, so the motor stays off."""
import statistics as st
import sys
import time

import serial
sys.stdout.reconfigure(errors="backslashreplace")

port = sys.argv[1] if len(sys.argv) > 1 else "COM3"
import subprocess
s = None
for attempt in range(10):   # CH340 driver on this PC intermittently rejects port settings; 'mode' clears it
    try:
        s = serial.Serial(port, 115200, timeout=0.2)    # opening resets the Uno; firmware starts with the motor stopped
        break
    except serial.SerialException:
        subprocess.run(f"mode {port} BAUD=9600 PARITY=n DATA=8 STOP=1", shell=True, capture_output=True)
        time.sleep(0.3)
if s is None:
    sys.exit(f"could not open {port} after 10 attempts")
print(f"port opened on attempt {attempt + 1}")
t0, lines = time.time(), []
while time.time() - t0 < 4.0:
    l = s.readline().decode("utf8", "replace").strip()
    if l:
        lines.append(l)
s.write(b"PING\n"); s.flush()
t1 = time.time()
while time.time() - t1 < 2.0:
    l = s.readline().decode("utf8", "replace").strip()
    if l:
        lines.append(l)
s.write(b"STOP\n"); s.flush(); s.close()
other = [l for l in lines if not l.startswith("DATA")]
data = [l.split(",") for l in lines if l.startswith("DATA")]
print("messages:", other)
print("DATA lines:", len(data))
ok = True
if not any(l.startswith("READY,host_runtime") for l in other):
    print("CHECK: no READY,host_runtime banner -> is uno_host_runtime.ino the sketch on the board?"); ok = False
if "PONG" not in other:
    print("CHECK: no PONG reply"); ok = False
if data:
    tm = [float(p[1]) for p in data]; dt = [b - a for a, b in zip(tm, tm[1:])]
    w = [float(p[3]) for p in data]; i = [float(p[4]) for p in data]; v = [float(p[5]) for p in data]
    print(f"sample interval: mean {st.mean(dt):.2f} ms, min {min(dt):g}, max {max(dt):g}")
    print(f"speed at rest: min {min(w):.3f} max {max(w):.3f} rad/s")
    print(f"current at rest: mean {st.mean(i):+.4f} A, sd {st.pstdev(i):.4f} A")
    print(f"applied voltage: {sorted(set(v))}, fault flags: {sorted(set(p[6] for p in data))}, "
          f"pwm: {sorted(set(p[7] for p in data)) if len(data[0]) > 7 else 'n/a'}")
    zc = [l for l in other if l.startswith("INFO,current_zero_voltage")]
    print("current-sensor zero:", zc)
    ok &= abs(st.mean(dt) - 10) < 1 and max(abs(x) for x in w) < 0.01 and abs(st.mean(i)) < 0.15
else:
    ok = False
print("CONNECTION OK" if ok else "CONNECTION NEEDS ATTENTION")
