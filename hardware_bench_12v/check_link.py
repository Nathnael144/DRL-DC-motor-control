"""30 s serial-link quality test. Listen-only: sends no voltage (motor stays off).
    python check_link.py            (finds the CH340 Arduino)
    python check_link.py COM8 60    (port, seconds)
Pass = 0 damaged lines and no missing samples. The bench must not be run on a damaged link."""
import re
import subprocess
import sys
import time

import serial
import serial.tools.list_ports as lp

sys.stdout.reconfigure(errors="backslashreplace")
port = sys.argv[1] if len(sys.argv) > 1 else next(p.device for p in lp.comports() if p.vid == 0x1A86)
secs = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
DATA = re.compile(r"^DATA,\d+,-?\d+\.\d{4},-?\d+\.\d{6},-?\d+\.\d{6},-?\d+\.\d{4},[01],\d+,-?\d+$")
s = None
for attempt in range(10):
    try:
        s = serial.Serial(port, 115200, timeout=0.2)
        break
    except serial.SerialException:
        subprocess.run(f"mode {port} BAUD=9600 PARITY=n DATA=8 STOP=1", shell=True, capture_output=True)
        time.sleep(0.3)
if s is None:
    sys.exit(f"could not open {port}")
print(f"opened on attempt {attempt + 1}")
time.sleep(3.0)                      # the Uno reboots when the port opens
s.reset_input_buffer()
s.readline()                         # discard a possibly partial first line
good, bad, ex, t = 0, 0, [], []
t0 = time.time()
while time.time() - t0 < secs:
    line = s.readline().decode("ascii", "replace").strip()
    if not line.startswith("DATA"):
        continue
    if DATA.match(line):
        good += 1
        t.append(int(line.split(",")[1]))
    else:
        bad += 1
        if len(ex) < 5:
            ex.append(line)
s.write(b"STOP\n")
s.close()
missing = sum(max(0, round((b - a) / 10) - 1) for a, b in zip(t, t[1:]) if 0 < b - a < 5000)
print(f"{port}: {good} valid lines, {bad} damaged ({100 * bad / max(1, good + bad):.2f}%), "
      f"{missing} samples missing, in {secs:.0f} s")
if ex:
    print("examples of damaged lines:", ex)
print("LINK OK" if bad == 0 and missing == 0 else "LINK NOT RELIABLE - do not run the bench")
