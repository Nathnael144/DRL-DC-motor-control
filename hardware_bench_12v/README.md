# A-E bench experiment (DC_Motor_Bench_Protocol.docx)

| File | What it does |
|---|---|
| `bench_runtime.py` | The five controllers on top of the July 2026 runtime, unchanged. Adds the constant +1.66 V for arm B and logs every channel |
| `run_order.csv` | 100 counted runs: 5 rounds x 4 references x 5 controllers, Latin-square positions, reference blocks shuffled per round. Made by `make_run_order.py --seed 20261205`. **If the supervisor supplied a run-order CSV, put it here instead (same columns).** |
| `check_connection.py` | Listen-only Arduino check. Sends no voltage |
| `software_check.py` | Pilot software/replay check; writes `software_check_report.txt`. Must end with "0 failure(s)" |
| `run_bench.py` | Runs pilot or counted trials. Resumes automatically; logs every attempt |
| `score_bench.py` | One metric row per run, paired block differences, figures, `summary.md` |
| `sim_arduino.py` | Simulated Arduino for dry runs only (synthetic data) |

Controllers (all with the same LQR, deployed observation scaling, 10 ms, +-12 V, 4 A / 60 rad/s cut):

| ID | Command sent |
|---|---|
| A | clip(u_b) |
| B | clip(u_b + 1.66 V) - also while braking |
| C | clip(u_b + du), du = saved 12 V seed_04 residual SAC-LQR, +-2 V |
| D | clip(sign(u_b)(\|u_b\| + 2 V)), 0 V stays 0 V (Session 3 function) |
| E | clip(sign(u_b+du)(\|u_b+du\| + 2 V)) (Session 3 order) |

## Steps
Run all commands in this folder (`new experiment/bench`).

1. **Connection** (motor stays off):
   ```
   python check_connection.py COM3
   ```
   It must print `CONNECTION OK`: READY/PONG, 10 ms samples, speed 0 and current near 0 at rest.
   Then test the link quality for 30 s (also listen-only):
   ```
   python check_link.py
   ```
   It should print `LINK OK` (0 damaged lines, 0 missing samples). On 5 Dec 2026 a faulty cable/port lost
   bytes in 6-13 % of lines; after changing it the link gave 0-0.4 % (0 % in 3 of 4 tests).
   During runs, `run_bench.py` checks every line: exact firmware format, speed consistent across its
   rad/s, rpm and encoder-count fields, 9-12 ms timing, PWM consistent with voltage, and the echoed voltage
   equal to the command sent. Lines that fail are dropped and counted (`rejected_lines` column); a run with
   more than 1 % rejected lines stops and is logged as an acquisition failure. Only a lost minus sign in the
   current field can pass unnoticed. The port is found automatically (`--port auto`).
   Also check the current sensor in `check_connection.py`: zero voltage about 2.50 V, current about 0 A,
   no fault. A loose ACS712 wire gave 3.1-3.6 V, drifting readings and a false 4 A fault.

2. **Software check**:
   ```
   python software_check.py
   ```
   It must report `0 failure(s)`.

3. **Bench pilot** (stored in `../bench_data/pilot`, never scored):
   ```
   python run_bench.py --session P1 --operator <initials> --pilot --arms A B C D E --refs step
   ```
   After each run it prints:
   - speed sign;
   - the 1.54 rad/s speed step;
   - current at rest;
   - reference timing;
   - B = +1.66 V throughout, C bounded to +-2 V;
   - driver-drop compensation only in D/E;
   - clipping, safety cuts and faults;
   - whether the sent command matches the Arduino echo.

   Then pilot one disturbed step to rehearse the load procedure and the L key:
   ```
   python run_bench.py --session P1 --operator <initials> --pilot --arms A --refs disturbed_step
   ```

4. **Counted trials**. Use a new session ID for each sitting (S1, S2, ...):
   ```
   python run_bench.py --session S1 --operator <initials>
   ```
   - At each block start it asks for the measured supply voltage and the temperature (if available).
   - Before each run it waits for the wheel to be at rest (50 samples at 0 speed), then for Enter.
   - **Disturbed step:** apply the load at 2 s and release it at 5 s with the lab fixture. Press **L** at the actual onset and again at release.
   - **X** aborts the run (motor stops). **Ctrl+C** ends the session; finished runs are kept.
   - Failed acquisitions are kept and can be repeated at once as linked runs. Controller trips (4 A fault) are kept as outcomes.
   - Restarting the command resumes at the next unscored run. Stop at a block boundary where possible.
   - Fixed rest between runs: `--rest 20` s (default).

   Duration: about 30-35 s per run, so about 1 hour per 100 runs, plus prompts.

5. **Score**:
   ```
   python score_bench.py
   ```
   Results go to `../bench_data/counted/scores/` (`summary.md`, CSVs, `fig1`-`fig3`).

## Saved per session
- `session_config_<ID>.json`: model path and sha256, LQR K and nbar, runtime configuration per arm, observation normalisation, references, firmware sha256 and constants, code checksums, software versions.
- `run_log.csv`: planned and actual order, session, block, status/reason, supply voltage, temperature, load marks, rest wait.
- One CSV per attempt. Its columns:
  - time, interval, host loop time;
  - reference, speed, rpm, encoder count/delta, current;
  - raw LQR output and backbone;
  - learned, constant and driver-drop corrections;
  - sum, pre-clip and final command, Arduino echo, PWM, direction;
  - clip and host-cut flags, fault, programmed disturbance flag, operator load marks.

## Known design facts to report
- **Observation scaling:** the policy runs with the previously deployed scaling (8 A, 150 rad/s, 24 V), as the protocol requires. It was trained with 4 A, 43.66 rad/s and 12 V. Observation 6 is the programmed 0/1 load flag; training used a continuous torque ratio.
- **Control period:** training used a 1 ms period; the bench runs at 10 ms.
- **Load:** the disturbance is uncalibrated (manual load). Speed and current are responses, not load measurements.
