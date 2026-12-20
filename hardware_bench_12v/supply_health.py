"""Supply check from the logs (no voltmeter in the loop). In the last 2 s of every run the wheel is unloaded and, for all
references except the sine, the reference is 250 rpm. With a healthy 12 V supply the LQR alternates between +12 and -12 V,
so the mean command is small; as the supply sags, the mean command needed for the same speed rises to +12 V."""
import sys
from pathlib import Path
import pandas as pd
def health(d):
    m = d[(d.time > 6) & (d.time < 8)]
    return dict(cmd_mean_V=round(m.final_v.mean(), 2), full_fwd=round((m.final_v > 11.9).mean(), 2), speed_deficit=round((m.reference - m.speed).mean(), 2))
if __name__ == "__main__":
    D = Path(sys.argv[1]); l = pd.read_csv(D / "run_log.csv", dtype=str); l = l[l.status == "ok"]
    r = pd.DataFrame([dict(run_id=x.run_id, controller=x.controller, reference=x.reference, start=x.start_time, **health(pd.read_csv(D / x.file))) for x in l.itertuples()])
    r.to_csv(D / "supply_health.csv", index=False); print(r.drop(columns="start").assign(t=r.start.str[11:16]).to_string(index=False))
