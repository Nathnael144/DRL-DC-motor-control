"""Paired C - F comparison for session CF2. IAE over the full 8 s run; pairs = same reference and round; equal weight per reference."""
import pandas as pd, numpy as np, itertools, os
from scipy import stats
D = os.path.dirname(os.path.abspath(__file__)) + "/../bench_data/CF_counted/"
L = pd.read_csv(D + "run_log.csv"); O = pd.read_csv(os.path.dirname(os.path.abspath(__file__)) + "/run_order_CF.csv")
print("log columns:", list(L.columns)); print("order columns:", list(O.columns)); print("status:", L.status.value_counts().to_dict())
R = []
for _, r in L[L.status == "ok"].iterrows():
    d = pd.read_csv(D + str(r.file).strip()); rc = next(c for c in d if c.startswith("ref")); t = d.time.values; e = (d[rc] - d.speed).values; m = t > 3
    R.append(dict(run=r.run_id, n=int(r.run_id[1:]), c=r.controller, ref=r.reference, IAE=np.trapezoid(abs(e), t), bias=-e[m].mean(), sd=e[m].std(), mean_v=d.final_v[m].mean(), absA=d.current.abs().mean(), gaps=int((np.diff(t) > .015).sum())))
R = pd.DataFrame(R).sort_values("n"); R["round"] = R.groupby(["ref", "c"]).cumcount() + 1
assert len(R) == 48 and R.run.is_unique and (R.groupby(["ref", "c"]).size() == 6).all()
W = R.pivot(index=["ref", "round"], columns="c", values=["IAE", "n"]); P = pd.DataFrame({"C": W["IAE"]["C"], "F": W["IAE"]["F"], "C_first": W["n"]["C"] < W["n"]["F"]}); P["d"] = P.C - P.F
assert (abs(W["n"]["C"] - W["n"]["F"]) == 1).all()
R.to_csv(D + "../CF2_run_scores.csv", index=False); P.to_csv(D + "../CF2_pairs.csv")
print(P.round(2).to_string())
q = stats.t.ppf(.975, 5)
g = P.groupby("ref"); T = g[["C", "F", "d"]].mean(); T["sd_d"] = g.d.std(); T["lo"] = T.d - q*T.sd_d/6**.5; T["hi"] = T.d + q*T.sd_d/6**.5; T["C_wins"] = g.d.apply(lambda x: int((x < 0).sum())); T["pct"] = 100*T.d/T.F; print(T.round(2).to_string())
def overall(X, name):
    k = X.groupby("ref").d; m = k.mean().mean(); v = (k.var()/k.size()); se = v.sum()**.5/len(v); df = v.sum()**2/(v**2/(k.size()-1)).sum(); h = stats.t.ppf(.975, df)*se
    print(f"{name}: C-F = {m:+.2f} [{m-h:+.2f}, {m+h:+.2f}], {100*m/X.groupby('ref').F.mean().mean():+.1f} % of F, p(t)={2*stats.t.sf(abs(m/se), df):.3f}, C lower in {(X.d<0).sum()}/{len(X)}")
overall(P, "Equal weight, 4 references"); overall(P.drop("disturbed_step"), "Without disturbed step")
rng = np.random.default_rng(1); d = P.d.values; s = rng.choice([-1, 1], (200000, len(d))); print("sign-flip p:", np.mean(abs((s*d).mean(1)) >= abs(d.mean()) - 1e-12).round(4))
print("C-first / F-first mean d:", P.groupby("C_first").d.mean().round(2).to_dict(), P.groupby(["ref", "C_first"]).size().to_dict())
print(R.groupby("c")[["IAE", "bias", "sd", "mean_v", "absA", "gaps"]].mean().round(3).to_string()); print("IAE by round:", R.groupby("round").IAE.mean().round(2).to_dict())
