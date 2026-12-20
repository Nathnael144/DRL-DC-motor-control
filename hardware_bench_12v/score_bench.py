"""Score the A-E bench data (protocol sections 3-4). One set of metrics per run; paired within blocks.

    python score_bench.py                       # counted runs in ../bench_data/counted
    python score_bench.py --data <folder>       # any folder with run_log.csv + run CSVs

Conventions (identical for every controller):
* speeds are logged in rad/s; time is the Arduino clock in s from the episode start (first sample ~0.01 s);
* integrals use the trapezoidal rule on the logged samples over the window 0-8 s (first logged sample at about 0.01 s);
  the window edges, also those of the phase windows, are linearly interpolated so every run covers the same window;
* a run is scorable only if status is 'ok', it reaches t >= 7.95 s and no update gap exceeds 50 ms;
* IAE [rad] = int |r - w| dt; E_u [V^2 s] = int u_final^2 dt with u_final the command after final limiting
  (host clip and safety cut) and before physical driver loss; channel efforts = int (requested correction)^2 dt;
* saturation: |u_final| >= 12 V - 0.05 V; RMS current over the whole run.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ARMS = ["A", "B", "C", "D", "E"]
REFS = ["step", "ramp", "sine", "disturbed_step"]
SAT_TOL = 0.05
T_END, MAX_GAP = 7.95, 0.05
PHASES = {  # declared phase windows (s) for the offline contrast and phase IAE
    "step": {"acceleration": (0, 1), "steady": (1, 8)},
    "ramp": {"acceleration": (0, 3), "hold": (3, 8)},
    "sine": {"whole": (0, 8)},
    "disturbed_step": {"acceleration": (0, 1), "steady": (1, 2), "load": (2, 5), "recovery": (5, 8)},
}
COMPARISONS = [("C", "B", "primary"), ("C", "A", ""), ("B", "A", ""), ("C", "D", ""), ("E", "D", "")]
T975_4 = 2.7764451051977987   # t(0.975, df=4) for five paired blocks


def integ(t, y, lo=0.0, hi=8.0):
    """Trapezoid integral of y(t) over [lo, hi] (linear interpolation at both window edges, so every run is
    integrated over exactly the same window; the lower edge cannot be earlier than the first logged sample)."""
    lo, hi = max(lo, float(t[0])), min(hi, float(t[-1]))
    if hi <= lo:
        return np.nan
    tt = np.concatenate([[lo], t[(t > lo) & (t < hi)], [hi]])
    return float(np.trapezoid(np.interp(tt, t, y), tt))


def run_metrics(df: pd.DataFrame, ref: str) -> dict:
    t = df.time.values
    e = np.abs(df.reference.values - df.speed.values)
    u = df.final_v.values
    gaps = np.diff(np.r_[0.0, t])
    m = dict(t_end=t[-1], max_gap_s=gaps.max(), n=len(t),
             IAE=integ(t, e), Eu=integ(t, u ** 2), Eu_delivered=integ(t, df.applied_v.values ** 2),
             E_learned=integ(t, df.learned_v.values ** 2), E_constant=integ(t, df.constant_v.values ** 2),
             E_driver_drop=integ(t, df.driver_drop_v.values ** 2),
             sat_frac=float(np.mean(np.abs(u) >= 12.0 - SAT_TOL)), rms_current=float(np.sqrt(np.mean(df.current ** 2))),
             clip_frac=float(np.mean(df.clip_high.values | df.clip_low.values)),
             mean_interval_ms=1000 * np.nanmean(df.interval_s), max_interval_ms=1000 * np.nanmax(df.interval_s),
             host_cuts=int(df.host_current_cut.sum() + df.host_speed_cut.sum()), fault=int(df.fault.max()))
    for ph, (lo, hi) in PHASES[ref].items():
        if ph != "whole":
            m[f"IAE_{ph}"] = integ(t, e, lo, hi)
    lv = df.learned_v.values
    m.update(res_mean=lv.mean(), res_sd=lv.std(ddof=1), res_frac_above_1p5=float(np.mean(lv > 1.5)))
    return m


def offline_contrast(df: pd.DataFrame, ref: str) -> dict:
    """At each recorded C state: S(u_b + du) - S(u_b + 1.66), S = symmetric +-12 V clip (same order)."""
    S = lambda x: np.clip(x, -12.0, 12.0)  # noqa: E731
    d = S(df.backbone_v.values + df.learned_v.values) - S(df.backbone_v.values + 1.66)
    t = df.time.values
    out = {"all": float(np.mean(np.abs(d))), "frac_identical": float(np.mean(np.abs(d) < 1e-9))}
    for ph, (lo, hi) in PHASES[ref].items():
        m = (t >= lo) & (t < hi)
        out[ph] = float(np.mean(np.abs(d[m]))) if m.any() else np.nan
    return out


def summarise(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return dict(n=0)
    sd = x.std(ddof=1) if n > 1 else np.nan
    half = T975_4 * sd / np.sqrt(n) if n == 5 else np.nan
    return dict(n=n, mean=x.mean(), sd=sd, min=x.min(), max=x.max(), ci95_low=x.mean() - half, ci95_high=x.mean() + half,
                n_negative=int((x < 0).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE.parent / "bench_data" / "counted"))
    ap.add_argument("--order", default=str(HERE / "run_order.csv"))
    a = ap.parse_args()
    data = Path(a.data)
    out = data / "scores"
    out.mkdir(exist_ok=True)
    log = pd.read_csv(data / "run_log.csv", dtype={"run_id": str})
    synthetic = (log.interface == "sim").any()
    tag = "SYNTHETIC (simulated Arduino) - software check only, not results" if synthetic else ""

    # ---------------- per-run metrics
    rows, traces, contrasts = [], {}, []
    for _, r in log.iterrows():
        base = r[["run_id", "attempt", "session", "block_id", "round", "position", "reference", "controller",
                  "status", "actual_order", "supply_V", "temperature_C", "load_on_s", "load_off_s"]].to_dict()
        if not isinstance(r.file, str) or not (data / r.file).exists():
            rows.append({**base, "scorable": False, "why_not": "no data file"})
            continue
        df = pd.read_csv(data / r.file)
        m = run_metrics(df, r.reference)
        ok = r.status == "ok" and m["t_end"] >= T_END and m["max_gap_s"] <= MAX_GAP
        why = "" if ok else (r.status if r.status != "ok" else f"incomplete window (t_end {m['t_end']:.2f} s, max gap {m['max_gap_s']*1000:.0f} ms)")
        rows.append({**base, **m, "scorable": ok, "why_not": why})
        if ok:
            traces[(r.run_id, int(r.attempt))] = df
            if r.controller == "C":
                contrasts.append({"run_id": r.run_id, "block_id": r.block_id, "reference": r.reference,
                                  **offline_contrast(df, r.reference)})
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs_metrics.csv", index=False)

    # completion / fault counts (all attempts)
    comp = log.groupby(["reference", "controller"]).status.value_counts().unstack(fill_value=0)
    comp.to_csv(out / "completion_counts.csv")

    sc = runs[runs.scorable].copy()
    # if a run_id was scored more than once (should not happen), keep the last attempt
    sc = sc.sort_values("attempt").drop_duplicates("run_id", keep="last")

    # ---------------- paired differences within blocks
    pair_rows, summ_rows = [], []
    metrics = ["IAE", "Eu"] + sorted({f"IAE_{p}" for ref in REFS for p in PHASES[ref] if p != "whole"})
    for metric in metrics:
        if metric not in sc.columns or sc[metric].notna().sum() == 0:
            continue
        P = sc.pivot_table(index=["reference", "block_id"], columns="controller", values=metric)
        if P.empty:
            continue
        refmeans = {}
        for x, y, role in COMPARISONS + [("(E-D)", "(C-A)", "interaction")]:
            for ref in REFS:
                if ref not in P.index.get_level_values(0):
                    continue
                Q = P.loc[ref]
                if x == "(E-D)":
                    if not set("ACDE") <= set(Q.columns):
                        continue
                    d = (Q.E - Q.D) - (Q.C - Q.A)
                    comp_name = "(E-D)-(C-A)"
                    base = None
                else:
                    if x not in Q or y not in Q:
                        continue
                    d = Q[x] - Q[y]
                    comp_name = f"{x}-{y}"
                    base = Q[y]
                d = d.dropna()
                if d.empty:
                    continue
                for blk, v in d.items():
                    pair_rows.append(dict(metric=metric, comparison=comp_name, reference=ref, block_id=blk, diff=v))
                s = summarise(d.values)
                s["pct_of_comparator"] = 100 * s["mean"] / base.loc[d.index].mean() if base is not None else np.nan
                summ_rows.append(dict(metric=metric, comparison=comp_name, role=role, reference=ref, **s))
                refmeans.setdefault(comp_name, []).append((s["mean"], s.get("sd", np.nan), s["n"]))
        for comp_name, lst in refmeans.items():
            if len(lst) == 4:
                means = np.array([m for m, _, _ in lst])
                se = np.sqrt(np.nansum([(sd / np.sqrt(n)) ** 2 for _, sd, n in lst])) / 4
                summ_rows.append(dict(metric=metric, comparison=comp_name, role="overall (references weighted equally)",
                                      reference="ALL", n=sum(n for _, _, n in lst), mean=means.mean(),
                                      se_equal_weight=se, ci95_low=means.mean() - 1.96 * se,
                                      ci95_high=means.mean() + 1.96 * se))
    pairs = pd.DataFrame(pair_rows, columns=["metric", "comparison", "reference", "block_id", "diff"])
    summ = pd.DataFrame(summ_rows, columns=["metric", "comparison", "role", "reference", "n", "mean", "sd", "min",
                                            "max", "ci95_low", "ci95_high", "n_negative", "pct_of_comparator",
                                            "se_equal_weight"])
    pairs.to_csv(out / "paired_differences.csv", index=False)
    summ.to_csv(out / "paired_summary.csv", index=False)
    pd.DataFrame(contrasts).to_csv(out / "offline_contrast_C_vs_constant.csv", index=False)

    # ---------------- figures
    colors = dict(A="#4d4d4d", B="#b5541c", C="#1f5fa8", D="#8c6d31", E="#2a9d8f")
    # (1) paired IAE differences by reference
    comps = ["C-B", "C-A", "B-A", "C-D", "E-D", "(E-D)-(C-A)"]
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True)
    for ax, ref in zip(axs, REFS):
        for i, cn in enumerate(comps):
            d = pairs[(pairs.metric == "IAE") & (pairs.comparison == cn) & (pairs.reference == ref)]["diff"]
            ax.scatter(np.full(len(d), i) + np.linspace(-0.12, 0.12, len(d)), d, s=22, color="#1f5fa8", zorder=3)
            if len(d):
                ax.hlines(d.mean(), i - 0.3, i + 0.3, color="k", lw=2, zorder=4)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(range(len(comps)))
        ax.set_xticklabels(comps, rotation=35, ha="right", fontsize=9)
        ax.set_title(ref.replace("_", " "))
        ax.grid(axis="y", alpha=0.3)
    axs[0].set_ylabel("Paired IAE difference [rad]  (negative favours first controller)")
    fig.suptitle(("Paired IAE differences within blocks (dots: blocks; bar: mean)  " + tag).strip(), fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig1_paired_IAE_differences.pdf")
    plt.close(fig)
    # (2) IAE vs whole-command effort
    fig, axs = plt.subplots(1, 4, figsize=(15, 4), sharey=False)
    for ax, ref in zip(axs, REFS):
        for arm in ARMS:
            q = sc[(sc.reference == ref) & (sc.controller == arm)]
            ax.scatter(q.Eu, q.IAE, s=28, color=colors[arm], label=arm)
        ax.set_title(ref.replace("_", " "))
        ax.set_xlabel(r"$E_u=\int u_{final}^2dt$ [V$^2$ s]")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("IAE [rad]")
    axs[0].legend(title="controller", fontsize=8)
    fig.suptitle(("Tracking error versus whole-command effort, every scored run  " + tag).strip(), fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig2_IAE_vs_effort.pdf")
    plt.close(fig)
    # (3) time-aligned traces: representative = run with the median IAE of its controller/reference (declared rule)
    for ref in ("ramp", "disturbed_step"):
        fig, axs = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
        for arm in ARMS:
            q = sc[(sc.reference == ref) & (sc.controller == arm)].sort_values("IAE")
            if q.empty:
                continue
            r = q.iloc[(len(q) - 1) // 2]
            df = traces[(r.run_id, int(r.attempt))]
            axs[0].plot(df.time, df.speed, color=colors[arm], lw=0.8, label=f"{arm} ({r.run_id})")
            axs[1].step(df.time, df.final_v, where="post", color=colors[arm], lw=0.6, alpha=0.8)
            corr = df.learned_v + df.constant_v + df.driver_drop_v
            axs[2].plot(df.time, corr, color=colors[arm], lw=0.8)
            if arm == "A":
                axs[0].plot(df.time, df.reference, "k--", lw=1.2, label="reference")
        if ref == "disturbed_step":
            for ax in axs:
                ax.axvspan(2, 5, color="#e9c46a", alpha=0.2, lw=0)
        axs[0].set_ylabel("speed [rad/s]")
        axs[1].set_ylabel("final command [V]")
        axs[2].set_ylabel("requested correction [V]\n(learned + constant + driver-drop)")
        axs[2].set_xlabel("time [s]")
        axs[0].legend(ncol=3, fontsize=8)
        for ax in axs:
            ax.grid(alpha=0.3)
        fig.suptitle((f"{ref.replace('_', ' ')}: representative runs (median IAE per controller)  " + tag).strip(), fontsize=11)
        fig.tight_layout()
        fig.savefig(out / f"fig3_traces_{ref}.pdf")
        plt.close(fig)

    # ---------------- text summary
    lines = [f"# Bench A-E scores  {tag}".strip(), "",
             f"attempts logged: {len(log)}; scorable runs: {len(sc)} of {log.run_id.nunique()} planned IDs", "",
             "## Completion / outcome counts (all attempts)", comp.to_string(), "",
             "## Paired IAE differences [rad] (test - comparator; negative favours the test controller)"]
    s = summ[(summ.metric == "IAE")]
    if not s.empty:
        cols = [c for c in ["comparison", "role", "reference", "n", "mean", "sd", "min", "max", "ci95_low", "ci95_high",
                            "n_negative", "pct_of_comparator"] if c in s]
        lines.append(s[cols].round(3).to_string(index=False))
    s = summ[(summ.metric == "Eu")]
    if not s.empty:
        lines += ["", "## Paired whole-command effort differences [V^2 s]",
                  s[[c for c in ["comparison", "reference", "n", "mean", "sd", "min", "max"] if c in s]].round(2).to_string(index=False)]
    if contrasts:
        lines += ["", "## Offline contrast at recorded C states: mean |S(u_b+du) - S(u_b+1.66)| [V]",
                  pd.DataFrame(contrasts).groupby("reference").mean(numeric_only=True).round(3).to_string()]
    cc = sc[sc.controller.isin(["C", "E"])]
    if not cc.empty:
        lines += ["", "## Learned residual (C, E): signed mean, SD, fraction > +1.5 V, clipped fraction",
                  cc.groupby(["controller", "reference"])[["res_mean", "res_sd", "res_frac_above_1p5", "clip_frac"]]
                  .mean().round(3).to_string()]
    lines += ["", "Intervals: per reference, t-interval over 5 paired blocks (assumes approximately normal block "
                  "differences); overall, equal-weight mean of reference means with normal approximation.",
              "Five repetitions describe repeatability; they do not establish equivalence without an agreed tolerance."]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:60]))
    print(f"\noutputs in {out}")


if __name__ == "__main__":
    main()
