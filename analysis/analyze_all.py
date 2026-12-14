#!/usr/bin/env python3
"""Builds every table and figure for the final report from the raw result CSVs.

Usage: python3 analyze_all.py <data folder> <output folder>
Each workload's CSVs are combined; a sample's session comes from its 'session' column.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullLocator
from scipy import stats

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
GB_SECOND_USD = 0.0000166667      # AWS published x86 rate, first tier
PER_REQUEST_USD = 0.20 / 1_000_000
ONE_VCPU_MB = 1769
CPU_REPEATS = 10
BLUE, ORANGE, AQUA, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#7a5bd6"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
WL_COLOR = {"cpu": BLUE, "io": ORANGE, "baseline": AQUA}
WL_LABEL = {"cpu": "CPU-bound", "io": "I/O-bound", "baseline": "Baseline"}
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "savefig.dpi": 220,
    "savefig.bbox": "tight", "legend.frameon": False})
RNG = np.random.default_rng(533)
PLAIN = FuncFormatter(lambda v, _: f"{v:g}")


def load():
    frames = []
    for f in sorted(DATA.glob("*.csv")):
        d = pd.read_csv(f)
        if f.name in ("baseline_results_s1.csv", "baseline_session1.csv"):      # November file was tagged session 1
            d["session"] = 1
        frames.append(d)
    raw = pd.concat(frames, ignore_index=True)
    return raw, raw[raw.valid == 1].copy()


def mean_ci(x):
    x = np.asarray(x)
    h = stats.t.ppf(0.975, len(x) - 1) * stats.sem(x)
    return x.mean(), x.mean() - h, x.mean() + h


def pct_ci(x, q, n=4000):
    x = np.asarray(x)
    b = np.percentile(RNG.choice(x, (n, len(x))), q, axis=1)
    return np.percentile(x, q), *np.percentile(b, [2.5, 97.5])


def cost(billed_ms, memory):
    return (billed_ms / 1000 * memory / 1024 * GB_SECOND_USD + PER_REQUEST_USD) * 1000


def memory_axis(ax, mems):
    ax.set_xscale("log", base=2)
    ax.set_xticks(mems, [str(m) for m in mems], rotation=45)
    ax.xaxis.set_minor_locator(NullLocator())


def summary_table(d):
    rows = []
    for (wl, m, st), g in d.groupby(["workload", "memory_mb", "start_type"]):
        row = dict(workload=wl, memory_mb=m, start=st, n=len(g),
                   sessions=",".join(map(str, sorted(g.session.unique()))))
        mu, lo, hi = mean_ci(g.client_ms)
        row.update(client_mean=mu, client_mean_lo=lo, client_mean_hi=hi)
        p, lo, hi = pct_ci(g.client_ms, 50); row.update(client_p50=p, client_p50_lo=lo, client_p50_hi=hi)
        p, lo, hi = pct_ci(g.client_ms, 95); row.update(client_p95=p, client_p95_lo=lo, client_p95_hi=hi)
        row["client_p99"] = np.percentile(g.client_ms, 99) if len(g) >= 100 else np.nan
        if wl != "baseline":
            mu, lo, hi = mean_ci(g.workload_ms)
            row.update(work_mean=mu, work_mean_lo=lo, work_mean_hi=hi,
                       work_p50=g.workload_ms.median(), work_cv=g.workload_ms.std() / mu,
                       cpu_ms_p50=g.cpu_ms.median(),
                       cpu_share_p50=(g.cpu_ms / g.workload_ms).median())
            if wl == "io":
                row["throughput_mib_s_p50"] = (g.bytes_read / 2**20 / (g.workload_ms / 1000)).median()
            else:
                row["throughput_mult_s_p50"] = (CPU_REPEATS * 1000 / g.workload_ms).median()
        if st == "cold":
            row["init_p50"] = g.init_ms.median()
        row["duration_p50"] = g.duration_ms.median()
        row["billed_mean"] = g.billed_ms.mean()
        c = cost(g.billed_ms, m)
        mu, lo, hi = mean_ci(c)
        row.update(cost_per_1000=mu, cost_lo=lo, cost_hi=hi, max_memory_mb=g.max_memory_mb.max())
        rows.append(row)
    return pd.DataFrame(rows)


def session_table(d):
    """Welch t-test and 95% CI of the difference in means between sessions 1 and 2."""
    rows = []
    for (wl, m, st), g in d.groupby(["workload", "memory_mb", "start_type"]):
        col = "client_ms" if wl == "baseline" else "workload_ms"
        a, b = g[g.session == 1][col], g[g.session == 2][col]
        if len(a) < 2 or len(b) < 2:
            continue
        t = stats.ttest_ind(a, b, equal_var=False)
        diff = b.mean() - a.mean()
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        dof = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
        h = stats.t.ppf(0.975, dof) * np.sqrt(va + vb)
        rows.append(dict(workload=wl, memory_mb=m, start=st, metric=col,
                         s1_mean=a.mean(), s2_mean=b.mean(), diff=diff,
                         diff_lo=diff - h, diff_hi=diff + h, pct_change=100 * diff / a.mean(),
                         p_value=t.pvalue))
    return pd.DataFrame(rows)


def fig_cpu_scaling(d, mems):
    w = d[(d.workload == "cpu") & (d.start_type == "warm")]
    fig, ax = plt.subplots(figsize=(7, 3.7))
    work = w.cpu_ms.median()
    ideal = [work * ONE_VCPU_MB / min(m, ONE_VCPU_MB) for m in mems]
    ax.plot(mems, ideal, color=MUTED, linestyle="--", linewidth=1.4,
            label=f"Prediction: {work:.0f} ms of CPU at memory/{ONE_VCPU_MB} of a vCPU")
    for s, col, mk in ((1, BLUE, "o"), (2, PURPLE, "s")):
        g = w[w.session == s].groupby("memory_mb").workload_ms
        if g.ngroups == 0:
            continue
        mu = g.mean(); ci = g.apply(lambda x: mean_ci(x)[2] - x.mean())
        ax.errorbar(mu.index, mu.values, yerr=ci.values, color=col, marker=mk, markersize=5,
                    linewidth=2, capsize=3, label=f"Measured, session {s} (mean, 95% CI)")
    ax.axvline(ONE_VCPU_MB, color=MUTED, linewidth=0.8, linestyle=":")
    ax.annotate("1 full vCPU", (ONE_VCPU_MB, 1), xycoords=("data", "axes fraction"),
                xytext=(4, -12), textcoords="offset points", color=MUTED, fontsize=9)
    ax.set_yscale("log"); ax.yaxis.set_major_formatter(PLAIN)
    memory_axis(ax, mems)
    ax.set(xlabel="Configured memory (MB, log scale)", ylabel="Warm execution time (ms, log scale)",
           title="CPU-bound workload: execution time vs memory")
    ax.legend(fontsize=8.5, loc="lower left")
    fig.savefig(OUT / "fig_cpu_scaling.png"); plt.close(fig)


def fig_cpu_share(d, mems):
    w = d[(d.start_type == "warm") & d.workload.isin(["cpu", "io"])].copy()
    w["share"] = 100 * w.cpu_ms / w.workload_ms
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(mems, [100 * min(1, m / ONE_VCPU_MB) for m in mems], color=MUTED, linestyle="--",
            linewidth=1.4, label=f"CPU Lambda allocates: min(1, memory/{ONE_VCPU_MB}) of a vCPU")
    for wl in ("cpu", "io"):
        g = w[w.workload == wl].groupby("memory_mb").share
        if g.ngroups == 0:
            continue
        med = g.median(); q1 = g.quantile(0.25); q3 = g.quantile(0.75)
        ax.errorbar(med.index, med.values, yerr=[med - q1, q3 - med], color=WL_COLOR[wl],
                    marker="o", markersize=5, linewidth=2, capsize=3,
                    label=f"{WL_LABEL[wl]}: measured CPU utilization (median, IQR)")
    memory_axis(ax, mems)
    ax.set_ylim(0, 110)
    ax.set(xlabel="Configured memory (MB, log scale)", ylabel="CPU time / elapsed time (%)",
           title="CPU utilization of the function during its work")
    ax.legend(fontsize=8.5, loc="upper left")
    fig.savefig(OUT / "fig_cpu_utilization.png"); plt.close(fig)


def fig_io(d, mems):
    w = d[(d.workload == "io") & (d.start_type == "warm")]
    sessions = sorted(w.session.unique())
    fig, ax = plt.subplots(figsize=(7, 3.7))
    x = np.arange(len(mems)); width = 0.36 if len(sessions) > 1 else 0.5
    cols = {1: ORANGE, 2: PURPLE}
    for k, s in enumerate(sessions):
        off = (k - (len(sessions) - 1) / 2) * width
        box = [w[(w.session == s) & (w.memory_mb == m)].workload_ms.values / 1000 for m in mems]
        ax.boxplot(box, positions=x + off, widths=width * 0.8, patch_artist=True,
                   boxprops=dict(facecolor=cols[s], edgecolor=cols[s]),
                   medianprops=dict(color="white", linewidth=1.5), whiskerprops=dict(color=cols[s]),
                   capprops=dict(color=cols[s]),
                   flierprops=dict(marker="o", markersize=3, markerfacecolor=cols[s],
                                   markeredgecolor=cols[s], alpha=0.6))
        ax.plot([], [], color=cols[s], linewidth=6, label=f"Session {s}")
    ax.set_xticks(x, [str(m) for m in mems])
    ax.set(xlabel="Configured memory (MB)", ylabel="Warm download time (s)",
           title="I/O-bound workload: 100 MiB S3 download time")
    ax.set_ylim(bottom=0)
    ax.legend()
    fig.savefig(OUT / "fig_io_time.png"); plt.close(fig)


def fig_io_cold_warm(d, mems):
    io = d[d.workload == "io"].copy()
    io["mibs"] = io.bytes_read / 2**20 / (io.workload_ms / 1000)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for st, col in (("cold", BLUE), ("warm", ORANGE)):
        g = io[io.start_type == st].groupby("memory_mb").mibs
        med, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
        ax.errorbar(med.index, med.values, yerr=[med - q1, q3 - med], color=col, marker="o",
                    markersize=5, linewidth=2, capsize=3,
                    label=f"First download in a new environment ({st} start)" if st == "cold"
                    else "Repeated downloads in the same environment (warm)")
    memory_axis(ax, mems)
    ax.set_ylim(0, 110)
    ax.set(xlabel="Configured memory (MB, log scale)", ylabel="S3 download throughput (MiB/s)",
           title="I/O-bound workload: throughput, both sessions (median, IQR)")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.savefig(OUT / "fig_io_throughput_cold_warm.png"); plt.close(fig)


def fig_cold_warm(d, mems):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    wls = [w for w in ("baseline", "cpu", "io") if w in set(d.workload)]
    x = np.arange(len(wls)); width = 0.36
    for k, (st, col) in enumerate((("cold", BLUE), ("warm", ORANGE))):
        meds, los, his = [], [], []
        for wl in wls:
            v = d[(d.workload == wl) & (d.start_type == st) & (d.memory_mb == ONE_VCPU_MB)].client_ms
            p, lo, hi = pct_ci(v, 50); meds.append(p); los.append(p - lo); his.append(hi - p)
        bars = ax.bar(x + (k - 0.5) * width, meds, width, color=col, edgecolor="white", linewidth=2,
                      yerr=[los, his], capsize=3, ecolor=INK, label=f"{st.title()} start")
        for b, v in zip(bars, meds):
            ax.annotate(f"{v:,.0f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, [WL_LABEL[w] for w in wls])
    ax.set(ylabel="Median client latency (ms)",
           title=f"Cold vs warm client latency at {ONE_VCPU_MB} MB (median, 95% CI)")
    ax.grid(axis="x", visible=False); ax.legend()
    fig.savefig(OUT / "fig_cold_vs_warm_all.png"); plt.close(fig)


def fig_baseline(d, mems):
    """Baseline cold and warm client latency at every memory size, both sessions."""
    b = d[d.workload == "baseline"]
    fig, ax = plt.subplots(figsize=(7, 3.7))
    x = np.arange(len(mems))
    for k, (st, col) in enumerate((("cold", BLUE), ("warm", ORANGE))):
        box = [b[(b.start_type == st) & (b.memory_mb == m)].client_ms.values for m in mems]
        n = len(box[0])
        ax.boxplot(box, positions=x + (k - 0.5) * 0.38, widths=0.3, patch_artist=True,
                   boxprops=dict(facecolor=col, edgecolor=col),
                   medianprops=dict(color="white", linewidth=1.6), whiskerprops=dict(color=col),
                   capprops=dict(color=col),
                   flierprops=dict(marker="o", markersize=3, markerfacecolor=col, markeredgecolor=col, alpha=0.6))
        ax.plot([], [], color=col, linewidth=6, label=f"{st.title()} start ({n} per size)")
    ax.set_yscale("log"); ax.yaxis.set_major_formatter(PLAIN)
    ax.set_yticks([10, 20, 50, 100, 200, 500, 1000])
    ax.set_xticks(x, [str(m) for m in mems])
    ax.set(xlabel="Configured memory (MB)", ylabel="Client latency (ms, log scale)",
           title="Baseline workload: cold vs warm client latency, both sessions")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.savefig(OUT / "fig_baseline_cold_warm.png"); plt.close(fig)


def fig_cold_breakdown(d, mems):
    """Median warm latency next to the median cold latency split into its parts, at 1769 MB."""
    x1 = d[d.memory_mb == ONE_VCPU_MB]
    wls = [w for w in ("baseline", "cpu", "io") if w in set(d.workload)]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    pos = np.arange(len(wls)); width = 0.36
    labelled = set()
    for i, wl in enumerate(wls):
        w = x1[(x1.workload == wl) & (x1.start_type == "warm")].client_ms.median()
        c = x1[(x1.workload == wl) & (x1.start_type == "cold")]
        parts = [("Init Duration (logged)", c.init_ms.median(), BLUE),
                 ("Duration (logged)", c.duration_ms.median(), AQUA),
                 ("Not in Lambda's logs", (c.client_ms - c.init_ms - c.duration_ms).median(), PURPLE)]
        lab = "Warm start, total" if "w" not in labelled else None; labelled.add("w")
        ax.bar(pos[i] - width / 2, w, width, color=ORANGE, edgecolor="white", linewidth=2, label=lab)
        ax.annotate(f"{w:,.0f}", (pos[i] - width / 2, w), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8.5, color=INK)
        bottom = 0
        for name, v, col in parts:
            ax.bar(pos[i] + width / 2, v, width, bottom=bottom, color=col, edgecolor="white", linewidth=2,
                   label=("Cold start: " + name) if name not in labelled else None)
            labelled.add(name); bottom += v
        ax.annotate(f"{bottom:,.0f}", (pos[i] + width / 2, bottom), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(pos, [WL_LABEL[w] for w in wls])
    ax.set(ylabel="Median time (ms)", title=f"Warm vs cold latency and its components at {ONE_VCPU_MB} MB")
    ax.grid(axis="x", visible=False); ax.legend(fontsize=8.5, loc="upper left")
    fig.savefig(OUT / "fig_cold_breakdown.png"); plt.close(fig)


def fig_init(d, mems):
    c = d[d.start_type == "cold"]
    fig, ax = plt.subplots(figsize=(7, 3.3))
    for wl in ("baseline", "cpu", "io"):
        g = c[c.workload == wl].groupby("memory_mb").init_ms
        if g.ngroups == 0:
            continue
        med = g.median(); q1 = g.quantile(0.25); q3 = g.quantile(0.75)
        ax.errorbar(med.index, med.values, yerr=[med - q1, q3 - med], color=WL_COLOR[wl],
                    marker="o", markersize=5, linewidth=2, capsize=3, label=WL_LABEL[wl])
    memory_axis(ax, mems)
    ax.set_ylim(bottom=0)
    ax.set(xlabel="Configured memory (MB, log scale)", ylabel="Init Duration (ms)",
           title="Cold-start initialization time (median, IQR)")
    ax.legend()
    fig.savefig(OUT / "fig_init_duration.png"); plt.close(fig)


def fig_cost(summary, mems):
    w = summary[summary.start == "warm"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for wl in ("cpu", "io", "baseline"):
        g = w[w.workload == wl].sort_values("memory_mb")
        if g.empty:
            continue
        ax.plot(g.memory_mb, g.cost_per_1000 * 100, color=WL_COLOR[wl], marker="o",
                markersize=5, linewidth=2, label=WL_LABEL[wl])
    ax.axvline(ONE_VCPU_MB, color=MUTED, linewidth=0.8, linestyle=":")
    memory_axis(ax, mems)
    ax.set_yscale("log"); ax.yaxis.set_major_formatter(PLAIN)
    ax.set(xlabel="Configured memory (MB, log scale)", ylabel="Cost per 1,000 warm calls (US cents, log)",
           title="Cost per 1,000 warm invocations")
    ax.legend()
    fig.savefig(OUT / "fig_cost.png"); plt.close(fig)


def main():
    raw, d = load()
    mems = sorted(d.memory_mb.unique())
    print("rows", len(raw), "valid", len(d))
    print(d.groupby(["workload", "session"]).size().to_string())
    s = summary_table(d); s.to_csv(OUT / "summary_all.csv", index=False)
    t = session_table(d); t.to_csv(OUT / "session_comparison.csv", index=False)
    fig_cpu_scaling(d, mems); fig_cpu_share(d, mems); fig_io(d, mems)
    fig_cold_warm(d, mems); fig_io_cold_warm(d, mems); fig_cold_breakdown(d, mems); fig_baseline(d, mems); fig_init(d, mems); fig_cost(s, mems)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(s[s.start == "warm"][["workload", "memory_mb", "n", "work_p50", "work_mean_lo", "work_mean_hi",
                                 "work_cv", "cpu_ms_p50", "cpu_share_p50", "client_p50", "cost_per_1000"]].round(4).to_string())
    print(s[s.start == "cold"][["workload", "memory_mb", "n", "client_p50", "client_p95", "init_p50",
                                 "work_p50", "cost_per_1000"]].round(4).to_string())
    print(t.round(4).to_string())


if __name__ == "__main__":
    main()
