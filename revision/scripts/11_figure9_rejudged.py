"""Figure 9 (κmax sweep) from the re-judged NVIDIA Answer Accuracy (November 2026, fixed scoring script).

  python scripts/11_figure9_rejudged.py --out reproduced

The 30 κmax settings share the same 58 answered questions (60 sampled; 2 have no generated answer at any κmax).
Panel A: mean per-question latency; panel B: mean accuracy, both over the same 58 questions. The thin grey
line in B is the original filter (questions with no retrieved text dropped by df.dropna(); 44-55 per κmax).
Writes fig9_kmax_rejudged.csv and figures/Figure9_kmax_sweep_rejudged.{pdf,png}.
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="data/fig9_trials")
ap.add_argument("--inputs", default="data/fig9_inputs")
ap.add_argument("--out", default="reproduced")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
(out / "figures").mkdir(parents=True, exist_ok=True)


def key(q):
    return " ".join(str(q).split()).lower()


rows = []
for sheet, inp in {p.stem: pd.read_csv(p) for p in sorted(Path(a.inputs).glob("*.csv"))}.items():
    r = pd.read_csv(Path(a.runs) / f"{sheet}_trial1.csv")
    assert len(r) == len(inp) and (r.user_input.map(key).values == inp.Question.map(key).values).all(), sheet
    acc, orig = r.nv_accuracy.values, inp.original_filter.values.astype(bool)
    rows.append({"kmax": int(sheet.split("_")[1]), "n_all": int(np.isfinite(acc).sum()), "acc_all": np.nanmean(acc),
                 "n_original_filter": int(np.isfinite(acc[orig]).sum()), "acc_original_filter": np.nanmean(acc[orig]),
                 "n_no_context": int((~orig).sum()), "acc_no_context": np.nanmean(acc[~orig]) if (~orig).any() else np.nan,
                 "latency_all": inp.total_latency_sec.mean(), "latency_original_filter": inp.total_latency_sec[orig].mean()})
s = pd.DataFrame(rows).sort_values("kmax")
s.round(4).to_csv(out / "fig9_kmax_rejudged.csv", index=False)

x, lat, acc, acc_o = s.kmax.to_numpy(), s.latency_all.to_numpy(), s.acc_all.to_numpy(), s.acc_original_filter.to_numpy()
plt.rcParams.update({"pdf.fonttype": 42, "font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 7,
                     "axes.labelsize": 8.8, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
                     "axes.edgecolor": "#9AA5AD", "axes.linewidth": 0.6, "xtick.color": "#3a4750",
                     "ytick.color": "#3a4750", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})
INK, GREY, BLUE, GREEN = "#1F2A33", "#8A96A0", "#2F86D6", "#4FA95A"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E6E9EC", lw=0.5)
    ax.set_axisbelow(True)


fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.42, 2.6), sharex=True,
                             gridspec_kw=dict(hspace=0.22, left=0.17, right=0.975, top=0.93, bottom=0.13))
fits = {}
for ax, y, col, lab in ((a1, lat, BLUE, "Latency (s/question)"), (a2, acc, GREEN, "NVIDIA accuracy")):
    style(ax)
    m, b = np.polyfit(x, y, 1)
    fits[lab] = m
    if ax is a1:  # accuracy rises then plateaus, so no linear trend line in panel B
        ax.plot(x, m * x + b, ls=(0, (3, 2)), color=GREY, lw=0.9, zorder=2)
    ax.plot(x, y, "-o", color=col, lw=1.1, ms=2.8, mfc=col, mec="white", mew=0.5, zorder=4)
    ax.set_ylabel(lab, labelpad=2)
    ax.set_xlim(0, 31)
a2.plot(x, acc_o, color=GREY, lw=0.7, alpha=0.8, zorder=3)
lo, hi = min(acc.min(), acc_o.min()), max(acc.max(), acc_o.max())
pad = (hi - lo) * 0.45
a2.set_ylim(lo - pad, hi + pad * 0.3)
a1.set_ylim(lat.min() - 0.25, lat.max() + 0.45)
a2.set_xticks([1, 5, 10, 15, 20, 25, 30])
a2.set_xlabel(r"$k_{\max}$ (exploration cap)", labelpad=1)
box = dict(boxstyle="round,pad=0.25", fc="white", ec="#D5DADF", lw=0.5)
a1.text(0.03, 0.93, f"slope +{fits['Latency (s/question)']:.3f} s per unit\n{lat[0]:.2f} s → {lat[-1]:.2f} s",
        transform=a1.transAxes, va="top", fontsize=6.3, color=INK, bbox=box, linespacing=1.3)
plat = acc[x >= 5]
a2.text(0.97, 0.06, f"κmax 1: {acc[0]:.3f};  κmax 5–30: {plat.min():.3f}–{plat.max():.3f} (mean {plat.mean():.3f})\n"
        f"grey: questions with retrieved text only (original filter)", ha="right", va="bottom",
        transform=a2.transAxes, fontsize=6.0, color=INK, bbox=box, linespacing=1.3)
for ax, L in ((a1, "A"), (a2, "B")):
    ax.text(-0.19, 1.04, L, transform=ax.transAxes, fontsize=8.5, fontweight="bold", color=INK, va="bottom")
fig.savefig(out / "figures" / "Figure9_kmax_sweep_rejudged.pdf")
fig.savefig(out / "figures" / "Figure9_kmax_sweep_rejudged.png", dpi=300)

m_o = np.polyfit(x, acc_o, 1)[0]
print(s.round(4).to_string(index=False))
print(f"\nall 58: mean {acc.mean():.4f} ± {acc.std(ddof=1):.4f} (SD over kmax), kmax1 {acc[0]:.4f}, kmax30 {acc[-1]:.4f}, "
      f"slope {fits['NVIDIA accuracy']:.6f}; latency {lat[0]:.2f}-{lat[-1]:.2f} s, slope {fits['Latency (s/question)']:.4f}")
print(f"original filter: mean {acc_o.mean():.4f} ± {acc_o.std(ddof=1):.4f}, slope {m_o:.6f}")
