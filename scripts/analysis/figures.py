"""Result figures from logs/paper_tables.json (tables.py) and the law fits of fit_law.py.

  fig_star   code shape sweep: planning success against numbers per frame (log scale), one panel per task; blue =
             K tokens varied at d = 16, orange = d numbers varied at K = 64 (mean ± SE over the pooled test seeds);
             thin lines = the separable law fit along each arm over the measured range (a task with points excluded
             in paper_star_law_excl.json uses that fit and draws the excluded points as rings); grey dashed line and
             band = the patch model (98,304 numbers per frame, mean ± SE); black diamond = the shape of the main tables.
  fig_main   planning success of the main models per task (dot ± SE), the numbers of tab:main.
  fig_comp   the same for the compression baselines (Perceiver, CLS token, CompACT; ours at the code cost on Wall),
             the numbers of tab:compressors.
  fig_diff   paired differences, ours minus each other model, per task (dot and 95% interval = ±1.96 paired SE), the
             numbers of tab:main-diff.
A dagger marks a number from fewer than 3 test seeds. Writes logs/fig_{star,main,comp,diff}.{pdf,png}.

    python scripts/analysis/figures.py
"""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

LOGS = os.path.join(os.environ.get("CWM_HOME", "."), "logs")
INK, MUTED, RULE, BAND = "#0b0b0b", "#52514e", "#e4e3df", "#efeeea"
BLUE, ORANGE = "#2a78d6", "#eb6834"
TASKS = [("pusht", "PushT"), ("wall", "Wall"), ("point_maze", "PointMaze")]
HEAD = {"pusht": (64, 16), "wall": (64, 8), "point_maze": (16, 4)}
ARMS = [("K tokens varied (d = 16)", BLUE, [(k, 16) for k in (4, 16, 64, 256)]),
        ("d numbers varied (K = 64)", ORANGE, [(64, d) for d in (4, 8, 16, 32)])]
FULL = 288                                  # 3 test seeds x 96 episodes
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.titlesize": 10, "pdf.fonttype": 42})


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def style(ax, axis="y"):
    ax.grid(axis=axis, color=RULE, lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(LOGS, f"{name}.{ext}"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def load_law():
    """{task: (separable fit, excluded (K, d) shapes)}; a task with excluded points takes the fit without them."""
    out = {}
    for name in ("paper_star_law.json", "paper_star_law_excl.json"):
        path = os.path.join(LOGS, name)
        if not os.path.exists(path):
            continue
        js = json.load(open(path))
        excl = {}
        for e in js.get("exclude", []):
            t, shape = e.split(":")
            k, d = shape.split("x")
            excl.setdefault(t, set()).add((int(k), int(d)))
        for t, v in js["fits"].items():
            if not v or "separable" not in v or (name.endswith("_excl.json") and t not in excl):
                continue
            out[t] = (v["separable"], excl.get(t, set()))
    return out


def fig_star(data, law):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
    excluded = []
    for ax, (t, name) in zip(axes, TASKS):
        pr = (data.get("patch") or {}).get(t)
        if pr:
            ax.axhspan(100 * (pr["rate"] - pr["se"]), 100 * (pr["rate"] + pr["se"]), color=BAND, lw=0, zorder=1)
            ax.axhline(100 * pr["rate"], color=MUTED, ls="--", lw=1, zorder=2)
        f, excl = law.get(t, (None, set()))
        for label, color, shapes in ARMS:
            pts = [(k, d, (data["star"].get(f"{t}:{k}x{d}") or {}).get("rate")) for k, d in shapes]
            pts = [(k, d, r) for k, d, r in pts if r]
            if not pts:
                continue
            ax.errorbar([k * d for k, d, _ in pts], [100 * r["rate"] for _, _, r in pts],
                        yerr=[100 * r["se"] for _, _, r in pts], color=color, marker="o", ms=5, lw=2,
                        elinewidth=1, capsize=0, zorder=4, mec="white", mew=0.8)
            for k, d, r in pts:
                if (k, d) in excl:
                    excluded.append(f"{name} {k}×{d}")
                    ax.plot([k * d], [100 * r["rate"]], marker="o", ms=9, mfc="white", mec=color, mew=1.5, ls="",
                            zorder=5)
            fit = [(k, d) for k, d, _ in pts if (k, d) not in excl]
            if f and len(fit) >= 2:
                lo, hi = math.log2(min(k * d for k, d in fit)), math.log2(max(k * d for k, d in fit))
                fixed_d = shapes[0][1] == shapes[-1][1]
                xs = [2 ** (lo + i * (hi - lo) / 64) for i in range(65)]
                ys = []
                for x in xs:
                    k, d = (x / shapes[0][1], shapes[0][1]) if fixed_d else (shapes[0][0], x / shapes[0][0])
                    ys.append(100 * sigmoid(f["b0"] + f["bK"] * math.log2(k) + f["bd"] * math.log2(d)))
                ax.plot(xs, ys, color=color, lw=1, alpha=0.55, zorder=3)
        o = (data.get("ours") or {}).get(t)
        if o:
            k, d = HEAD[t]
            ax.plot([k * d], [100 * o["rate"]], marker="D", ms=6, color=INK, mec="white", mew=0.8, zorder=6, ls="")
        ax.set_xscale("log", base=2)
        ticks = [64, 128, 256, 512, 1024, 2048, 4096]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{x:,}" for x in ticks])
        ax.minorticks_off()
        ax.set_title(name, loc="left", color=INK)
        style(ax)
    axes[0].set_ylabel("planning success (%)")
    fig.supxlabel("numbers per frame, K tokens × d numbers (log scale)", fontsize=9, color=INK)
    handles = [Line2D([], [], color=c, marker="o", lw=2, ms=5, label=lab) for lab, c, _ in ARMS]
    handles += [Line2D([], [], color=MUTED, ls="--", lw=1, label="patch features, 98,304 numbers (± SE)"),
                Line2D([], [], color=INK, marker="D", ls="", ms=6, label="shape used in the paper"),
                Line2D([], [], color=MUTED, lw=1, alpha=0.55, label="law fit (separable)")]
    if excluded:
        handles.append(Line2D([], [], color=MUTED, marker="o", mfc="white", ms=8, mew=1.5, ls="",
                              label="excluded from the fit (" + ", ".join(excluded) + ")"))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.1), fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "fig_star")


MAIN = [("ours", "ours (compressed code)"), ("patch", "patch features"), ("DINO-WM", "DINO-WM"),
        ("released JEPA-WM", "released JEPA-WM"), ("released DINO-WM", "released DINO-WM")]
COMP = [("ours", "ours (compressed code)"), ("Perceiver", "Perceiver resampler"), ("CLS", "CLS token"),
        ("CompACT", "CompACT"), ("ours, code cost", "ours, code cost (Wall)")]


def fig_rates(data, spec, name):
    rows = [(key, lab) for key, lab in spec if any((data.get(key) or {}).get(t) for t, _ in TASKS)]
    vals = [100 * (r["rate"] - r["se"]) for key, _ in rows for t, _ in TASKS for r in [(data.get(key) or {}).get(t)]
            if r]
    lo = max(0, 10 * math.floor((min(vals) - 5) / 10)) if vals else 0
    fig, axes = plt.subplots(1, 3, figsize=(10, 0.42 * len(rows) + 0.9), sharey=True)
    for ax, (t, tname) in zip(axes, TASKS):
        for i, (key, lab) in enumerate(rows):
            r = (data.get(key) or {}).get(t)
            if not r or (key == "ours, code cost" and t != "wall"):     # the code-cost row differs only on Wall
                continue
            color = BLUE if key.startswith("ours") else MUTED
            ax.errorbar([100 * r["rate"]], [i], xerr=[100 * r["se"]], color=color, marker="o", ms=6, lw=0,
                        elinewidth=1.5, capsize=0, zorder=3, mfc="white" if key == "ours, code cost" else color,
                        mew=1.5)
            ax.text(100 * r["rate"], i - 0.3, f"{100 * r['rate']:.1f}" + ("" if r["n"] >= FULL else " †"),
                    ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.set_xlim(lo, 100)
        ax.set_title(tname, loc="left", color=INK)
        style(ax, "x")
        ax.set_xlabel("planning success (%)")
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([lab for _, lab in rows])
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, name)


DIFFS = [("ours - patch", "patch features"), ("ours - DINO-WM", "DINO-WM"), ("ours - released JEPA-WM", "released JEPA-WM"),
         ("ours - released DINO-WM", "released DINO-WM")]
CLIP = 30                                   # fig_diff: points beyond +-CLIP are drawn as arrows at the axis edge


def fig_diff(data):
    diffs = data.get("diff") or {}

    def cell(key, t):                       # the code-cost row differs from "ours" only on Wall
        return None if key.startswith("ours, code cost") and t != "wall" else (diffs.get(key) or {}).get(t)

    rows = [(key, lab) for key, lab in DIFFS if any(cell(key, t) for t, _ in TASKS)]
    if not rows:
        return False
    span = max(100 * (abs(r["d"]) + 1.96 * r["se"]) for key, _ in rows for t, _ in TASKS for r in [cell(key, t)] if r)
    lim = min(5 * math.ceil((span + 3) / 5), CLIP)
    fig, axes = plt.subplots(1, 3, figsize=(10, 0.42 * len(rows) + 1.0), sharey=True)
    for ax, (t, name) in zip(axes, TASKS):
        ax.axvline(0, color=MUTED, lw=1, zorder=1)
        for i, (key, lab) in enumerate(rows):
            r = cell(key, t)
            if not r:
                continue
            d, h = 100 * r["d"], 100 * 1.96 * r["se"]
            txt = f"{d:+.1f}{stars(r['p'])}".replace("-", "−") + ("" if r["n"] >= FULL else " †")
            if abs(d) > lim:                    # off the axis: an arrow at the edge and the value written beside it
                x = math.copysign(lim, d)
                ax.plot([x], [i], marker=">" if d > 0 else "<", ms=7, color=BLUE, ls="", zorder=3, clip_on=False)
                ax.text(x - math.copysign(1.5, d), i - 0.3, txt + " (off scale)", ha="right" if d > 0 else "left",
                        va="bottom", fontsize=7.5, color=INK)
                continue
            ax.plot([max(d - h, -lim), min(d + h, lim)], [i, i], color=BLUE, lw=1.5, zorder=2, solid_capstyle="round")
            ax.plot([d], [i], marker="o", ms=6, color=BLUE, mec="white", mew=0.8, zorder=3, ls="")
            ax.text(d, i - 0.3, txt, ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.set_xlim(-lim, lim)
        ax.set_title(name, loc="left", color=INK)
        style(ax, "x")
        ax.set_xlabel("ours minus model (points, 95% interval)")
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([lab for _, lab in rows])
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, "fig_diff")
    return True


def main():
    data = json.load(open(os.path.join(LOGS, "paper_tables.json")))
    fig_star(data, load_law())
    fig_rates(data, MAIN, "fig_main")
    fig_rates(data, COMP, "fig_comp")
    made = fig_diff(data)
    print(f"[figs] -> {LOGS}/fig_star, fig_main, fig_comp" + (", fig_diff" if made else "") + " (.pdf, .png); "
          "† = fewer than 3 test seeds")


if __name__ == "__main__":
    main()
