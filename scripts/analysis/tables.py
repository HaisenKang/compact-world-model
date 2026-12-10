"""Result tables, LaTeX (booktabs) and markdown, from the pooled per-episode outcomes of paired.py.

  rate   successes over every complete test seed of a model (96 episodes each), SE = sqrt(p (1 - p) / n);
  delta  paired difference on the seeds both models completed, paired SE and exact McNemar p (as paired.py);
         stars: * p < 0.05, ** p < 0.01, *** p < 0.001.
A cell with fewer than 3 complete seeds is marked with a dagger and its seeds; a missing cell is "--".
Writes $CWM_HOME/logs/paper_tables.{tex,md,json} and prints the markdown. The law-fit tables come from
logs/paper_star_law.json and logs/paper_star_law_excl.json (fit_law.py) when present.

    PAIRS_OUTCOMES=logs/outcomes_HOST1.json,logs/outcomes_HOST2.json python scripts/analysis/tables.py
"""
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paired as P  # noqa: E402

TASKS = P.TASKS
TNAME = {"pusht": "PushT", "wall": "Wall", "point_maze": "PointMaze"}
HOME = os.environ.get("CWM_HOME", ".")
FULL = 288                                   # 3 seeds x 96 episodes
OURS_SHAPE = {t: f"{k} x {d}" for t, (k, d) in P.HEAD.items()}

# label, model key in paired.M, latent per frame
MAIN = [("Ours (compressed code)", "ours", None),
        ("Patch features, JEPA-WM architecture", "patch", "256 x 384"),
        ("DINO-WM", "DINO-WM", "256 x 384"),
        ("Released JEPA-WM checkpoint", "released JEPA-WM", "256 x 384"),
        ("Released DINO-WM checkpoint", "released DINO-WM", "256 x 384")]
MAIN_DIFFS = [("ours", "patch"), ("ours", "DINO-WM"), ("patch", "DINO-WM"), ("ours", "released JEPA-WM"),
              ("ours", "released DINO-WM")]
RECIPE = [("Ours (compressed code)", "ours, recipe"), ("Patch features", "patch, recipe"),
          ("DINO-WM", "DINO-WM, recipe"), ("One-stage (forecast-driven bottleneck)", "one-stage")]
RECIPE_DIFFS = [("one-stage", "ours, recipe"), ("one-stage", "patch, recipe"), ("ours, recipe", "patch, recipe"),
                ("ours, recipe", "DINO-WM, recipe")]
# CLS and CompACT have no feature decoder, so on Wall they plan with the code cost; there they are also compared with
# ours planned with the code cost ("same cost").
COMPRESSORS = [("Ours: registers + distance matching", "ours", None),
               ("Perceiver resampler (same budget)", "Perceiver", None),
               ("CLS token", "CLS", "1 x 384"),
               ("CompACT tokenizer on our input", "CompACT", "16 x 6 (FSQ)")]
SAME_COST = ("CLS", "CompACT")
LABEL = {"ours": "Ours", "patch": "Patch", "DINO-WM": "DINO-WM", "CompACT": "CompACT",
         "ours, code cost": "Ours, code cost on Wall", "released JEPA-WM": "released JEPA-WM",
         "released DINO-WM": "released DINO-WM", "ours, recipe": "Ours (recipe)", "patch, recipe": "Patch (recipe)",
         "DINO-WM, recipe": "DINO-WM (recipe)", "one-stage": "One-stage (recipe)",
         "one-stage, continued": "One-stage (continued)"}


def rate(side):
    k = n = 0
    used = []
    for s in (1, 2, 3):
        o = P.pick(side(s), s)
        if len(o) >= 96:
            k, n = k + sum(o.values()), n + len(o)
            used.append(s)
    if not n:
        return None
    p = k / n
    return dict(n=n, rate=p, se=math.sqrt(p * (1 - p) / n), seeds=used)


def delta(side_a, side_b):
    r = P.pool(side_a, side_b)
    return r if r["n"] else None


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def fmt_rate(r):
    if r is None:
        return "--"
    s = f"{100 * r['rate']:.1f} ± {100 * r['se']:.1f}"
    return s + (f" †({','.join(map(str, r['seeds']))})" if r["n"] < FULL else "")


def fmt_delta(r):
    if r is None:
        return "--"
    return f"{100 * r['d']:+.1f} ± {100 * r['se']:.1f}{stars(r['p'])}" + (" †" if r["n"] < FULL else "")


def diff_label(a, b):
    return f"{LABEL[a]} − {LABEL[b]}"


def to_tex(s):
    """Plain cell or caption text -> LaTeX (the only place LaTeX markup is made)."""
    s = s.replace("%", "\\%").replace(" ± ", "\\,$\\pm$\\,").replace("±", "$\\pm$").replace(" − ", " $-$ ")
    s = re.sub(r"\*{1,3}", lambda m: "$^{" + m.group(0) + "}$", s)
    s = re.sub(r" †\(([0-9,]+)\)", lambda m: "$^\\dagger${\\scriptsize (" + m.group(1) + ")}", s)
    s = s.replace(" †", "$^\\dagger$")
    s = s.replace(" x ", " $\\times$ ").replace("×", "$\\times$").replace("chi2", "$\\chi^2$")
    return re.sub(r"(?<![\w$-])-(?=\d)", "$-$", s)        # a minus sign, not a hyphen


def table(caption, label, header, rows, tex):
    if tex:
        cols = "l" + "c" * (len(header) - 1)
        out = ["\\begin{table}[t]", "\\centering", "\\small", "\\caption{" + to_tex(caption) + "}",
               "\\label{" + label + "}", "\\begin{tabular}{" + cols + "}", "\\toprule",
               " & ".join(map(to_tex, header)) + " \\\\", "\\midrule"]
        out += [" & ".join(map(to_tex, r)) + " \\\\" for r in rows]
        out += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
        return "\n".join(out)
    md = lambda x: x.replace(" x ", "×")  # noqa: E731
    out = [f"**{md(caption)}**", "", "| " + " | ".join(map(md, header)) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(map(md, r)) + " |" for r in rows]
    return "\n".join(out + [""])


def build():
    """Returns [(caption, label, header, rows)] and the numbers behind them."""
    data, tabs, diffs = {}, [], {}
    th = [TNAME[t] for t in TASKS]

    def rates(key):
        data[key] = {t: rate(P.M[key][t]) for t in TASKS}
        return data[key]

    def deltas(a, b):
        diffs[f"{a} - {b}"] = {t: delta(P.M[a][t], P.M[b][t]) for t in TASKS}
        return diffs[f"{a} - {b}"]

    rows = []
    for lab, key, lat in MAIN:
        rr = rates(key)
        rows.append([lab, lat or " / ".join(OURS_SHAPE[t] for t in TASKS)] + [fmt_rate(rr[t]) for t in TASKS])
    tabs.append(("Planning success (%) on the test seeds (3 x 96 episodes per task); every model is trained with our "
                 "recipe plus the continuation (lr/10) unless released. Mean ± SE.",
                 "tab:main", ["Model", "Latent per frame"] + th, rows))
    rows = [[diff_label(a, b)] + [fmt_delta(dd[t]) for t in TASKS] for a, b in MAIN_DIFFS for dd in [deltas(a, b)]]
    tabs.append(("Paired differences in success (points) on the same test episodes: paired SE and exact McNemar test "
                 "(* p < 0.05, ** p < 0.01, *** p < 0.001).", "tab:main-diff", ["Comparison"] + th, rows))

    rows = []
    for lab, key in RECIPE:
        rr = rates(key)
        rows.append([lab] + [fmt_rate(rr[t]) for t in TASKS])
    rows += [[diff_label(a, b)] + [fmt_delta(dd[t]) for t in TASKS] for a, b in RECIPE_DIFFS for dd in [deltas(a, b)]]
    rr = rates("one-stage, continued")
    rows.append(["One-stage, continued (reference)"] + [fmt_rate(rr[t]) for t in TASKS])
    tabs.append(("Recipe only (no continuation): the one-stage model against the two-stage code and the patch model "
                 "trained the same way. Success (%) and paired differences (points).",
                 "tab:onestage", ["Model / comparison"] + th, rows))

    rows = []
    for lab, key, lat in COMPRESSORS:
        rr = rates(key)
        dd = deltas(key, "ours") if key != "ours" else {}
        ds = deltas(key, "ours, code cost") if key in SAME_COST else {}
        cells = []
        for t in TASKS:
            c = fmt_rate(rr[t])
            if key != "ours" and dd.get(t):
                c += f" ({fmt_delta(dd[t])}" + (f"; same cost {fmt_delta(ds[t])}" if t == "wall" and ds.get(t) else "")
                c += ")"
            cells.append(c)
        rows.append([lab, lat or " / ".join(OURS_SHAPE[t] for t in TASKS)] + cells)
    rr = rates("ours, code cost")
    rows.append(["Ours planned with the code cost (Wall reference)", OURS_SHAPE["wall"]] +
                [fmt_rate(rr[t]) if t == "wall" else "--" for t in TASKS])
    tabs.append(("Compression baselines: success (%) and, in parentheses, the paired difference to ours (points). "
                 "Perceiver at our budget (PushT 64 x 16, Wall 64 x 8, PointMaze 16 x 4). CLS and CompACT have no "
                 "feature decoder, so on Wall they plan with the code cost; same cost = difference to ours planned with "
                 "the code cost.", "tab:compressors", ["Compressor", "Latent per frame"] + th, rows))

    rr = rates("reconstruction only (B0)")
    dd = deltas("reconstruction only (B0)", "ours")
    rows = [["Ours: reconstruction + distance matching"] + [fmt_rate(data["ours"][t]) for t in TASKS],
            ["Reconstruction only (B0)"] + [fmt_rate(rr[t]) + (f" ({fmt_delta(dd[t])})" if dd.get(t) else "")
                                            for t in TASKS]]
    tabs.append(("Stage 1 objective at our code size: success (%) and, in parentheses, the paired difference to ours "
                 "(points).", "tab:b0", ["Stage 1 objective"] + th, rows))

    rows, star = [], {}
    for k, d in P.STAR_SHAPES:
        cells = []
        for t in TASKS:
            side = P.runs(P.star_name(t, k, d))
            r, dp = rate(side), delta(side, P.M["patch"][t])
            star[f"{t}:{k}x{d}"] = dict(rate=r, d_patch=dp)
            cells.append(fmt_rate(r) + (f" ({fmt_delta(dp)})" if dp else ""))
        rows.append([f"{k} x {d}", f"{k * d:,}", f"{98304 / (k * d):,.0f}×"] + cells)
    data["star"] = star
    tabs.append(("Code shape sweep (K tokens x d numbers per frame): success (%) and, in parentheses, the paired "
                 "difference to the patch model (98,304 numbers per frame).",
                 "tab:star", ["K x d", "Numbers", "Compression"] + th, rows))

    for name, tag in (("paper_star_law.json", "all points"), ("paper_star_law_excl.json", "PushT 64 x 32 excluded")):
        path = os.path.join(HOME, "logs", name)
        if not os.path.exists(path):
            continue
        fits = json.load(open(path))["fits"]
        rows = []
        for t in TASKS:
            f = fits.get(t)
            if f:
                s, b = f["separable"], f["budget"]
                rows.append([TNAME[t], f"{s['bK']:+.2f} ± {s['bK_se']:.2f}", f"{s['bd']:+.2f} ± {s['bd_se']:.2f}",
                             f"{b['b']:+.2f} ± {b['b_se']:.2f}", f"{f['chi2_drop']:.1f}"])
        data[f"law {tag}"] = fits
        tabs.append((f"Law fit on the code shape sweep ({tag}), weighted least squares on the logit of success: "
                     "separable b0 + bK log2 K + bd log2 d vs budget b0 + b log2(K d); a chi2 drop above 3.84 means "
                     "K and d differ at the 5% level.", "tab:law-" + ("excl" if "excl" in name else "all"),
                     ["Task", "bK", "bd", "b (budget)", "chi2 drop"], rows))
    data["diff"] = diffs
    return tabs, data


def main():
    sys.stdout.reconfigure(encoding="utf-8")       # the cells use ± † × −
    tabs, data = build()
    md = "\n".join(table(*t, tex=False) for t in tabs)
    tex = "\n".join(table(*t, tex=True) for t in tabs)
    logs = os.path.join(HOME, "logs")
    open(os.path.join(logs, "paper_tables.md"), "w", encoding="utf-8").write(md)
    open(os.path.join(logs, "paper_tables.tex"), "w", encoding="utf-8").write(
        "% generated by scripts/analysis/tables.py; needs \\usepackage{booktabs}\n" + tex)
    json.dump(data, open(os.path.join(logs, "paper_tables.json"), "w"), indent=1)
    print(md)
    print(f"[tables] -> {logs}/paper_tables.{{md,tex,json}}")


if __name__ == "__main__":
    main()
