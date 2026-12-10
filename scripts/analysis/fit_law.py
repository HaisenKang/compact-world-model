"""Law fit of the code shape sweep: planning success over K tokens x d numbers, per task.

Reads $CWM_HOME/logs/paper_star.csv (paired.py: pooled test seeds 1-3, n episodes per point) and fits, by weighted
least squares on the logit of the success rate (weights n p (1 - p); p clipped to [0.5 / n, 1 - 0.5 / n]):
  separable  logit p = b0 + bK log2 K + bd log2 d
  budget     logit p = b0 + b log2 (K d)
Prints coefficients with standard errors, the weighted sum of squared errors (chi2) of each model and the drop in
chi2 of the separable model (1 extra parameter; > 3.84 means K and d differ at the 5% level). --exclude TASK:KxD
drops a point; the output is then paper_star_law_excl.json instead of paper_star_law.json. Pure Python.

    python scripts/analysis/fit_law.py [--csv PATH] [--exclude pusht:64x32 ...] [--min-n 96]
"""
import argparse
import csv
import json
import math
import os


def wls(X, y, w):
    """Weighted least squares; returns (coefficients, standard errors, chi2)."""
    k = len(X[0])
    A = [[sum(w[i] * X[i][r] * X[i][c] for i in range(len(y))) for c in range(k)] for r in range(k)]
    b = [sum(w[i] * X[i][r] * y[i] for i in range(len(y))) for r in range(k)]
    inv = invert(A)
    beta = [sum(inv[r][c] * b[c] for c in range(k)) for r in range(k)]
    res = [y[i] - sum(beta[c] * X[i][c] for c in range(k)) for i in range(len(y))]
    chi2 = sum(w[i] * res[i] ** 2 for i in range(len(y)))
    return beta, [math.sqrt(max(0.0, inv[r][r])) for r in range(k)], chi2


def invert(A):
    n = len(A)
    M = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        assert abs(piv) > 1e-12, "singular design (too few points)"
        M[c] = [v / piv for v in M[c]]
        for r in range(n):
            if r != c:
                f = M[r][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return [row[n:] for row in M]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(os.environ.get("CWM_HOME", "."), "logs", "paper_star.csv"))
    ap.add_argument("--exclude", nargs="*", default=[], help="points TASK:KxD left out of the fit")
    ap.add_argument("--min-n", type=int, default=96, help="points with fewer pooled episodes are skipped")
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.csv)) if int(r["n"]) >= a.min_n]
    drop = {tuple(e.split(":")) for e in a.exclude}
    out = {}
    for task in sorted({r["task"] for r in rows}):
        pts = [r for r in rows if r["task"] == task and (task, f"{r['K']}x{r['d']}") not in drop]
        if len(pts) < 4:
            print(f"{task}: {len(pts)} points, too few to fit")
            continue
        y, w, xk, xd, rate = [], [], [], [], []
        for r in pts:
            n, p = int(r["n"]), float(r["rate"])
            p = min(max(p, 0.5 / n), 1 - 0.5 / n)
            y.append(math.log(p / (1 - p)))
            w.append(n * p * (1 - p))
            xk.append(math.log2(int(r["K"])))
            xd.append(math.log2(int(r["d"])))
            rate.append(float(r["rate"]))
        sep, sep_se, chi_s = wls([[1.0, k, d] for k, d in zip(xk, xd)], y, w)
        bud, bud_se, chi_b = wls([[1.0, k + d] for k, d in zip(xk, xd)], y, w)
        out[task] = dict(points=[f"{r['K']}x{r['d']}={100 * float(r['rate']):.1f}% (n={r['n']})" for r in pts],
                         separable=dict(b0=sep[0], bK=sep[1], bK_se=sep_se[1], bd=sep[2], bd_se=sep_se[2], chi2=chi_s,
                                        dof=len(pts) - 3),
                         budget=dict(b0=bud[0], b=bud[1], b_se=bud_se[1], chi2=chi_b, dof=len(pts) - 2),
                         chi2_drop=chi_b - chi_s)
        print(f"== {task} ({len(pts)} points: {', '.join(out[task]['points'])})")
        print(f"  separable: logit p = {sep[0]:+.3f} {sep[1]:+.3f} log2 K (+- {sep_se[1]:.3f}) "
              f"{sep[2]:+.3f} log2 d (+- {sep_se[2]:.3f}); chi2 {chi_s:.2f} on {len(pts) - 3} dof")
        print(f"  budget:    logit p = {bud[0]:+.3f} {bud[1]:+.3f} log2(K d) (+- {bud_se[1]:.3f}); "
              f"chi2 {chi_b:.2f} on {len(pts) - 2} dof")
        print(f"  separable vs budget: chi2 drop {chi_b - chi_s:.2f} (1 dof; > 3.84 = K and d differ at 5%)")
    path = a.csv.replace(".csv", "_law_excl.json" if a.exclude else "_law.json")   # tables.py reads both
    json.dump(dict(exclude=a.exclude, min_n=a.min_n, fits=out), open(path, "w"), indent=2)
    print(f"[law] -> {path}")


if __name__ == "__main__":
    main()
