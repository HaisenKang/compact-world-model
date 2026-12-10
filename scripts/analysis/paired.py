"""Paired comparisons of planning success, pooled over test seeds 1-3 (4 GPUs x 24 episodes per seed).

M maps every model of the tables to its evaluation runs per task. Two models are paired by episode on each seed where
both have all 96 episodes: difference (b - c) / n, paired SE sqrt(b + c - (b - c)^2 / n) / n and the exact McNemar
p-value, with b, c the discordant counts. Seeds that are not complete on both sides are listed as pending.
Also writes the code shape sweep to $CWM_HOME/logs/paper_star.csv for fit_law.py.

    python scripts/analysis/paired.py
"""
import csv
import glob
import json
import math
import os

WORK = os.environ.get("CWM_WORK", "./work")
BASELINE = os.path.join(os.environ.get("JEPAWM_RESULTS", "./results"), "logs")   # runs named "dinowm:ENV"


def read_outcomes(name, seed):
    """{episode: 1 or 0} of one evaluation run and seed, from the success or failure video of each episode."""
    if name.startswith("dinowm:"):
        base = os.path.join(BASELINE, name.split(":", 1)[1], "simu_env_planning", f"seed{seed}")
    else:
        base = os.path.join(WORK, "evals", name, "simu_env_planning", f"seed{seed}")
    res = {}
    for d in glob.glob(os.path.join(base, "*-base", "ep_*")):
        i = int(d.rsplit("_", 1)[1])
        v = os.path.join(d, "visualisation")
        if os.path.exists(os.path.join(v, "video_agent_goal_succ.mp4")):
            res[i] = 1
        elif os.path.exists(os.path.join(v, "video_agent_goal_fail.mp4")):
            res[i] = 0
    return res


def load_dumps(paths):
    """(run, seed) -> outcomes from files of dump_outcomes.py; per (run, seed) the file with most episodes wins."""
    out = {}
    for path in paths:
        for name, seeds in json.load(open(path)).items():
            for seed, o in seeds.items():
                o = {int(k): v for k, v in o.items()}
                if len(o) > len(out.get((name, int(seed)), {})):
                    out[(name, int(seed))] = o
    return out


# PAIRS_OUTCOMES: comma-separated outcome files of dump_outcomes.py, to pool runs stored on several machines
DUMPED = load_dumps([p for p in os.environ.get("PAIRS_OUTCOMES", "").split(",") if p])


def outcomes(name, seed):
    return DUMPED.get((name, seed)) or read_outcomes(name, seed)


def mcnemar(b, c):
    """Exact two-sided (conditional binomial) and mid-p McNemar p-values."""
    n = b + c
    if n == 0:
        return 1.0, 1.0
    k = min(b, c)
    tail = sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n
    point = math.comb(n, k) / 2 ** n
    return min(1.0, 2 * tail), min(1.0, 2 * tail - point)


TAGS = {1: "", 2: "_s2", 3: "_s3"}
TASKS = ("pusht", "wall", "point_maze")
SHARE = {"pusht": "0.3", "wall": "1.0", "point_maze": "0.3"}
CTAG = {"pusht": "", "wall": "_fcost", "point_maze": "_fixcam"}
HEAD = {"pusht": (64, 16), "wall": (64, 8), "point_maze": (16, 4)}


def runs(base):
    return lambda s: [f"{base}{TAGS[s]}_r4"]


def fixed_pm(base):                         # PointMaze, camera fixed; seed 1's camera is already right
    return lambda s: [f"{base}_fixcam{TAGS[s]}_r4"] + ([f"{base}_r4"] if s == 1 else [])


def pick(names, seed):
    for nm in names:
        o = outcomes(nm, seed)
        if len(o) >= 96:
            return o
    return outcomes(names[0], seed)


def pool(side_a, side_b, seeds=(1, 2, 3)):
    k_a = k_b = n = b = c = 0
    used, pending = [], []
    for seed in seeds:
        oa, ob = pick(side_a(seed), seed), pick(side_b(seed), seed)
        if len(oa) < 96 or len(ob) < 96:
            pending.append(f"{seed}({len(oa)}/{len(ob)})")
            continue
        common = sorted(set(oa) & set(ob))
        k_a += sum(oa[i] for i in common)
        k_b += sum(ob[i] for i in common)
        b += sum(1 for i in common if oa[i] and not ob[i])
        c += sum(1 for i in common if ob[i] and not oa[i])
        n += len(common)
        used.append(str(seed))
    if n == 0:
        return dict(n=0, pending=pending)
    d = (b - c) / n
    se = math.sqrt(max(0.0, b + c - (b - c) ** 2 / n)) / n
    return dict(n=n, a=k_a / n, b_rate=k_b / n, d=d, se=se, b=b, c=c, p=mcnemar(b, c)[0], used=used, pending=pending)


def show(label, side_a, side_b):
    r = pool(side_a, side_b)
    if r["n"] == 0:
        print(f"{label}: pending {' '.join(r['pending'])}")
        return r
    pend = f"; pending {' '.join(r['pending'])}" if r["pending"] else ""
    print(f"{label}: seeds {','.join(r['used'])} (n={r['n']}): A {100 * r['a']:.1f}  B {100 * r['b_rate']:.1f}  "
          f"A-B {100 * r['d']:+.1f} +- {100 * r['se']:.1f}  (b={r['b']}, c={r['c']}, p={r['p']:.3f}){pend}")
    return r


def star_name(task, k, d):
    """Evaluation run of the code shape K x d (distance matching, continued Stage 2) on a task."""
    if (k, d) == (64, 16):
        return {"pusht": "eval_pusht_code_A2_s2ft", "wall": "eval_r2_wall_k64d16_A2_w1.0_5k_s2ft_fcost",
                "point_maze": "eval_point_maze_code_A2_s2ft_fixcam"}[task]
    rnd = "r2" if (k, d) == (64, 32) and task in ("pusht", "point_maze") else "r3"
    return f"eval_{rnd}_{task}_k{k}d{d}_A2_w{SHARE[task]}_5k_s2ft{CTAG[task]}"


# Run names: "_s2ft" = after the lr/10 continuation (without it: the recipe only), "_fcost" = decoded feature cost,
# "_code" = code cost, "_fixcam" = PointMaze camera fixed, "_r4" = 4 GPUs.
M = {
    "ours": {"pusht": runs("eval_pusht_code_A2_s2ft"), "wall": runs("eval_r3_wall_k64d8_A2_w1.0_5k_s2ft_fcost"),
             "point_maze": runs("eval_r3_point_maze_k16d4_A2_w0.3_5k_s2ft_fixcam")},
    "ours, recipe": {"pusht": runs("eval_pusht_code_A2"), "wall": runs("eval_r3_wall_k64d8_A2_w1.0_5k_fcost"),
                     "point_maze": fixed_pm("eval_r3_point_maze_k16d4_A2_w0.3_5k")},
    "patch": {"pusht": runs("eval_pusht_patch_s2ft"), "wall": runs("eval_wall_patch_s2ft"),
              "point_maze": runs("eval_point_maze_patch_s2ft_fixcam")},
    "patch, recipe": {"pusht": runs("eval_pusht_patch"), "wall": runs("eval_wall_patch"),
                      "point_maze": lambda s: ["eval_point_maze_patch_r4"] if s == 1 else
                      [f"eval_point_maze_patch_fixcam_s{s}_r4"]},
    "DINO-WM": {"pusht": runs("eval_dinowm_pusht_s2ft"), "wall": runs("eval_dinowm_wall_s2ft"),
                "point_maze": runs("eval_dinowm_point_maze_s2ft_fixcam")},
    "DINO-WM, recipe": {"pusht": runs("eval_dinowm_pusht"), "wall": runs("eval_dinowm_wall"),
                        "point_maze": runs("eval_dinowm_point_maze_fixcam")},
    "released JEPA-WM": {"pusht": lambda s: [f"jepawm_pusht_s{s}_r4"], "wall": lambda s: [f"jepawm_wall_s{s}_r4"],
                         "point_maze": lambda s: [f"jepawm_pointmaze_fixcam_s{s}_r4"]},
    "released DINO-WM": {"pusht": lambda s: ["dinowm:pusht"], "wall": lambda s: ["dinowm:wall"],
                         "point_maze": lambda s: [f"dinowm_pointmaze_fixcam_s{s}_r4"] +
                         (["dinowm:pointmaze"] if s == 1 else [])},
    "Perceiver": {t: runs(f"eval_r6_{t}_k{HEAD[t][0]}d{HEAD[t][1]}_perc_A2_w{SHARE[t]}_5k_s2ft{CTAG[t]}") for t in TASKS},
    "CLS": {"pusht": runs("eval_cls_pusht_s2ft"), "wall": runs("eval_cls_wall_s2ft"),
            "point_maze": runs("eval_cls_point_maze_s2ft_fixcam")},
    "reconstruction only (B0)": {"pusht": runs("eval_s1x_pusht_B0_5k_s2ft"),
                                 "wall": runs("eval_r6_wall_k64d8_B0_5k_s2ft_fcost"),
                                 "point_maze": runs("eval_r6_point_maze_k16d4_B0_5k_s2ft_fixcam")},
    "one-stage": {"pusht": runs("eval_os_pusht_k64d16"), "wall": runs("eval_os_wall_k64d8"),
                  "point_maze": runs("eval_os_point_maze_k16d4_fixcam")},
    # CompACT has no feature decoder and plans with the code cost on every task
    "CompACT": {"pusht": runs("eval_ct_pusht_s2ft"), "wall": runs("eval_ct_wall_s2ft"),
                "point_maze": runs("eval_ct_point_maze_s2ft_fixcam")},
}
M["ours, code cost"] = {"pusht": M["ours"]["pusht"], "wall": runs("eval_r3_wall_k64d8_A2_w1.0_5k_s2ft_code"),
                        "point_maze": M["ours"]["point_maze"]}
M["one-stage, continued"] = {"pusht": runs("eval_os_pusht_k64d16_s2ft"), "wall": runs("eval_os_wall_k64d8_s2ft"),
                             "point_maze": runs("eval_os_point_maze_k16d4_s2ft_fixcam")}

SECTIONS = [
    ("1. Headline: our code vs the patch model (JEPA-WM architecture) and DINO-WM, same recipe + continuation",
     [("ours", "patch"), ("ours", "DINO-WM"), ("patch", "DINO-WM"), ("ours, recipe", "patch, recipe"),
      ("ours, recipe", "DINO-WM, recipe"), ("ours", "released JEPA-WM"), ("ours", "released DINO-WM")]),
    ("2. Compression baselines: Perceiver at our budget (PointMaze 16x4, Wall 64x8, PushT 64x16), CLS token (384 "
     "numbers), CompACT (16 x 6 FSQ = 96 numbers). CLS and CompACT have no feature decoder: on Wall they plan with the "
     "code cost, so they are also compared with ours at the code cost",
     [("Perceiver", "ours"), ("CLS", "ours"), ("CompACT", "ours"), ("CLS", "ours, code cost"),
      ("CompACT", "ours, code cost"), ("Perceiver", "patch"), ("CLS", "patch"), ("CompACT", "patch")]),
    ("3. Stage 1 objective: reconstruction only vs reconstruction + distance matching (ours)",
     [("reconstruction only (B0)", "ours")]),
    ("4. One-stage model (forecast-driven bottleneck; trained on the recipe only, no continuation) vs the two-stage "
     "code and the patch model under the same recipe (fair), then vs the continued models (reference only)",
     [("one-stage", "ours, recipe"), ("one-stage", "patch, recipe"), ("one-stage, continued", "ours"),
      ("one-stage, continued", "patch"), ("one-stage", "ours"), ("one-stage", "patch")]),
]

STAR_SHAPES = sorted({(k, 16) for k in (4, 16, 64, 256)} | {(64, d) for d in (4, 8, 16, 32)})


def main():
    for title, pairs in SECTIONS:
        print(f"# {title}")
        for a, b in pairs:
            for task in TASKS:
                show(f"{task}: {a} - {b}", M[a][task], M[b][task])

    print("# 5. Star sweep (K at d=16, d at K=64): rate, and difference to the patch model and to 64x16")
    rows = []
    for task in TASKS:
        for k, d in STAR_SHAPES:
            side = runs(star_name(task, k, d))
            vp = show(f"{task} {k}x{d}: star - patch", side, M["patch"][task])
            vc = pool(side, runs(star_name(task, 64, 16))) if (k, d) != (64, 16) else None
            if vp["n"]:
                rows.append(dict(task=task, K=k, d=d, numbers=k * d, compression=round(98304 / (k * d), 1),
                                 n=vp["n"], seeds=" ".join(vp["used"]), rate=round(vp["a"], 4),
                                 se=round(math.sqrt(vp["a"] * (1 - vp["a"]) / vp["n"]), 4),
                                 d_patch=round(vp["d"], 4), se_patch=round(vp["se"], 4), p_patch=round(vp["p"], 4),
                                 d_center=round(vc["d"], 4) if vc and vc["n"] else "",
                                 se_center=round(vc["se"], 4) if vc and vc["n"] else ""))
    out = os.path.join(os.environ.get("CWM_HOME", "."), "logs", "paper_star.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["task"])
        w.writeheader()
        w.writerows(rows)
    print(f"[star] {len(rows)} complete points written to {out}")


if __name__ == "__main__":
    main()
