"""Per-episode outcomes of every planning evaluation stored on this machine, in one file.

Covers every $CWM_WORK/evals/NAME/simu_env_planning/seedS and the released DINO-WM runs ("dinowm:ENV"), and writes
$CWM_HOME/logs/outcomes_HOSTNAME.json = {name: {seed: {episode: 0 or 1}}}. paired.py pools the files listed in
PAIRS_OUTCOMES, so runs stored on different machines can be compared.

    python scripts/analysis/dump_outcomes.py
"""
import glob
import json
import os
import socket
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paired import BASELINE, WORK, read_outcomes  # noqa: E402

out = {}
for d in sorted(glob.glob(os.path.join(WORK, "evals", "*", "simu_env_planning", "seed*"))):
    name, seed = d.split(os.sep)[-3], int(d.rsplit("seed", 1)[1])
    o = read_outcomes(name, seed)
    if o:
        out.setdefault(name, {})[str(seed)] = {str(k): v for k, v in o.items()}
for env in ("wall", "pointmaze", "pusht"):
    for d in glob.glob(os.path.join(BASELINE, env, "simu_env_planning", "seed*")):
        seed, name = int(d.rsplit("seed", 1)[1]), f"dinowm:{env}"
        o = read_outcomes(name, seed)
        if o:
            out.setdefault(name, {})[str(seed)] = {str(k): v for k, v in o.items()}
path = os.path.join(os.environ.get("CWM_HOME", "."), "logs", f"outcomes_{socket.gethostname()}.json")
json.dump(out, open(path + ".tmp", "w"))
os.replace(path + ".tmp", path)
print(f"[outcomes] {len(out)} runs, {sum(len(v) for v in out.values())} run-seeds -> {path}")
