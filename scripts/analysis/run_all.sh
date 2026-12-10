#!/bin/bash
# All reported numbers from the planning evaluations: per-episode outcomes (dump_outcomes.py), paired comparisons
# (paired.py), law fits with and without the PushT 64 x 32 point (fit_law.py), tables (tables.py) and figures
# (figures.py). Outcome files of other machines copied to logs/ (outcomes_*.json) are pooled with this one.
# Text output: logs/paper_all_<MMDD_HHMM>.txt; tables: logs/paper_tables.{md,tex,json}; figures: logs/fig_*.{pdf,png}.
# usage: scripts/analysis/run_all.sh
source scripts/env.sh
A=scripts/analysis; L=$CWM_HOME/logs
out=$L/paper_all_$(date +%m%d_%H%M).txt
$PY $A/dump_outcomes.py
export PAIRS_OUTCOMES=$(ls $L/outcomes_*.json 2> /dev/null | tr '\n' ',' | sed 's/,$//')
{
  echo "# $(date '+%a %d %b %H:%M') PAIRS_OUTCOMES=$PAIRS_OUTCOMES"
  $PY $A/paired.py
  $PY $A/fit_law.py
  $PY $A/fit_law.py --exclude pusht:64x32
} > $out 2>&1
$PY $A/tables.py > /dev/null 2>> $out && echo "[run_all] tables -> $L/paper_tables.{md,tex,json}"
$PY $A/figures.py >> $out 2>&1 && echo "[run_all] figures -> $L/fig_{star,main,comp,diff}.{pdf,png}"
echo "[run_all] $out: $(grep -c 'pending' $out) rows with pending seeds; errors: $(grep -c 'Traceback' $out)"
