#!/bin/bash
# Rebuild the whole dataset. Each step skips anything already downloaded.
set -eo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
echo "== 1. ConvoKit 2000-2023";            $PY step1_convokit.py | tail -8
echo "== 1b. clean";                        $PY step1b_clean.py
echo "== 2. Harvard opinions (our cases)";  $PY step2_cap.py | tail -25
echo "== 2c. fill gaps";                    $PY step2c_fill_gaps.py
echo "== 2b. split merged opinions";        $PY step2b_split.py 2>/dev/null | head -12
echo "== 2d. older opinions 1955-1999";     $PY step2d_older.py | tail -20
echo "== 2b. split older";                  $PY step2b_split.py data/opinions_older.csv data/opinions_older_split.csv 2>/dev/null
echo; echo "ALL DONE"
