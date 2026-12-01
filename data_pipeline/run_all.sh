#!/bin/bash
# Rebuild the whole dataset from scratch. Every step caches its downloads, so reruns skip finished work.
# The 1955-1999 download (step 2d) is the slow one: 30-60 minutes the first time.
set -eo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python

echo "== 1.  ConvoKit transcripts + votes, 2000-2019";      $PY step1_convokit.py | tail -6
echo "== 1b. clean cases and votes";                         $PY step1b_clean.py | tail -4
echo "== 2.  Harvard opinions for our cases";                $PY step2_cap.py | tail -12
echo "== 2c. fill gaps via S. Ct. citations";                $PY step2c_fill_gaps.py | tail -6
echo "== 2b. split merged opinions";                         $PY step2b_split.py 2>/dev/null | head -8
echo "== 2d. older opinions 1955-1999";                      $PY step2d_older.py | tail -8
echo "== 2b. split older opinions";                          $PY step2b_split.py data/opinions_older.csv data/opinions_older_split.csv 2>/dev/null
echo "== 3.  vindication: majority cites of dissents";       $PY step3_vindication.py | head -8
echo "== 3b. prose mentions of dissents";                    $PY step3b_prose_mentions.py | head -2
echo "== 4.  argued / decided dates";                        $PY step4_dates.py
echo "== 5.  case questions + holdings";                     $PY export_case_info.py data/opinions_split.csv
                                                             $PY export_case_info.py data/opinions_older_split.csv
echo "== 6.  explorer + search index for the agent";         $PY export_explorer.py && $PY export_search_index.py | head -1
echo
echo "ALL DONE"
echo "The labeling sample is NOT rebuilt here: everyone labels labeling/labeling_sample_v1.csv as committed."
