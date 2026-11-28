#!/bin/bash
cd /root/project-raven/vlm-eval/marktest
KEY="$(grep -E '^(export )?OPENAI_API_KEY=' /root/project-raven/.env | head -1 | cut -d= -f2- | tr -d "\"' \r")"
export OPENAI_API_KEY="$KEY"
PY=/root/vlm_eval_venv/bin/python
M=gpt-5.4
P="mark arrows on road"
echo "=== CONTROL: real p01, no arrows exist (correct answer: nothing)"
$PY ../vlm_mark.py --model $M --prompt "$P" --runs 3 --out ctrl_result.json \
  --tile t1:mk_ctrl_t1_clean.png:mk_ctrl_t1_overlay.png:1,2,3,4,5,6,7,8,9,10,11,12 \
  --tile t2:mk_ctrl_t2_clean.png:mk_ctrl_t2_overlay.png:13,14,15,16 \
  --tile t3:mk_ctrl_t3_clean.png:mk_ctrl_t3_overlay.png:17 2>&1 | sed -E 's/sk-[A-Za-z0-9_-]{6,}/sk-***/g'
echo "=== SYNTHETIC: one painted arrow = candidate 14 in tile t2 (correct answer: only 14)"
$PY ../vlm_mark.py --model $M --prompt "$P" --runs 3 --out syn_result.json \
  --tile t1:mk_syn_t1_clean.png:mk_syn_t1_overlay.png:1,2,3,4,5,6,7,8,9,10,11,12 \
  --tile t2:mk_syn_t2_clean.png:mk_syn_t2_overlay.png:13,14,15,16,17 \
  --tile t3:mk_syn_t3_clean.png:mk_syn_t3_overlay.png:18 2>&1 | sed -E 's/sk-[A-Za-z0-9_-]{6,}/sk-***/g'
echo MARK_DONE
