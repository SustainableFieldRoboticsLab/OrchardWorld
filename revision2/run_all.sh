#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
source ./env.sh
export OW_RESULTS="$ROOT/results"
WHAT="${1:-}"
R2="$ROOT/results/revision2"
LOGS="$R2/logs"
SESS="$R2/sessions"
read -r -a GPUS <<< "${OW_RV2_GPUS:-0 1}"
GA="${GPUS[0]}"
GB="${GPUS[1]:-${GPUS[0]}}"
CLW="${OW_RV2_CL_PER_GPU:-4}"
CFW="${OW_RV2_CF_WORKERS:-4}"
SESSIONS="rv2_gpu$GA rv2_gpu$GB rv2_done"

session() {
  local name="$1" f="$SESS/$1.sh"
  mkdir -p "$LOGS" "$SESS"
  {
    echo "#!/bin/bash"
    echo "cd '$ROOT' && source ./env.sh && export OW_RESULTS='$ROOT/results'"
    cat
    echo "echo; echo '[$name finished - this window stays open]'"
  } > "$f"
  if tmux has-session -t "$name" 2>/dev/null; then
    echo "tmux session $name already running - skipped"; return
  fi
  tmux new-session -d -s "$name" -c "$ROOT" "bash '$f'; exec bash"
  echo "started tmux session $name"
}

workers() {
  cat <<EOF
for i in \$(seq $3 $(( $3 + $2 - 1 ))); do
  CUDA_VISIBLE_DEVICES=$1 python -m revision2.closed_loop worker --worker-id \$(( $1 * 10 + i )) --run-token $TOKEN >> "$LOGS/cl_g$1_w\$i.log" 2>&1 &
  sleep 5
done
echo "closed-loop workers $3..$(( $3 + $2 - 1 )) running on GPU $1 (logs: $LOGS/cl_g$1_w*.log)"
EOF
}

uid_me=$(id -u)
killtree() {
  local p="$1" c
  for c in $(pgrep -P "$p" 2>/dev/null); do killtree "$c"; done
  if [ "$(ps -o uid= -p "$p" 2>/dev/null | tr -d ' ')" = "$uid_me" ]; then
    echo "  kill $p  $(ps -o args= -p "$p" | cut -c1-100)"
    kill "$p" 2>/dev/null
  fi
}

case "$WHAT" in
  smoke)
    export OW_RV2_SMOKE=1 OW_RV2_LIMIT=300 CUDA_VISIBLE_DEVICES="$GA"
    set -e
    echo "== 1/5 selftest (score equivalence)"; python -m revision2.selftest
    echo "== 2/5 prep (GBM fit on all training rows, dumps on 300 rows)"; python -m revision2.prep fast
    echo "== 3/5 one 10-s episode of every controller type"; python -m revision2.closed_loop smoke
    echo "== 4/5 two-step counterfactual: 1 batch, 4 trees, 120 s"
    python -m revision2.cf2 worker --worker-id 0 --n-workers 1 --deadline $(( $(date +%s) + 7200 )) \
           --max-batches 1 --frames 7200 --num-envs 4
    python -m revision2.cf2 dataset
    echo "== 5/5 dumps on the two-step counterfactual set"; python -m revision2.prep cf2
    python -m revision2.pack status
    echo
    echo "SMOKE TEST PASSED. Then run:  bash revision2/run_all.sh start"
    ;;
  start)
    echo "GPUs: A=$GA B=$GB; $CLW closed-loop workers per GPU; $CFW counterfactual workers on GPU $GB"
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader 2>/dev/null || true
    CUDA_VISIBLE_DEVICES="$GA" python -m revision2.selftest || { echo "selftest failed - nothing started"; exit 1; }
    python -m revision2.pack retry_failed
    TOKEN=$(date +%Y%m%d_%H%M%S)
    {
      echo "CUDA_VISIBLE_DEVICES=$GA python -m revision2.prep fast 2>&1 | tee -a '$LOGS/prep_fast.log'"
      echo "CUDA_VISIBLE_DEVICES=$GA python -m revision2.nodyn all 2>&1 | tee -a '$LOGS/nodyn.log'"
      echo "CUDA_VISIBLE_DEVICES=$GA python -m revision2.prep nodyn 2>&1 | tee -a '$LOGS/prep_nodyn.log'"
      workers "$GA" "$CLW" 0
      echo "wait; echo 'closed-loop workers on GPU $GA finished'"
    } | session "rv2_gpu$GA"
    {
      cat <<EOF
(
  OW_GPUS=$GB python -m revision2.cf2 collect --hours 3 --workers-per-gpu $CFW
  if python -m revision2.cf2 dataset; then
    python -c "from revision2._common import wait_flags; from owsim.common import logger; wait_flags(['prep_fast', 'prep_nodyn'], logger('cf2'))"
    CUDA_VISIBLE_DEVICES=$GB python -m revision2.prep cf2 || python -c "from revision2._common import set_flag; set_flag('cf2_failed')"
  else
    python -c "from revision2._common import set_flag; set_flag('cf2_failed')"
  fi
) >> "$LOGS/cf2_chain.log" 2>&1 &
CF=\$!
echo "two-step counterfactual chain running (log: $LOGS/cf2_chain.log)"
EOF
      workers "$GB" 2 0
      echo "wait \$CF; echo 'two-step counterfactual chain finished'"
      workers "$GB" $(( CLW - 2 )) 2
      echo "wait; echo 'closed-loop workers on GPU $GB finished'"
    } | session "rv2_gpu$GB"
    echo "python -m revision2.pack wait 2>&1 | tee -a '$LOGS/pack.log'" | session rv2_done
    echo
    echo "All sessions started. Progress:  bash revision2/run_all.sh status"
    echo "Look inside one session:  tmux attach -t rv2_gpu$GA    (leave it running: Ctrl-b d)"
    ;;
  status)
    python -m revision2.pack status
    tmux ls 2>/dev/null | grep rv2_ || echo "(no rv2 tmux sessions running)"
    ;;
  stop)
    for s in $SESSIONS; do
      tmux has-session -t "$s" 2>/dev/null || continue
      echo "stopping $s"
      for pp in $(tmux list-panes -s -t "$s" -F '#{pane_pid}'); do killtree "$pp"; done
      tmux kill-session -t "$s" 2>/dev/null
    done
    ;;
  *)
    echo "usage: [OW_RV2_GPUS='0 1'] bash revision2/run_all.sh smoke|start|status|stop"; exit 2 ;;
esac
