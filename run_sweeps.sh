#!/usr/bin/env bash
# set -euo pipefail

# Default sweeps to run when no YAML paths are passed on the command line.
# Edit this list for your usual batch.
# SWEEPS=(
#   "configs/experiments/sweeps/timefreq_ab_existing.yaml"
#   "configs/experiments/sweeps/timefreq_existing.yaml"
#   "configs/experiments/sweeps/timefreq_sens_existing.yaml"
# )python notebooks/generate_sweep_from_logs.py log/timefreq   --output configs/experiments/sweeps/timefreq_sens_existing.yaml   --name_contains sens   --finetune_data_ids SDUST_Gear SDUST_Bearing
SWEEPS=(
  # "configs/experiments/ablations/timefreq_core_ablation_server.yaml"
  # "configs/experiments/sweeps/timefreq_sweep_server.yaml"
  "configs/experiments/sweeps/timefreq_knn_1p.yaml"
  "configs/experiments/sweeps/timefreq_knn_5shot.yaml"
  "configs/experiments/sweeps/timefreq_knn_10shot.yaml"
)

if [[ "$#" -gt 0 ]]; then
  SWEEPS=("$@")
fi

for sweep in "${SWEEPS[@]}"; do
  if [[ ! -f "$sweep" ]]; then
    echo "Missing sweep config: $sweep" >&2
    exit 1
  fi

  echo "===== Running sweep: $sweep ====="
  python main.py --sweep_config "$sweep"
done

echo "All sweeps finished."
