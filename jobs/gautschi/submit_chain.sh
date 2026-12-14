#!/bin/bash
# Submits the fine-tuning study as one dependency chain. Run from anywhere on a Gautschi login node,
# after 05_overlay.sh printed OVERLAY_OK and NERFSTUDIO_CLI_OK.
#   mmcv build (1 GPU) -> smoke (1 GPU) -> SplatAD train x10 -> renders x10 -> build -> fine-tune x15 -> detect x16 -> score
# The dhic account has GPU hours only (no CPU allocation), so the two CPU steps also run on one GPU.
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh
mkdir -p "$ECHOGAP_ROOT/logs"
S=(sbatch --parsable -A "$SLURM_ACCOUNT" -p "$GPU_PARTITION" -o "$ECHOGAP_ROOT/logs/%x-%A_%a.out")
CPU1=(--gres=gpu:1 --cpus-per-task=14 --time=01:00:00)
if [ "${SKIP_MMCV_BUILD:-0}" = 1 ]; then JB=""; else JB=$("${S[@]}" 04_build_mmcv.sbatch); fi
J0=$("${S[@]}" ${JB:+--dependency=afterok:$JB} 06_smoke.sbatch)
J1=$("${S[@]}" --dependency=afterok:$J0 --array=0-9 10_train.sbatch)        # SplatAD only
J2=$("${S[@]}" --dependency=afterok:$J1 70_ft_render.sbatch)
J3=$("${S[@]}" --dependency=afterok:$J2 "${CPU1[@]}" --job-name=echogap-ftbuild 71_ft_build.sh)
J4=$("${S[@]}" --dependency=afterok:$J3 72_ft_train.sbatch)
J5=$("${S[@]}" --dependency=afterok:$J4 73_ft_detect.sbatch)
J6=$("${S[@]}" --dependency=afterok:$J5 "${CPU1[@]}" --job-name=echogap-ftscore 74_ft_score.sh)
echo "mmcv=${JB:-skipped} smoke=$J0 train=$J1 render=$J2 build=$J3 finetune=$J4 detect=$J5 score=$J6" | tee "$ECHOGAP_ROOT/logs/chain.txt"
