#!/usr/bin/env bash
# Use the same Base and source manifest as the v9/v10 comparison. Train all real increments.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:?Expected the common data root containing CIFAR_100, miniimagenet and CUB_200_2011}
gpu=${2:-0}
mode=${3:-v9}
case "$mode" in v9|scratch) ;; *) echo 'Expected v9 or scratch' >&2; exit 2 ;; esac
datasets=(cifar100 miniimagenet cub200)
for dataset in "${datasets[@]}"; do
    source_file="checkpoints/pcmoe_${dataset}_relation_v9/session_00.pth"
    output="checkpoints/pcmoe_${dataset}_relation_v11"
    if [[ $mode == v9 && ! -r "$source_file" ]]; then
        echo "Missing $source_file. Use the scratch mode to retrain Base." >&2
        exit 1
    fi
    if compgen -G "$output/session_*.pth" >/dev/null; then
        echo "Existing run in $output. Use main.py --resume for that dataset." >&2
        exit 1
    fi
done
for dataset in "${datasets[@]}"; do
    trainer=$dataset
    case "$dataset" in
        cifar100) path="$root/CIFAR_100" ;;
        miniimagenet) path="$root" ;;
        cub200) path="$root/CUB_200_2011"; trainer=cub200_5shot ;;
    esac
    resume=()
    if [[ $mode == v9 ]]; then
        resume=(--resume "checkpoints/pcmoe_${dataset}_relation_v9/session_00.pth")
    fi
    python main.py --data_cfg "configs/datasets/$dataset.yaml" \
        --train_cfg "configs/trainers/pcdmoe_$trainer.yaml" "${resume[@]}" \
        DATASET.ROOT "$path" DEVICE.GPU_ID "$gpu;"
done
