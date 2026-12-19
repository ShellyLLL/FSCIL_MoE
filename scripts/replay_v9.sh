#!/usr/bin/env bash
# Compare v9 and v10 on the same frozen encoders. Never retrain or write source checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:?Expected the common data root containing CIFAR_100, miniimagenet and CUB_200_2011}
gpu=${2:-0}
for dataset in cifar100 miniimagenet cub200; do
    trainer=$dataset
    case "$dataset" in
        cifar100) path="$root/CIFAR_100" ;;
        miniimagenet) path="$root" ;;
        cub200) path="$root/CUB_200_2011"; trainer=cub200_5shot ;;
    esac
    python main.py --data_cfg "configs/datasets/$dataset.yaml" \
        --train_cfg "configs/trainers/pcdmoe_$trainer.yaml" \
        --replay_v9 "checkpoints/pcmoe_${dataset}_relation_v9" \
        DATASET.ROOT "$path" DEVICE.GPU_ID "$gpu;"
done
