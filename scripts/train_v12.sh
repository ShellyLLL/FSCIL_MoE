#!/usr/bin/env bash
# Validate every input before launching the first dataset. Never overwrite a run.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:?Expected the common data root containing CIFAR_100, miniimagenet and CUB_200_2011}
gpu=${2:-0}
mode=${3:-v11}
case "$mode" in v11|scratch|replay) ;; *) echo 'Expected v11, scratch or replay' >&2; exit 2 ;; esac
case "${4:-all}" in
    all) datasets=(cifar100 miniimagenet cub200) ;;
    cifar100|miniimagenet|cub200) datasets=("$4") ;;
    *) echo 'Expected all, cifar100, miniimagenet or cub200' >&2; exit 2 ;;
esac
for dataset in "${datasets[@]}"; do
    input="checkpoints/pcmoe_${dataset}_relation_v11"
    output="checkpoints/pcmoe_${dataset}_relation_v13"
    if [[ $dataset == cifar100 ]]; then output="checkpoints/pcmoe_cifar100_reference_v15"; fi
    if [[ $mode != scratch ]]; then
        last=0
        if [[ $mode == replay ]]; then
            last=8
            if [[ $dataset == cub200 ]]; then last=10; fi
        fi
        for ((i=0; i<=last; ++i)); do
            printf -v file '%s/session_%02d.pth' "$input" "$i"
            if [[ ! -f $file || ! -r $file ]]; then
                echo "Missing $file for mode $mode" >&2
                exit 1
            fi
        done
    fi
    if [[ $mode != replay ]] && compgen -G "$output/session_*.pth" >/dev/null; then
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
    input="checkpoints/pcmoe_${dataset}_relation_v11"
    resume=()
    case "$mode" in
        v11) resume=(--resume "$input/session_00.pth") ;;
        replay) resume=(--replay_v11 "$input") ;;
    esac
    python main.py --data_cfg "configs/datasets/$dataset.yaml" \
        --train_cfg "configs/trainers/pcdmoe_$trainer.yaml" "${resume[@]}" \
        DATASET.ROOT "$path" DEVICE.GPU_ID "$gpu;"
done
