#!/usr/bin/env bash
# Opt-in candidate. Default to read-only replay on the complete v11 history.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:?Expected the common data root}
gpu=${2:-0}
mode=${3:-replay_v11}
case "$mode" in
    replay_v11|replay_v12|v11|v12) version=${mode#replay_} ;;
    *) echo "Expected replay_v11, replay_v12, v11 or v12" >&2; exit 2 ;;
esac
case "${4:-all}" in
    all) datasets=(cifar100 miniimagenet cub200) ;;
    cifar100|miniimagenet|cub200) datasets=("$4") ;;
    *) echo "Expected all, cifar100, miniimagenet or cub200" >&2; exit 2 ;;
esac
for dataset in "${datasets[@]}"; do
    input="checkpoints/pcmoe_${dataset}_relation_$version"
    output="checkpoints/pcmoe_${dataset}_relation_v13"
    last=0
    if [[ $mode == replay_* ]]; then
        last=8
        if [[ $dataset == cub200 ]]; then last=10; fi
    elif compgen -G "$output/session_*.pth" >/dev/null; then
        echo "Existing run in $output. Refusing to overwrite." >&2
        exit 1
    fi
    for ((i=0; i<=last; ++i)); do
        printf -v file '%s/session_%02d.pth' "$input" "$i"
        if [[ ! -f $file || ! -r $file ]]; then
            echo "Missing $file for mode $mode" >&2
            exit 1
        fi
    done
done
for dataset in "${datasets[@]}"; do
    trainer=$dataset
    case "$dataset" in
        cifar100) path="$root/CIFAR_100" ;;
        miniimagenet) path="$root" ;;
        cub200) path="$root/CUB_200_2011"; trainer=cub200_5shot ;;
    esac
    input="checkpoints/pcmoe_${dataset}_relation_$version"
    resume=(--resume "$input/session_00.pth")
    if [[ $mode == replay_* ]]; then resume=("--$mode" "$input"); fi
    python main.py --data_cfg "configs/datasets/$dataset.yaml" \
        --train_cfg "configs/trainers/pcdmoe_$trainer.yaml" "${resume[@]}" \
        DATASET.ROOT "$path" DEVICE.GPU_ID "$gpu;" \
        TRAINER.BiMC.CHECKPOINT.DIR "checkpoints/pcmoe_${dataset}_relation_v13" \
        TRAINER.BiMC.PCDMOE.PROMPT_TANGENT True
done
