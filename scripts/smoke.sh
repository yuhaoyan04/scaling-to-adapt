#!/usr/bin/env bash
# Exercise the registered small MG recipe without downloaded artifacts.
set -euo pipefail
cd "$(dirname "$0")/.."
export WM_ICL_ROOT="$PWD"

device=${1:-cpu}
mkdir -p data/runs
run=$(mktemp -d data/runs/mg-smoke.XXXXXX)
experiment=ISOFLOP_SMOKE_F64T2
seed=2026092880
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}

for split in train validation development; do
    wm-icl generate --experiment-id "$experiment" --split "$split" \
        --jobs 1 --output "$run/$split.npz"
done

wm-icl train --experiment-id "$experiment" --seed "$seed" --device "$device" \
    --train "$run/train.npz" --validation "$run/validation.npz" --output "$run/wm"
wm-icl head --world-model "$run/wm/checkpoint.pt" --seed "$seed" --device "$device" \
    --train "$run/train.npz" --validation "$run/validation.npz" --output "$run/head.pt"
wm-icl predict --world-model "$run/wm/checkpoint.pt" --device "$device" \
    --evaluation-data "$run/development.npz" --context-counts 0 16 \
    --environment-limit 1 --environment-workers 1 --output "$run/prediction.json"
wm-icl navigate --world-model "$run/wm/checkpoint.pt" --distance-head "$run/head.pt" \
    --device "$device" --evaluation-data "$run/development.npz" --context-counts 0 16 \
    --environment-limit 1 --environment-workers 1 --output "$run/navigation.json"

printf 'Smoke results: %s\n' "$run"
