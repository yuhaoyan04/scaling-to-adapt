#!/usr/bin/env bash
# Rebuild the paper plots backed by the included measurement tables.
set -euo pipefail
cd "$(dirname "$0")/.."
export WM_ICL_ROOT="$PWD"

mkdir -p data/runs
run_dir=$(mktemp -d data/runs/paper-figures.XXXXXX)

python paper/tools/render_icl_evidence.py --output "$run_dir/icl"
python paper/tools/render_primary_scaling_context.py --output "$run_dir/compute"
python paper/tools/render_scaling_current.py --output "$run_dir/prediction"
python paper/tools/render_scaling_appendix.py --output "$run_dir/scaling-appendix"
python paper/tools/render_appendix_layout.py --output "$run_dir/appendix-layout"

printf 'Rebuilt plots: %s\n' "$run_dir"
