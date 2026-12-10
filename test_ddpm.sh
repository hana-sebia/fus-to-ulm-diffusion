#!/bin/bash
#
# Template SGE submission script for evaluation on a GPU cluster.
# Adapt header directives, module loads and paths to your environment.
#
#$ -S /bin/bash
#$ -l tmem=24G
#$ -l gpu=true
#$ -pe gpu 1
#$ -N test_ddpm
#$ -l h_rt=05:00:00
#$ -j y
#$ -cwd

echo "Host: $(hostname)"
echo "Started: $(date)"

# --- Environment setup (adapt to your cluster) ---
# source /path/to/python/env.source
# source /path/to/cuda.source

# Dependencies (first run only)
# pip install -r requirements.txt

# --- Run evaluation ---
python3 test_ddpm.py \
    --cond_dir data/fus_512_test_grayscale \
    --target_dir data/ulm_512_test_grayscale \
    --ckpt 100 \
    --out_dir reconstruction \
    --results_folder ./results \
    --patch_size 128 \
    --full_height 512 \
    --full_width 512 \
    --overlap 0.5 \
    --metrics_csv results/metrics.csv

echo "Finished: $(date)"
