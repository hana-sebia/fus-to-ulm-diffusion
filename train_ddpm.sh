#!/bin/bash
#
# Template SGE submission script for training on a GPU cluster.
# Adapt header directives, module loads and paths to your environment.
#
#$ -S /bin/bash
#$ -l tmem=24G
#$ -l gpu=true
#$ -pe gpu 1
#$ -N train_ddpm
#$ -l h_rt=50:00:00
#$ -j y
#$ -cwd

echo "Host: $(hostname)"
echo "Started: $(date)"

# --- Environment setup (adapt to your cluster) ---
# source /path/to/python/env.source
# source /path/to/cuda.source

# Dependencies (first run only)
# pip install -r requirements.txt

# --- Run training ---
python3 main.py

echo "Finished: $(date)"
