#!/usr/bin/env bash

#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --mem=32G
#SBATCH --partition=m12
#SBATCH --job-name=fit_telluric
#SBATCH --output=./logs/%x_%j.out
#SBATCH --error=./logs/%x_%j.err

# Numerical parallelism is controlled by NMF_THREADS or runs/harps.py.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NMF_THREADS=${NMF_THREADS:-8}
export PYTHONUNBUFFERED=1

uv run ./runs/fit_telluric.py "$@"
