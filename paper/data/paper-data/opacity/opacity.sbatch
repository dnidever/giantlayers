#!/bin/bash
#SBATCH --job-name=glp-opac
#SBATCH --partition=unsafe
#SBATCH --account=group-davidnidever
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --chdir=/home/x51j468/giantlayers-paper-runs/paper-data/opacity
#SBATCH --output=/home/x51j468/giantlayers-paper-runs/paper-data/opacity/opacity-%j.log
. /home/x51j468/giantlayers-atmos/jobs/env.sh
export NUMBA_NUM_THREADS=8 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
PYTHONPATH=/home/x51j468/giantlayers-paper/src $GLA/env/bin/python opacity_checks.py ${CHECKS:-C A B E}
