#!/bin/bash
#SBATCH --account=b1042
#SBATCH --partition=genomics
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=07_shape_by_fate_founders
#SBATCH --output=./logs/07_shape_by_fate_founders_%j.out

module purge
eval "$(conda shell.bash hook)"

cd /gpfs/projects/b1042/GoyalLab/sohini/drug_response_morphology/analyses/07_shape_by_fate_founders
conda activate drug_morpho

# unbuffer stdout so print() shows up in the log in real time
export PYTHONUNBUFFERED=1

mkdir -p logs
python main.py
