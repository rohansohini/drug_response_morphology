#!/bin/bash
#SBATCH --account=b1042
#SBATCH --partition=genomics
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=06_basic_shape_features
#SBATCH --output=./logs/06_basic_shape_features_%j.out

module purge
eval "$(conda shell.bash hook)"

cd /gpfs/projects/b1042/GoyalLab/sohini/drug_response_morphology/analyses/06_basic_shape_features
conda activate drug_morpho

# unbuffer stdout so print() shows up in the log in real time
export PYTHONUNBUFFERED=1

mkdir -p logs
python main.py
