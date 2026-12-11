#!/bin/bash
#SBATCH --job-name=esm2_run                  # Job name
#SBATCH --mail-type=END,FAIL                 # Mail events (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --mail-user=schang@nygenome.org      # Where to send mail  
#SBATCH --partition=gpu                      # Specify pe2 or cpu (ne1) or GPU
#SBATCH --gres=gpu:1
#SBATCH --mem=100G                           # Job memory request. Different units can be specified using the suffix [K|M|G|T]
#SBATCH --cpus-per-task=8                    # Number of cpu per task
#SBATCH --time=12:00:00                      # Time limit
#SBATCH --output=stdout_%j.log               # Standard output and error log
#SBATCH --open-mode=append
#SBATCH --array=0-9

: ' 
Things to change before running script:
1. run_name
2. hyperparameters -> enable choosing hyperparam values via script arguments?
3. python paths

Run inside the /src directory
'

#path to working directory and scripts
work_dir=/gpfs/commons/home/schang/viral-escape-plm
output_dir=${work_dir}/output
plm_python=/gpfs/commons/home/schang/miniconda3/envs/viral-escape/bin/python
datasets=(greaney2020 baum2020 dingens2019 lee2019 doud2018)
# models=(facebook/esm2_t33_650M_UR50D facebook/esm2_t36_3B_UR50D)
models=(Synthyra/ESM2-3B  Synthyra/ESMplusplus_large)
comb_batch=500 #batch size for embedding computation

#compute index for model and dataset
num_models=${#models[@]}
dataset_idx=$((SLURM_ARRAY_TASK_ID / num_models))
model_idx=$((SLURM_ARRAY_TASK_ID % num_models))

dataset=${datasets[$dataset_idx]}
model=${models[$model_idx]}

#load higher version of gcc
module load gcc/11.2.0

#run analysis
$plm_python -m model.esm -d ${dataset} -mo ${model} -cb ${comb_batch}

# # move the stdout log to the result directory
# mv stdout_${SLURM_JOB_ID}.log $output_dir

#sbatch -p gpu --gres=gpu:1  -c 8 --mem=50G run_main.sh

