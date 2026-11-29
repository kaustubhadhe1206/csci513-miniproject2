#!/bin/bash
# Batch job for the MP2 pipeline:  sbatch hpc/mp2.sbatch
# e.g. sbatch --export=ALL,NUM_RUNS=1 hpc/mp2.sbatch
#SBATCH --job-name=mp2-carla
#SBATCH --account=jdeshmuk_786
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=03:00:00
#SBATCH --output=slurm-mp2-%j.out

module load apptainer
module load cuda
module load cudnn
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$CUDA_HOME"

source ~/.bashrc
conda activate ~/.conda/envs/carla-mp2

cd "$SLURM_SUBMIT_DIR"
bash hpc/run_pipeline.sh
