#!/bin/bash
#SBATCH --job-name="ece408-cnn-m3"
#SBATCH --output="ece408-cnn-m3.out"
#SBATCH --error="ece408-cnn-m3.err"
#SBATCH --partition=gpuA40x4
#SBATCH --mem=12G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --constraint="projects"
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=closest
#SBATCH --account=bche-delta-gpu
#SBATCH -t 00:25:00

module reset
module load cuda

echo -e "job $SLURM_JOBID is starting on `hostname`\n\n"

srun ./m3 10000 > m3_req14.out
# srun ncu --set full -f -o analysis_file_req1_test_extra ./m3 100 > m3_req1_test_extra.out
# { time srun ./m3 10000 > m3_req1_test_no_res.out; } 2> totaltime_req1_test_no_res.out

# srun nsys profile --stats=true ./m3 > profile_req1_test_no_res.out