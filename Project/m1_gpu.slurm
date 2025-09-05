#!/bin/bash
#SBATCH --job-name="Milestone1_GPU"
#SBATCH --output="Milestone1_GPU.out"
#SBATCH --error="Milestone1_GPU.err"
#SBATCH --partition=gpuA40x4
#SBATCH --mem=12G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --constraint="projects,perf,nvperf"
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=closest
#SBATCH --account=bche-delta-gpu
#SBATCH -t 00:25:00

module reset
module load cuda

echo -e "job $SLURM_JOBID is starting on `hostname`\n\n"

srun ./m1_gpu 10000 > m1_gpu_10000_NoSharedMemory_oneMapOut_24.out
# srun ./m1_gpu 100 > m1_gpu.out

# With memroy error check, this will make the kernel slower
# srun compute-sanitizer m1_gpu 100 > m1_gpu_test.out

# Nsight-System profiling
# srun nsys profile --stats=true ./m1_gpu > profile_sharedMemory_24.out

# Nsight-comput profiling
# srun ncu --set full -f -o analysis_file_NoSharedMemory_allMapOut_16 ./m1_gpu 100 > gpu_NoSharedMemory_allMapOut_16.out
# srun ncu --set full -f -o analysis_file_NoSharedMemory_oneMapOut_24 ./m1_gpu 100 > gpu_NoSharedMemory_oneMapOut_24.out
# srun ncu --set full -f -o analysis_file_SharedMemory_oneMapOut_22 ./m1_gpu 100 > gpu_SharedMemory_oneMapOut_22.out

# Test Running Time
# { time srun ./m1_gpu 10000 > m1_gpu_10000_NosharedMemory_24.out; } 2> time_gpu_10000_NosharedMemory_24.out

