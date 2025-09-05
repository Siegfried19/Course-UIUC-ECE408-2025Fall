# Milestone 2: Profiling and Tuning Convolution Kernels
***Deadline: July 29, 2025 8PM***

In this second milestone, you will build upon the **basic CPU convolution and GPU convolution** you completed in Milestone 1. Your tasks now include **profiling** those implementations and make **data-driven** decisions based on your profiling results.

Before starting Milestone 2, please watch the recorded profiling lecture available [here](https://www.youtube.com/watch?v=F_BazucyCMw).

## Table of Contents
- [Overview and Deliverables](#overview-and-deliverables)
- [Setup](#setup)
- [1. Profiling Basic CPU Convolution](#1-profiling-basic-cpu-convolution)
- [2. Profiling Basic GPU Convolution](#2-profiling-basic-gpu-convolution)
- [3. Sweep Through Various Parameters](#3-sweep-through-various-parameters)
- [4. Submitting Milestone 2 Report for Grading](#4-submitting-milestone-2-report-for-grading)
- [Rubric](#rubric)
- [Appendix](#appendix)

## Overview and Deliverables

For Milestone 2, you will:

1. **Profile** the CPU convolution using `gprof`.
2. **Profile** the GPU convolution using Nsight tools (`nsys` and `ncu`).
3. **Sweep** various parameters to find best kernel configurations.

### Deliverables
| Deliverable | Description                                                                      |
| ----------- | -------------------------------------------------------------------------------- |
| **Report**  | See [Submitting Milestone 2 for Grading](#4-submitting-milestone-2-for-grading). |

We don't collect code through Gtihub this time, see [Submitting Milestone 2 for Grading](#4-submitting-milestone-2-for-grading) for further details.

## Setup

1. **Pull the latest project updates** (if any) into your local repository.  
2. To compile, run:  
   ```bash
   ./run.sh build
   ```
   This will compile everything, including a binary for this milestone.
3. To execute your code, run (or edit the `.slurm` script to run):
   ```bash
   sbatch m2.slurm
   ```
4. To clean, run:
   ```bash
   ./run.sh clean
   ```
   This removes all compiled artifacts.

**Important:** If you are on a cluster (like Delta), use the appropriate Slurm commands (`srun`, `sbatch`) rather than running locally.

## Why Are We Profiling?

In Milestone 2, we’re no longer just implementing convolution — we’re making it faster and more efficient. Profiling is the first step in optimization.

Profiling answers:
- Where is the program spending time?
- Are there bottlenecks like memory latency or thread divergence?
- Which kernels are inefficient or misconfigured?
- How does changing parameters (block size, tile size, etc.) affect performance?

By understanding the program’s runtime behavior, you can make data-driven decisions — instead of guessing.

## 1. Profiling Basic CPU Convolution

In Milestone 1, you wrote a CPU implementation in a file similar to `cpu-new-forward.cc` (the function `conv_forward_cpu`). Now, you will **profile** that CPU version.

1. Compile with `-pg` flag in `run.sh`. Edit the following line.

    Original:
    ```bash
    cmake ./project/ && make -j8
    ```

    Updated:
    ```bash
    cmake -DCMAKE_CXX_FLAGS=-pg ./project/ && make -j8
    ```
2. Use Gprof to profile your CPU implementation for batch size of 1k.

    You will use `gprof` to profile the execution of your CPU forward convolution implementation.

    Compiling and linking your `cpu-new-forward.cc` with the `-pg` flag in the file `run.sh` will create a `gmon.out` artifact containing profile information when the binary `m1_cpu` is executed.  To analyze this information in human readable form, modify `m1_cpu.slurm` and modify the line to redirect `gprof` output as `outfile`.

        srun ./m1_cpu 1000 && gprof -Q ./m1_cpu gmon.out > outfile

    By default, `gprof` prints both a flat profile and a call graph (see "Interpreting gprof's Output" in the [GNU gprof Documentation](https://sourceware.org/binutils/docs/gprof/index.html)).  With the `-Q` flag, we only print the flat profile.  The information you need can be found near the beginning of `gprof`'s output. You can download your build folder and process the output `outfile` with `grep` (with your function's name) or `head`. You can also open it with a text editor if you want to examine the complete output.

3. Remove `-pg` flag in `run.sh` when you finish CPU profiling. It will slow down your program significantly.

## 2. Profiling Basic GPU Convolution

In Milestone 1, you created GPU convolution kernel. Now it's time to collect in-depth performance information.

The following instructions will use `m1_gpu` as an example to demonstrate the profiling process.

You will use the profiling results to complete the report.

### Using Nsight-Systems and Nsight-Compute

**Before you do any profiling, make sure your implementation achieves desired accuracy. Also make sure you do not have any memory errors by running `compute-sanitizer`. See [Checking for Errors](#appendix) on how to run this.**

***System level profiling using Nsight-Systems***

We will learn how to use `nsys` (Nsight Systems) to profile the execution at the application level.

Once you've gotten the appropriate accuracy results, generate a profile using `nsys`.
You have to remove `-DCMAKE_CXX_FLAGS=-pg` in `run.sh` and make line of your `run.sh`:

    cmake ./project/ && make -j8

Then, modify `m1_gpu.slurm` to generate a profile instead of just executing the code. The output is inside `profile.out` file.

    srun nsys profile --stats=true ./m1_gpu > profile.out

You should see something that looks like the following (but not identical):

```bash 
......

 Time (%)  Total Time (ns)  Num Calls    Avg (ns)      Med (ns)     Min (ns)   Max (ns)    StdDev (ns)          Name         
 --------  ---------------  ---------  ------------  -------------  --------  -----------  -----------  ---------------------
     99.9  351,122,724,860      3,519  99,779,120.4  100,089,303.0     2,855  100,130,281  5,413,528.2  poll                 
      0.1      283,382,530        925     306,359.5       14,207.0     1,051   20,208,549  1,050,067.9  ioctl                
     ......               
      0.0            1,913          1       1,913.0        1,913.0     1,913        1,913          0.0  bind                 

[5/8] Executing 'cudaapisum' stats report

 Time (%)  Total Time (ns)  Num Calls    Avg (ns)     Med (ns)    Min (ns)   Max (ns)    StdDev (ns)            Name         
 --------  ---------------  ---------  ------------  -----------  --------  -----------  ------------  ----------------------
     ......     

[6/8] Executing 'gpukernsum' stats report

 Time (%)  Total Time (ns)  Instances    Avg (ns)      Med (ns)     Min (ns)    Max (ns)   StdDev (ns)      GridXYZ         BlockXYZ                                               Name                                          
 --------  ---------------  ---------  ------------  ------------  ----------  ----------  -----------  ---------------  --------------  ----------------------------------------------------------------------------------------
     ......                                                                   

[7/8] Executing 'gpumemtimesum' stats report

 Time (%)  Total Time (ns)  Count    Avg (ns)       Med (ns)      Min (ns)     Max (ns)    StdDev (ns)       Operation     
 --------  ---------------  -----  -------------  -------------  -----------  -----------  ------------  ------------------
     ......

[8/8] Executing 'gpumemsizesum' stats report

 Total (MB)  Count  Avg (MB)  Med (MB)  Min (MB)  Max (MB)   StdDev (MB)      Operation     
 ----------  -----  --------  --------  --------  ---------  -----------  ------------------
     ......

```

The CUDA API Statistics section shows the CUDA API calls that are executed. The CUDA Kernel Statistics lists all the kernels that were executed during the profiling session. There are also more details on the CUDA memory operations (CudaMemcpy) listed.
There are columns corresponding to percentage of time consumed, total time, number of calls, and average/min/max time of those calls. Use **your** `nsys` profiling output corresponding to the section above to answer the questions for your quiz.

You can find more information about `nsys` in the [Nsight Systems Documentation](https://docs.nvidia.com/nsight-systems/UserGuide/#cli-profiling)

***Kernel level profiling using Nsight-Compute***

When doing profiling tasks with Nsight-Compute, modify your SLURM configuration as follows:

```bash
#SBATCH --constraint="projects,perf,nvperf"
```

For regular development and debugging, use the standard configuration:

```bash
#SBATCH --constraint="projects"
```

**Note:** Only use the profiling configuration when actively collecting performance metrics. The `perf,nvperf` constraints instruct Delta to reserve a dedicated 4×A40 node for your job. This ensures that no other processes interfere with profiling but may result in longer wait times for node allocation. Using the standard configuration during development helps maintain resource availability for other cluster users by avoiding unnecessary exclusive node allocation.

Nsight-Systems does not give you detailed kernel level performance metrics. For that, we will need to use `ncu` (Nsight-Compute).

1. Modify `m1_gpu.slurm` to use `ncu` to save some timeline and analysis information.
   ```bash
   srun ncu --set full -f -o analysis_file ./m1_gpu 100 > gpu_ncu.out
   ```
   This generates `analysis_file.ncu-rep`.
2. Download that `.ncu-rep` file locally to open in the **Nsight Compute GUI**.  
3. Examine memory behavior, SM efficiency, etc. to find performance bottlenecks.

You can find more information about `ncu` in the [Nsight Compute Documentation](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html)

## 3. Sweep Through Various Parameters

1. Use parameter sweeps to test block sizes and tiling — record performance results.

2. Compare the performance of differnet configurations, such as:
- Occupancy
- SM efficiency
- Global memory throughput
- Shared memory throughput
- Instruction throughput

## 4. Submitting Milestone 2 Report for Grading

The only deliverable for PM2 is a report submitted to Canvas. Name your report file as `ECE408-PM2-netid.pdf`, replacing `netid` with your own NetID.

1. For CPU profiling, you should at least include:
- (a) How you ran the experiment. Specify the command used.
- (b) What are the outputs of `gprof`, and what each output file is for.
- (c) What you learned from the profiling results.

2. For GPU profiling, you should at least include:
- (a) How you ran the experiment. Specify the command used.
- (b) For the basic GPU implementation, list op times, whole program execution time, and accuracy for batch sizes of 100, 1,000, and 10,000 images.
- (c) Show a list of all kernels that cumulatively consume more than 90% of the program time. Paste the entire output for each kernel from the `nsys` results running batch size of 10,000.
- (d) Show a list of all CUDA API calls that cumulatively consume more than 90% of the program time. Paste the entire output for each kernel from the `nsys` results running batch size of 10,000.
- (e) Briefly explain the difference between kernels and CUDA API calls.
- (f) What are the outputs of `ncu`, and what each output file is for.
- (g) A screenshot of one of your GPU kernels showing SOL utilization.
- (h) What you learned from the profiling results.

3. For sweeping parematers, you should at least include:

- (a) What parameters you swept through, what values you chose, and why.
- (b) Which metrics you focused on, what they represent, and why they are important.
- (c) Tables that show the results of the sweeps.
- (d) What you learned from the profiling results.

Though we don't have code deliverables in PM2, you can document your work and push them to GitHub:

* ```git add -u```
* ```git commit -m "some comment"```
* ```git push origin main```

Do not add profiling results (`.sqlite`, `.nsys-rep`, `.ncu-rep`) to Git. These files are not required for code grading and are often large, potentially exceeding GitHub’s size limit. Including them may prevent you from successfully pushing your commit.  

## Rubric

| Component   | Percentage |
| ----------- | ---------: |
| **Report**  |        25% |

## Appendix

### Checking for Errors

In Milestone 1, we discussed using `cuda-memcheck` to detect memory errors. However, students have reported that this tool is now considered deprecated, and `compute-sanitizer` is the recommended replacement.

To check for memory errors in the Milestone 1 GPU binary, update your m1_gpu.slurm script to include the following command:
```
srun compute-sanitizer m1_gpu 100 > m1_gpu.out
```
