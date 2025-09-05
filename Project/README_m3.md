# Milestone 3: GPU Convolution Kernel Optimizations

Deadline: **August 9th, 2025, 8 PM CST**

| Step | Deliverables                                                               |
| ---- | -------------------------------------------------------------------------- |
| 1    | Implement multiple GPU optimizations individually                          |
| 2    | Combine one or more optimizations to achieve op times (sum) of <= **40ms** |
| 3    | Write your report and upload PDF to Canvas                             |
| 4    | Submit your work for grading!                                              |

You will edit the following files for milestone 3.
```
project/src/layer/custom/m3-forward.cu
project/m3/*
```

**Only modify the files specifically mentioned in this document. Changes to other files will not be used for grading, and may cause unexpected errors that you will be responsible for.**

## Table of Contents
- [Create your own GPU optimizations! The real race against time.](#create-your-own-gpu-optimizations-the-real-race-against-time)
  - [Performance Analysis using Nsight-Systems and Nsight-Compute](#performance-analysis-using-nsight-systems-and-nsight-compute)
  - [Documentation on running your code](#documentation-on-running-your-code)
- [Submission Guidelines](#submission-guidelines)
  - [Code Submission Guideline through Github](#code-submission-guideline-through-github)
  - [Profiling Results Submission Guideline through Google Drive](#profiling-results-submission-guideline-through-google-drive)
  - [Milestone 3 Report Submission Guidelines through Canvas](#milestone-3-report-submission-guidelines-through-canvas)
- [Optimizations](#optimizations)
  - [Requirements and Hints for Implementing the Optimizations](#requirements-and-hints-for-implementing-the-optimizations)
- [Rubric](#rubric)

## Create your own GPU optimizations! The real race against time

You will be optimizing your milestone 2 code. Your goal is to implement streaming, and to explore loop unroll and `__restrict__` keyword.

You will implement each optimization individually, and then select one or more and combine them in `/project/src/layer/custom/m3-forward.cu`. This file will be your final code submission, where the goal is to maximize performance.

**Individual Optimizations**

Op times are sometimes quite arbitrary and is not the only way to show improvement in your kernel. It is fine if an optimization is not improving the performance against the baseline, but you have to provide your implementation in your code and sufficient profiling results in your report.

**Final Submission**

Although you are required to implement the Streams optimization, for the purpose of the final performance test, you should disable multiple streams and use a single stream in your `/project/src/layer/custom/m3-forward.cu`. This is because Op Times are not a reliable metric for evaluating multi-stream applications.

Your final submission must have correct accuracy for any batch size. Therefore, avoid any optimizations that could impact accuracy in your final submission, such as FP16.

If you have done milestone 2 correctly, for a batch size of 10000, the sum between the first and second layer OP Times should equal about **60ms**.

In order to achieve full credit for the performance in milestone 3, your final submission must bring down the sum of the op times to **40ms** or less for a batch size of 10000. Any submissions between **40ms** and **70ms** will be given a performance grade linearly extrapolated from the performance relative to these two values.

Any submission slower than **70ms** will receive no credit for the performance test.

We will **only** run your `m3-forward.cu` file inside of `/project/src/layer/custom/` when we evaluate your performance.

All your gpu kernel calls need to take place inside `conv_forward_gpu()` for final submission.

### Performance Analysis using Nsight-Systems and Nsight-Compute

Please view the profiling guest lecture [Application Profiling with Nsight Systems & Nsight Compute](https://www.youtube.com/watch?v=F_BazucyCMw) before doing performance analysis.

Use the NVIDIA Nsight-Systems (`nsys`) and Nsight-Compute (`ncu`) and your analysis information to describe the effect that your optimizations had on the performance of your convolution. The profiling results will be used in your report.
If possible, you should try to separate the effect of each optimization in your analysis.

Please ensure that your submission includes both binary files for profiling (Nsight-Systems and Nsight-Compute) for each of your optimization. Check [submission guidelines](#submission-guidelines) for more information.

### Documentation on running your code

When profiling your optimizations, replace the `#SBATCH --constraint="projects"` with `#SBATCH --constraint="projects,perf,nvperf"` flag to run your code.

Please **do not** run your code with `#SBATCH --constraint="projects,perf,nvperf"` **if you are not actively profiling your code**. Not only will it take longer for you to run your code, it slows traffic for everyone. For basic functionality/optime check, please use the flag `#SBATCH --constraint="projects"`. This flag can be found in `./Project/m3.slurm`.

Remove `-DCMAKE_CXX_FLAGS=-pg` in `run.sh` if you haven't done this in Milestone 2.

To compile your code (do this for every change you make):

- `./run.sh build`

To run your code:

- `sbatch m3.slurm`

Checking your output:

- `m3.out` has your outputs
- `ece408-cnn-m3.err` has your error outputs. Check here for seg-faults or anything similar.

## Submission Guidelines

For **Project Milestone 3**, you will need to submit your work across three platforms:

1. **GitHub**: Upload your final code for the performance test, and the code for individual optimizations.
2. **Google Drive**: Submit the output and profiling results for each individual optimization.
3. **Canvas**: Upload the project report.

### Code Submission Guideline through Github

- Your **final** code submission (stacked optimizations or not) should be your `/project/src/layer/custom/m3-forward.cu` file.
  - This is your final submission that we will test for a combined optime of <= 50ms.
  - **Though streams is mandatory as part of your optimizations, your final submission for performance test must be done on a single stream.**
- Your individual optimizations code submission will be in the `/project/m3` folder. Look under `m3` and find the optimization folders.
  - **Each** optimization you implemented should have each own folder with the following requirements:
    - name of the folder should have the following format:`req_#`. (see the optimization numbers in [optimizations](#optimizations))
    - it should contain an non-stacked version of your implementation
      - a functional copy of `m3-forward.cu` with **ONLY** this implementation added on from the base implementation
      - the code file must be named `m3-forward.cu`
      - we will perform functionality checks on every individual optimization
  - **You must have a folder for each optimization individually** even if you stacked all of them for your final submission.

  ``` 
  |---> /m3
      |---> /req_0
          |---> m3-forward.cu
      |---> /req_1
  ```

- Push your code to GitHub!
  - Only add your changes in `/project/src/layer/custom/m3-forward.cu` and `/project/m3`
- **We strongly recommend that you periodically make commits**, local or not, to ensure that you have a record of your work saved. You can always just soft reset to merge your commits. It also provides proof in case something goes wrong with submissions.

### Profiling Results Submission Guideline through Google Drive

We use Google Drive to collect profiling results because the file sizes are too large to upload to GitHub.

- Your `netid@illinois.edu` email address is linked to a Google Account known as **Google Apps @ Illinois**. If you haven't set up this account yet, please follow the instructions provided [here](https://help.uillinois.edu/TDClient/42/UIUC/Requests/ServiceDet?ID=135).
- Log in to your Google Apps @ Illinois account and go to Google Drive. Make sure to use your `@illinois.edu` Google account, not a personal Google account.
- To share the folder, right-click on your folder, select Share, then click Share again. Grant Viewer access to the group Google Apps @ Illinois. This allows everyone with a UIUC account, including TAs, to view your submission.

  <img src="https://bluerose73.github.io/image-bed/ece408-fa24/granting_viewer_access.jpg" alt="granting-viewer-access" width=500>
- Look under `m3` and find the optimization folders.
- **Each** optimization you implemented should have each own folder with the following requirements:
  - name of the folder should have the following format:`req_#`. (see the optimization numbers in [optimizations](#optimizations))
  - it should contain the execution output and all profiling results (your outputted binary analysis files) that you included in your final report.
  - feel free to add more folders if needed.
- **You must have a folder for each optimization individually** even if you stacked all of them for your final submission.
- Include the Google Drive link to your folder on the first page of your PDF report, and provide a link to the relevant subfolder in the section for each optimization.

``` 
|---> /m3
    |---> /req_0
        |---> m3.out
        |---> analysis.ncu-rep
        |---> profile.out(optional)
        |---> analysis.nsys-rep(optional)
        |--->...( other useful profiling results)
    |---> /req_1
```

### Milestone 3 Report Submission Guidelines through Canvas

As the world's best engineers and scientists, it is imperative to document our work meticulously and analyze data with scientific rigor. When analyzing statistical results from your profiling results, we recommend to take a look at this [thesis](http://impact.crhc.illinois.edu/shared/report/phd-thesis-shane-ryoo.pdf) and pay particular attention to Section 5.1 for reference and inspiration.

Follow the following steps for each GPU optimization:

| Step | For each optimization                                                                                                                                     |
| ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | Name the optimization and corresponding number                                                                                                            |
| 2    | How does this optimization theoretically optimize your convolution kernel? Expected behavior?                                                             |
| 3    | How did you implement your code? Explain thoroughly and show code snippets. Justify the correctness of your implementation with proper profiling results. |
| 4    | Did the performance match your expectation? Explain why or why not, by analyzing profiling results.                                                       |
| 5    | Does the optimization synergize with any of other optimizations? How?                                                                                     |
| 6    | List your references used while implementing this technique.                                             |

When Submitting:

- be sure to include any external references used during identification or development of the optimization.
- name your report as `ECE408-PM3-netid.pdf`.

## Optimizations

| Number | Optimization                                                                                                                   |
| ------ | ------------------------------------------------------------------------------------------------------------------------------ |
| req_0  | Using Streams to overlap computation with data transfer (required)                                                             |
| req_1  | `__restrict__` keyword                                                                                                         |
| req_2  | Loop unrolling                                                                                                                 |

### Requirements and Hints for Implementing the Optimizations

#### req_0 Streams

In this optimization task, the goal is to overlap data transfer with kernel execution. However, the `conv_forward_gpu` function lacks access to the host memory pointers, which may complicate your implementation. To address this issue, consider one of the following solutions:

- Define additional global or static variables to store the host memory pointers.
- Do all the work in the `conv_forward_gpu_prolog` function.

To overlap kernel execution and data transfers, the host memory involved in the data transfer must be pinned memory. See [How to Overlap Data Transfers in CUDA C/C++](https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/).

#### req_1 `__restrict__`

Please read [CUDA Pro Tip: Optimize for Pointer Aliasing](https://developer.nvidia.com/blog/cuda-pro-tip-optimize-pointer-aliasing/).

#### req_2 Loop Unrolling

Loop unrolling is an optimization technique in which a loop's iterations are expanded to reduce the overhead of loop control and potentially increase parallelism. By manually or compiler-unrolling a loop, you can often improve performance. For example,

```c
// Before unrolling
for (int i = 0; i < 16; i++) {
    sum += arr[i];
}

// After unrolling: processing 4 elements per iteration
for (int i = 0; i < 16; i += 4) {
    sum += arr[i];
    sum += arr[i + 1];
    sum += arr[i + 2];
    sum += arr[i + 3];
}
```

In the unrolled version, each loop iteration now processes four elements, reducing the number of loop control operations. This can improve performance by minimizing branching overhead and increasing instruction-level parallelism.

## Rubric

- Overall Performance ( 30% )
  - 30 points for ≤ 40ms
  - 0 points for > 70ms
  - Linear scale between 40ms and 70ms
  - **ALL** your gpu kernel calls need to be launched inside conv_forward_gpu() for your performance submission
  - Though streams is mandatory as part of your optimizations, **your final submission for performance test must be done on a single stream.**
- Report completeness and optimization correctness ( 30% )
  - Streams ( 20% )
  - `__restrict__` ( 5% )
  - Loop Unrolling ( 5% )