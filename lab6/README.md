# Parallel Scan

## Objective

The purpose of this lab is to implement one or more kernels and their associated host code to perform parallel scan on a 1D list. The scan operator used will be addition. You should implement the work-efficient kernel discussed in lecture. Your kernel should be able to handle input lists of arbitrary length. However, for simplicity, you may assume that the input list will be at most 2,048 * 2,048 elements.

### Retrieving Assignments ###

To retrieve (or update) released assignments, go to your `ece408git` folder and run the following:

* `git fetch release`
* `git merge release/main -m "some comment" --allow-unrelated-histories`
* `git push origin main`

where "some comment" is a comment for your submission. The last command pushes the newly merged files to your remote repository. If something ever happens to your repository and you need to go back in time, you will be able to revert your repository to when you first retrieved an assignment.

One more thing, if you are asked to enter your git credentials (PAT) each time you try to pull or push, you can try to store your git credentials once and for all: just type `git config credential.helper store` in your Delta terminal.

## Instructions

Edit the code in `lab6.cu` to perform the following:

* Implement the work-efficient scan kernel to generate per-block scan array and store the block sums into an auxiliary block sum array.
* Use shared memory to reduce the number of global memory accesses, handle the boundary conditions when loading input list elements into the shared memory
* Reuse the kernel to perform scan on the auxiliary block sum array to translate the elements into accumulative block sums. Note that this kernel will be launched with only one block.
* Implement the kernel that adds the accumulative block sums to the appropriate elements of the per-block scan array to complete the scan for all the elements.
* Allocate device memory
* Copy host memory to device
* Initialize thread block and kernel grid dimensions
* Invoke CUDA kernel
* Copy results from device to host
* Deallocate device memory


Instructions about where to place each part of the code are demarcated by the `//@@` comment lines.

Refer to the instructions in lab0 for how to compile and run the code. One noticeable difference is that `job.slurm` now defines separate files for stderr and stdout streams; they are directed to `lab6.err` and `lab6.out` files, respectively. Therefore, you should check both files for messages instead of just the `lab6.out` file.

## Submission

Every time you want to submit the work, you will need to `add`, `commit`, and `push` your work to your git repository. This can always be done using the following commands on a command line while within your ECE 408 directory:

* ```git add -u```
* ```git commit -m "some comment"```
* ```git push origin main```

Unless you explicitly request an extension by filling in this form https://forms.gle/8xiurCzC19L5w4f5A before the deadline, we will grade ONLY the last submission made from the `main` branch of your repository before the deadline.  If you fail to request an extension, or have no extensions remaining, but do not submit your code, you will earn no credit for the lab.

Please also note that we will grade ONLY your `lab6.cu` file.  Modifications to other files will not be considered,
and dependences on other files that you may have added are likely to result in your earning no credit (due to 
failure to compile during grading).

## Suggestions (for all labs)  

* Do not modify the template code provided -- only insert code where the `//@@` demarcation is placed.  
* Develop your solution incrementally and test each version thoroughly before moving on to the next version.  
* If you get stuck with boundary conditions, grab a pen and paper. It is much easier to figure out the boundary conditions there.  
* Implement a serial CPU version first. Doing so will give you an understanding of the loops.  
* Get the first dataset working first. The datasets are ordered so the first one is the easiest to handle.  
* Make sure that your algorithm handles non-regular dimensional inputs (not square or multiples of 2). The slides may present the algorithm with nice inputs, since it minimizes the conditions. The datasets reflect different sizes of input that you are expected to handle.  
* Make sure that you test your program using all the datasets provided. `job.slurm` file contains the code that runs your implementation with all datasets. You can modify it to run one dataset at a time.
* Check for errors: for example, when developing CUDA code, one can check for if the function call succeeded and print an error if not via the following macro:
```
#define wbCheck(stmt) do {                                                    \
        cudaError_t err = stmt;                                               \
        if (err != cudaSuccess) {                                             \
            wbLog(ERROR, "Failed to run stmt ", #stmt);                       \
            wbLog(ERROR, "Got CUDA error ...  ", cudaGetErrorString(err));    \
            return -1;                                                        \
        }                                                                     \
    } while(0)
```

An example usage is ```wbCheck(cudaMalloc(...))```.
