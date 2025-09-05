// MP Scan
// Given a list (lst) of length n
// Output its prefix sum = {lst[0], lst[0] + lst[1], lst[0] + lst[1] + ...
// + lst[n-1]}

#include <wb.h>

#define BLOCK_SIZE 512 //@@ You can change this

#define wbCheck(stmt)                                                     \
  do {                                                                    \
    cudaError_t err = stmt;                                               \
    if (err != cudaSuccess) {                                             \
      wbLog(ERROR, "Failed to run stmt ", #stmt);                         \
      wbLog(ERROR, "Got CUDA error ...  ", cudaGetErrorString(err));      \
      return -1;                                                          \
    }                                                                     \
  } while (0)

__global__ void distribution(float *half_output, float *auxiliary, int len){
  
  int bx = blockIdx.x; int tx = threadIdx.x;
  int start = 2 * blockDim.x * bx;
  if(bx > 0 && (start + tx) < len){
    half_output[start + tx] += auxiliary[bx - 1];
    if((start + tx + blockDim.x) < len){
      half_output[start + tx + blockDim.x] += auxiliary[bx - 1];
    }
  }
}

__global__ void scan_auxiliary(float *input, float *output, int len) {
  __shared__ float partialSum[2*BLOCK_SIZE];

  // General method
  // int stride = 1;
  // int bx = blockIdx.x;
  // int tx = threadIdx.x;
  // int start = 2 * blockDim.x * bx;

  // if(start + tx < len){
  //   partialSum[tx] = input[start + tx];
  //   if(start + blockDim.x + tx < len){
  //     partialSum[tx + blockDim.x] = input[start + blockDim.x + tx];
  //   }else{
  //     partialSum[tx + blockDim.x] = 0.0;
  //   }
  // }else{
  //   partialSum[tx] = 0.0;
  //   partialSum[tx + blockDim.x] = 0.0;
  // }

  // while(stride < 2*blockDim.x){
  //   __syncthreads();
  //   int index = (tx + 1) * stride*2 - 1;
  //   if(index < 2*BLOCK_SIZE){
  //     partialSum[index] += partialSum[index - stride];
  //   }
  //   stride = stride*2;
  // }

  // stride = BLOCK_SIZE/2;
  // while(stride >= 1){
  //   __syncthreads();
  //   int index = (tx + 1) * stride*2 - 1;
  //   if(index < 2*BLOCK_SIZE){
  //     partialSum[index + stride] += partialSum[index];
  //   }
  //   stride = stride/2;
  // }

  // __syncthreads();
  // if(start + tx < len){
  //   output[start + tx] = partialSum[tx];
  //   if(start + blockDim.x + tx < len){
  //     output[start + blockDim.x + tx] = partialSum[tx + blockDim.x];
  //   }
  // }

  // Simplified
  int stride = 1;
  int tx = threadIdx.x;

  partialSum[tx] = input[tx];
  if(blockDim.x + tx < len){
    partialSum[tx + blockDim.x] = input[blockDim.x + tx];
  }else{
    partialSum[tx + blockDim.x] = 0.0;
  }

  while(stride < 2*blockDim.x){
    __syncthreads();
    int index = (tx + 1) * stride*2 - 1;
    if(index < 2*BLOCK_SIZE){
      partialSum[index] += partialSum[index - stride];
    }
    stride = stride*2;
  }

  stride = BLOCK_SIZE/2;
  while(stride >= 1){
    __syncthreads();
    int index = (tx + 1) * stride*2 - 1;
    if(index < 2*BLOCK_SIZE){
      partialSum[index + stride] += partialSum[index];
    }
    stride = stride/2;
  }

  __syncthreads();
  output[tx] = partialSum[tx];
  if(blockDim.x + tx < len){
    output[blockDim.x + tx] = partialSum[tx + blockDim.x];
  }

}

__global__ void scan(float *input, float *output, float *auxiliary, int len) {
  //@@ Modify the body of this function to complete the functionality of
  //@@ the scan on the device
  //@@ You may need multiple kernel calls; write your kernels before this
  //@@ function and call them from the host
  __shared__ float partialSum[2*BLOCK_SIZE];

  int stride = 1;
  int bx = blockIdx.x;
  int tx = threadIdx.x;
  int start = 2 * blockDim.x * bx;

  if(start + tx < len){
    partialSum[tx] = input[start + tx];
    if(start + blockDim.x + tx < len){
      partialSum[tx + blockDim.x] = input[start + blockDim.x + tx];
    }else{
      partialSum[tx + blockDim.x] = 0.0;
    }
  }else{
    partialSum[tx] = 0.0;
    partialSum[tx + blockDim.x] = 0.0;
  }

  while(stride < 2*blockDim.x){
    __syncthreads();
    int index = (tx + 1) * stride*2 - 1;
    if(index < 2*BLOCK_SIZE){
      partialSum[index] += partialSum[index - stride];
    }
    stride = stride*2;
  }

  stride = BLOCK_SIZE/2;
  while(stride >= 1){
    __syncthreads();
    int index = (tx + 1) * stride*2 - 1;
    if(index < 2*BLOCK_SIZE){
      partialSum[index + stride] += partialSum[index];
    }
    stride = stride/2;
  }

  __syncthreads();
  if(start + tx < len){
    output[start + tx] = partialSum[tx];
    if(start + blockDim.x + tx < len){
      output[start + blockDim.x + tx] = partialSum[tx + blockDim.x];
    }
  }

  if(tx == 0){
    auxiliary[blockIdx.x] = partialSum[2*BLOCK_SIZE - 1];
  }
}

int main(int argc, char **argv) {
  wbArg_t args;
  float *hostInput;  // The input 1D list
  float *hostOutput; // The output list
  float *deviceInput;
  float *deviceOutput;
  int numElements; // number of elements in the list

  args = wbArg_read(argc, argv);

  // Import data and create memory on host
  // The number of input elements in the input is numElements
  hostInput = (float *)wbImport(wbArg_getInputFile(args, 0), &numElements);
  hostOutput = (float *)malloc(numElements * sizeof(float));


  // Allocate GPU memory.
  wbCheck(cudaMalloc((void **)&deviceInput, numElements * sizeof(float)));
  wbCheck(cudaMalloc((void **)&deviceOutput, numElements * sizeof(float)));


  // Clear output memory.
  wbCheck(cudaMemset(deviceOutput, 0, numElements * sizeof(float)));

  // Copy input memory to the GPU.
  wbCheck(cudaMemcpy(deviceInput, hostInput, numElements * sizeof(float),
                     cudaMemcpyHostToDevice));

  //@@ Initialize the grid and block dimensions here
  const int blockDimension = (numElements - 1)/(BLOCK_SIZE*2) + 1;
  dim3 DimGrid(blockDimension, 1, 1);
  dim3 DimBlock(BLOCK_SIZE, 1, 1);

  //@@ Modify this to complete the functionality of the scan
  //@@ on the deivce
  float *deviceAuxiliary;
  wbCheck(cudaMalloc((void **)&deviceAuxiliary, blockDimension * sizeof(float)));

  scan<<<DimGrid, DimBlock>>>(deviceInput, deviceOutput, deviceAuxiliary, numElements);

  // const int blockDimension_auxiliary = (blockDimension - 1)/(BLOCK_SIZE*2) + 1;
  // scan_auxiliary<<<blockDimension_auxiliary, DimBlock>>>(deviceAuxiliary, deviceAuxiliary, blockDimension);
  scan_auxiliary<<<1, (blockDimension - 1)/2 + 1>>>(deviceAuxiliary, deviceAuxiliary, blockDimension);
  distribution<<<DimGrid, DimBlock>>>(deviceOutput, deviceAuxiliary, numElements);

  cudaDeviceSynchronize();

  // Copying output memory to the CPU
  wbCheck(cudaMemcpy(hostOutput, deviceOutput, numElements * sizeof(float),
                     cudaMemcpyDeviceToHost));


  //@@  Free GPU Memory
  cudaFree(deviceInput); cudaFree(deviceOutput); 

  wbSolution(args, hostOutput, numElements);

  free(hostInput);
  free(hostOutput);

  return 0;
}