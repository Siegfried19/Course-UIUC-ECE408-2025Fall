#include <wb.h>

#define wbCheck(stmt)                                                     \
  do {                                                                    \
    cudaError_t err = stmt;                                               \
    if (err != cudaSuccess) {                                             \
      wbLog(ERROR, "CUDA error: ", cudaGetErrorString(err));              \
      wbLog(ERROR, "Failed to run stmt ", #stmt);                         \
      return -1;                                                          \
    }                                                                     \
  } while (0)

//@@ Define any useful program-wide constants here
#define MASK_WIDTH 3  
#define OUTPUT_TILE_WIDTH 8
#define INPUT_TILE_WIDTH (OUTPUT_TILE_WIDTH + MASK_WIDTH - 1)

//@@ Define constant memory for device kernel here
static __constant__ float Mask[MASK_WIDTH][MASK_WIDTH][MASK_WIDTH];

__global__ void conv3d(float *input, float *output, const int z_size,
                       const int y_size, const int x_size) {
  //@@ Insert kernel code here
  __shared__ float subTile[INPUT_TILE_WIDTH][INPUT_TILE_WIDTH][INPUT_TILE_WIDTH];
  
  int bx = blockIdx.x; int by = blockIdx.y; int bz = blockIdx.z;
  int tx = threadIdx.x; int ty = threadIdx.y; int tz = threadIdx.z;

  int Outdepth = bz * OUTPUT_TILE_WIDTH + tz;
  int Outheight = by * OUTPUT_TILE_WIDTH + ty;
  int Outwidth = bx * OUTPUT_TILE_WIDTH + tx;

  int Indepth = Outdepth - MASK_WIDTH/2;
  int Inheight = Outheight - MASK_WIDTH/2;
  int Inwidth = Outwidth - MASK_WIDTH/2;

  float Outvalue = 0.0;

  if((Indepth >= 0) && (Indepth < z_size) && 
     (Inheight >= 0) && (Inheight < y_size) && 
     (Inwidth >= 0) && (Inwidth < x_size)) {
        subTile[tz][ty][tx] = input[Indepth*y_size*x_size + Inheight*x_size + Inwidth];
     } else {
        subTile[tz][ty][tx] = 0.0;
     }
  __syncthreads();

  if(tx < OUTPUT_TILE_WIDTH && ty < OUTPUT_TILE_WIDTH && tz < OUTPUT_TILE_WIDTH){
    for (int i = 0; i < MASK_WIDTH; i++){
      for (int j = 0; j < MASK_WIDTH; j++){
        for (int k =0; k < MASK_WIDTH; k++){
          Outvalue += Mask[i][j][k] * subTile[tz+i][ty+j][tx+k];
        }
      }
    }
  }
  // If we dont write the latter part to exclude halo writes, it is ok because latter write will cover the error write before, and no out-of-edge write with first part
  if(Outdepth < z_size && Outheight < y_size && Outwidth < x_size && tx < OUTPUT_TILE_WIDTH && ty < OUTPUT_TILE_WIDTH && tz < OUTPUT_TILE_WIDTH){
    output[Outdepth * y_size * x_size + Outheight * x_size + Outwidth] = Outvalue;
  }
}

int main(int argc, char *argv[]) {
  wbArg_t args;
  int z_size;
  int y_size;
  int x_size;
  int inputLength, kernelLength;
  float *hostInput;
  float *hostKernel;
  float *hostOutput;
  //@@ Initial deviceInput and deviceOutput here.
  float *deviceInput, *deviceOutput;
  args = wbArg_read(argc, argv);

  // Import data
  hostInput = (float *)wbImport(wbArg_getInputFile(args, 0), &inputLength);
  hostKernel =
      (float *)wbImport(wbArg_getInputFile(args, 1), &kernelLength);
  hostOutput = (float *)malloc(inputLength * sizeof(float));

  // First three elements are the input dimensions
  z_size = hostInput[0];
  y_size = hostInput[1];
  x_size = hostInput[2];
  wbLog(TRACE, "The input size is ", z_size, "x", y_size, "x", x_size);
  assert(z_size * y_size * x_size == inputLength - 3);
  assert(kernelLength == 27);


  //@@ Allocate GPU memory here
  // Recall that inputLength is 3 elements longer than the input data
  // because the first  three elements were the dimensions
  int sizeInput = z_size * y_size * x_size * sizeof(float);
  int sizeOutput = z_size * y_size * x_size* sizeof(float);

  cudaMalloc((void **)&deviceInput, sizeInput);
  cudaMalloc((void **)&deviceOutput, sizeOutput);
  
  //@@ Copy input and kernel to GPU here
  // Recall that the first three elements of hostInput are dimensions and
  // do
  // not need to be copied to the gpu
  cudaMemcpy(deviceInput, (hostInput + 3), sizeInput, cudaMemcpyHostToDevice);
  cudaMemcpyToSymbol(Mask, hostKernel, MASK_WIDTH*MASK_WIDTH*MASK_WIDTH*sizeof(float));
  
  //@@ Initialize grid and block dimensions here
  dim3 DimGrid((x_size-1)/OUTPUT_TILE_WIDTH + 1, (y_size-1)/OUTPUT_TILE_WIDTH + 1, (z_size-1)/OUTPUT_TILE_WIDTH + 1);
  dim3 DimBlock(INPUT_TILE_WIDTH, INPUT_TILE_WIDTH, INPUT_TILE_WIDTH);

  //@@ Launch the GPU kernel here
  conv3d<<<DimGrid, DimBlock>>>(deviceInput, deviceOutput, z_size, y_size, x_size);
  cudaDeviceSynchronize();

  //@@ Copy the device memory back to the host here
  // Recall that the first three elements of the output are the dimensions
  // and should not be set here (they are set below)
  cudaMemcpy((hostOutput+3), deviceOutput, sizeOutput, cudaMemcpyDeviceToHost);

  // Set the output dimensions for correctness checking
  hostOutput[0] = z_size;
  hostOutput[1] = y_size;
  hostOutput[2] = x_size;
  wbSolution(args, hostOutput, inputLength);

  //@@ Free device memory
  cudaFree(deviceInput); cudaFree(deviceOutput); 

  // Free host memory
  free(hostInput);
  free(hostOutput);
  return 0;
}

