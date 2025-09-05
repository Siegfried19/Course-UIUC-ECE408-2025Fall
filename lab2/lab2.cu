// LAB 2 SP24

#include <wb.h>

#define wbCheck(stmt)                                                     \
  do {                                                                    \
    cudaError_t err = stmt;                                               \
    if (err != cudaSuccess) {                                             \
      wbLog(ERROR, "Failed to run stmt ", #stmt);                         \
      wbLog(ERROR, "Got CUDA error ...  ", cudaGetErrorString(err));      \
      return -1;                                                          \
    }                                                                     \
  } while (0)


// Compute C = A * B
#define TILE_WIDTH 16

__global__ void matrixMultiply(float *A, float *B, float *C, int numARows,
                               int numAColumns, int numBRows,
                               int numBColumns, int numCRows,
                               int numCColumns)
{
  //@@ Implement matrix multiplication kernel here
  __shared__ float subTileA[TILE_WIDTH][TILE_WIDTH];
  __shared__ float subTileB[TILE_WIDTH][TILE_WIDTH];

  int bx = blockIdx.x; int by = blockIdx.y;
  int tx = threadIdx.x; int ty = threadIdx.y;

  int CROW = by * blockDim.y + ty;
  int CCOL = bx * blockDim.x + tx;
  float Cvalue = 0;

  for(int i = 0; i < (numAColumns-1)/TILE_WIDTH + 1; ++i){
    // Copy tile from A
    if(i*TILE_WIDTH + tx < numAColumns && CROW < numARows){
      subTileA[ty][tx] = A[CROW*numAColumns + i*TILE_WIDTH + tx];
    }else{
      subTileA[ty][tx] = 0;
    }

    // Copy tile from B
    if(CCOL < numBColumns && i*TILE_WIDTH + ty < numBRows){
      subTileB[ty][tx] = B[(i*TILE_WIDTH + ty)*numBColumns + CCOL];
    }else{
      subTileB[ty][tx] = 0;
    }

    __syncthreads();

    //Calculate&write
    if(CROW < numCRows && CCOL < numCColumns){
      for(int j = 0; j < TILE_WIDTH; ++j){
        Cvalue += subTileA[ty][j] * subTileB[j][tx];
      }
    }

    __syncthreads();

    if(CROW < numCRows && CCOL < numCColumns){
      C[CROW*numCColumns + CCOL] = Cvalue;
    }
  }
}

int main(int argc, char **argv) {
  wbArg_t args;
  float *hostA; // The A matrix
  float *hostB; // The B matrix
  float *hostC; // The output C matrix
  
  int numARows;    // number of rows in the matrix A
  int numAColumns; // number of columns in the matrix A
  int numBRows;    // number of rows in the matrix B
  int numBColumns; // number of columns in the matrix B
  int numCRows;    // number of rows in the matrix C (you have to set this)
  int numCColumns; // number of columns in the matrix C (you have to set
                   // this)

  args = wbArg_read(argc, argv);

  //@@ Importing data and creating memory on host
  hostA = (float *)wbImport(wbArg_getInputFile(args, 0), &numARows,
                            &numAColumns);
  hostB = (float *)wbImport(wbArg_getInputFile(args, 1), &numBRows,
                            &numBColumns);
  wbLog(TRACE, "The dimensions of A are ", numARows, " x ", numAColumns);
  wbLog(TRACE, "The dimensions of B are ", numBRows, " x ", numBColumns);

  //@@ Set numCRows and numCColumns
  numCRows = numARows;
  numCColumns = numBColumns;

  //@@ Allocate the hostC matrix
  hostC = (float *)malloc(numCRows * numCColumns * sizeof(float));
  // wbLog(TRACE, "The dimensions of C are ", numCRows, " x ", numCColumns);

  //@@ Allocate GPU memory here
  int sizeA = numARows*numAColumns*sizeof(float);
  int sizeB = numBRows*numBColumns*sizeof(float);
  int sizeC = numCRows*numCColumns*sizeof(float);
  float *deviceInputA, *deviceInputB, *deviceOutput;

  cudaMalloc((void **)&deviceInputA, sizeA);
  cudaMalloc((void **)&deviceInputB, sizeB);
  cudaMalloc((void **)&deviceOutput, sizeC);

  //@@ Copy memory to the GPU here
  cudaMemcpy(deviceInputA, hostA, sizeA, cudaMemcpyHostToDevice);
  cudaMemcpy(deviceInputB, hostB, sizeB, cudaMemcpyHostToDevice);

  //@@ Initialize the grid and block dimensions here
  dim3 DimGrid((numCColumns-1)/TILE_WIDTH + 1, (numCRows-1)/TILE_WIDTH + 1, 1);
  dim3 DimBlock(TILE_WIDTH, TILE_WIDTH, 1);

  //@@ Launch the GPU Kernel here
  matrixMultiply<<<DimGrid, DimBlock>>>(deviceInputA, deviceInputB, deviceOutput, 
                                numARows, numAColumns, 
                                numBRows, numBColumns, 
                                numCRows, numCColumns);
  cudaDeviceSynchronize();

  //@@ Copy the GPU memory back to the CPU here
  cudaMemcpy(hostC, deviceOutput, sizeC, cudaMemcpyDeviceToHost);

  //@@ Free the GPU memory here
  cudaFree(deviceInputA); cudaFree(deviceInputB); cudaFree(deviceOutput);

  wbSolution(args, hostC, numCRows, numCColumns);

  free(hostA);
  free(hostB);
  //@@Free the hostC matrix
  free(hostC);

  return 0;
}

