#include <cmath>
#include <iostream>
#include "gpu-new-forward.h"

// #define OUTPUT_TILE_WIDTH 16
#define INPUT_TILE_WIDTH 24
__constant__ float kernel_mask[12000];

// static __constant__ float Mask[16384];

__global__ void conv_forward_kernel(float* __restrict__ output, const float* __restrict__ input, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    /*
    Modify this function to implement the forward pass described in Chapter 16.
    We have added an additional dimension to the tensors to support an entire mini-batch
    The goal here is to be correct AND fast.

    Function paramter definitions:
    output - output
    input - input
    mask - convolution kernel
    Batch - batch_size (number of images in x)
    Map_out - number of output feature maps
    Channel - number of input feature maps
    Height - input height dimension
    Width - input width dimension
    K - kernel height and width (K x K)
    */

    // (void)Height_out; // silence declared but never referenced warning. remove this line when you start working
    // (void)Width_out; // silence declared but never referenced warning. remove this line when you start working

    // We have some nice #defs for you below to simplify indexing. Feel free to use them, or create your own.
    // An example use of these macros:
    // float a = in_4d(0,0,0,0)
    // out_4d(0,0,0,0) = a

    // const int Height_out = Height - K + 1;
    // const int Width_out = Width - K + 1;

    #define out_4d(i3, i2, i1, i0) output[(i3) * (Map_out * Height_out * Width_out) + (i2) * (Height_out * Width_out) + (i1) * (Width_out) + i0]
    #define in_4d(i3, i2, i1, i0) input[(i3) * (Channel * Height * Width) + (i2) * (Height * Width) + (i1) * (Width) + i0]
    #define mask_4d(i3, i2, i1, i0) kernel_mask[(i3) * (Channel * K * K) + (i2) * (K * K) + (i1) * (K) + i0]

    // Insert your GPU convolution kernel code here
    const int OUTPUT_TILE_WIDTH = INPUT_TILE_WIDTH + 1 - K;
    const int Height_out = Height - K + 1;
    const int Width_out = Width - K + 1;
    const int grid_x = (Width_out - 1)/OUTPUT_TILE_WIDTH + 1;

    int batch_index = blockIdx.x;
    int mapout_index = blockIdx.y;
    int tile_index = blockIdx.z;
    int tx = threadIdx.x; int ty = threadIdx.y;

    int out_height = (tile_index / grid_x) * OUTPUT_TILE_WIDTH + ty;
    int out_width = (tile_index % grid_x) * OUTPUT_TILE_WIDTH + tx;

    if((out_height < Height_out) && (out_width < Width_out) && (tx < OUTPUT_TILE_WIDTH) && (ty < OUTPUT_TILE_WIDTH)){
        float out_value = 0.0;
        for(int c = 0; c < Channel; c++){
            // if(K == 3){
            //     out_value += in_4d(batch_index, c, out_height+0, out_width+0) * mask_4d(mapout_index, c, 0, 0);
            //     out_value += in_4d(batch_index, c, out_height+0, out_width+1) * mask_4d(mapout_index, c, 0, 1);
            //     out_value += in_4d(batch_index, c, out_height+0, out_width+2) * mask_4d(mapout_index, c, 0, 2);

            //     out_value += in_4d(batch_index, c, out_height+1, out_width+0) * mask_4d(mapout_index, c, 1, 0);
            //     out_value += in_4d(batch_index, c, out_height+1, out_width+1) * mask_4d(mapout_index, c, 1, 1);
            //     out_value += in_4d(batch_index, c, out_height+1, out_width+2) * mask_4d(mapout_index, c, 1, 2);

            //     out_value += in_4d(batch_index, c, out_height+2, out_width+0) * mask_4d(mapout_index, c, 2, 0);
            //     out_value += in_4d(batch_index, c, out_height+2, out_width+1) * mask_4d(mapout_index, c, 2, 1);
            //     out_value += in_4d(batch_index, c, out_height+2, out_width+2) * mask_4d(mapout_index, c, 2, 2);
            // }

            out_value += in_4d(batch_index, c, out_height+0, out_width+0) * mask_4d(mapout_index, c, 0, 0);
            out_value += in_4d(batch_index, c, out_height+0, out_width+1) * mask_4d(mapout_index, c, 0, 1);
            out_value += in_4d(batch_index, c, out_height+0, out_width+2) * mask_4d(mapout_index, c, 0, 2);
            out_value += in_4d(batch_index, c, out_height+0, out_width+3) * mask_4d(mapout_index, c, 0, 3);
            out_value += in_4d(batch_index, c, out_height+0, out_width+4) * mask_4d(mapout_index, c, 0, 4);
            out_value += in_4d(batch_index, c, out_height+0, out_width+5) * mask_4d(mapout_index, c, 0, 5);
            out_value += in_4d(batch_index, c, out_height+0, out_width+6) * mask_4d(mapout_index, c, 0, 6);

            out_value += in_4d(batch_index, c, out_height+1, out_width+0) * mask_4d(mapout_index, c, 1, 0);
            out_value += in_4d(batch_index, c, out_height+1, out_width+1) * mask_4d(mapout_index, c, 1, 1);
            out_value += in_4d(batch_index, c, out_height+1, out_width+2) * mask_4d(mapout_index, c, 1, 2);
            out_value += in_4d(batch_index, c, out_height+1, out_width+3) * mask_4d(mapout_index, c, 1, 3);
            out_value += in_4d(batch_index, c, out_height+1, out_width+4) * mask_4d(mapout_index, c, 1, 4);
            out_value += in_4d(batch_index, c, out_height+1, out_width+5) * mask_4d(mapout_index, c, 1, 5);
            out_value += in_4d(batch_index, c, out_height+1, out_width+6) * mask_4d(mapout_index, c, 1, 6);

            out_value += in_4d(batch_index, c, out_height+2, out_width+0) * mask_4d(mapout_index, c, 2, 0);
            out_value += in_4d(batch_index, c, out_height+2, out_width+1) * mask_4d(mapout_index, c, 2, 1);
            out_value += in_4d(batch_index, c, out_height+2, out_width+2) * mask_4d(mapout_index, c, 2, 2);
            out_value += in_4d(batch_index, c, out_height+2, out_width+3) * mask_4d(mapout_index, c, 2, 3);
            out_value += in_4d(batch_index, c, out_height+2, out_width+4) * mask_4d(mapout_index, c, 2, 4);
            out_value += in_4d(batch_index, c, out_height+2, out_width+5) * mask_4d(mapout_index, c, 2, 5);
            out_value += in_4d(batch_index, c, out_height+2, out_width+6) * mask_4d(mapout_index, c, 2, 6);

            out_value += in_4d(batch_index, c, out_height+3, out_width+0) * mask_4d(mapout_index, c, 3, 0);
            out_value += in_4d(batch_index, c, out_height+3, out_width+1) * mask_4d(mapout_index, c, 3, 1);
            out_value += in_4d(batch_index, c, out_height+3, out_width+2) * mask_4d(mapout_index, c, 3, 2);
            out_value += in_4d(batch_index, c, out_height+3, out_width+3) * mask_4d(mapout_index, c, 3, 3);
            out_value += in_4d(batch_index, c, out_height+3, out_width+4) * mask_4d(mapout_index, c, 3, 4);
            out_value += in_4d(batch_index, c, out_height+3, out_width+5) * mask_4d(mapout_index, c, 3, 5);
            out_value += in_4d(batch_index, c, out_height+3, out_width+6) * mask_4d(mapout_index, c, 3, 6);

            out_value += in_4d(batch_index, c, out_height+4, out_width+0) * mask_4d(mapout_index, c, 4, 0);
            out_value += in_4d(batch_index, c, out_height+4, out_width+1) * mask_4d(mapout_index, c, 4, 1);
            out_value += in_4d(batch_index, c, out_height+4, out_width+2) * mask_4d(mapout_index, c, 4, 2);
            out_value += in_4d(batch_index, c, out_height+4, out_width+3) * mask_4d(mapout_index, c, 4, 3);
            out_value += in_4d(batch_index, c, out_height+4, out_width+4) * mask_4d(mapout_index, c, 4, 4);
            out_value += in_4d(batch_index, c, out_height+4, out_width+5) * mask_4d(mapout_index, c, 4, 5);
            out_value += in_4d(batch_index, c, out_height+4, out_width+6) * mask_4d(mapout_index, c, 4, 6);

            out_value += in_4d(batch_index, c, out_height+5, out_width+0) * mask_4d(mapout_index, c, 5, 0);
            out_value += in_4d(batch_index, c, out_height+5, out_width+1) * mask_4d(mapout_index, c, 5, 1);
            out_value += in_4d(batch_index, c, out_height+5, out_width+2) * mask_4d(mapout_index, c, 5, 2);
            out_value += in_4d(batch_index, c, out_height+5, out_width+3) * mask_4d(mapout_index, c, 5, 3);
            out_value += in_4d(batch_index, c, out_height+5, out_width+4) * mask_4d(mapout_index, c, 5, 4);
            out_value += in_4d(batch_index, c, out_height+5, out_width+5) * mask_4d(mapout_index, c, 5, 5);
            out_value += in_4d(batch_index, c, out_height+5, out_width+6) * mask_4d(mapout_index, c, 5, 6);

            out_value += in_4d(batch_index, c, out_height+6, out_width+0) * mask_4d(mapout_index, c, 6, 0);
            out_value += in_4d(batch_index, c, out_height+6, out_width+1) * mask_4d(mapout_index, c, 6, 1);
            out_value += in_4d(batch_index, c, out_height+6, out_width+2) * mask_4d(mapout_index, c, 6, 2);
            out_value += in_4d(batch_index, c, out_height+6, out_width+3) * mask_4d(mapout_index, c, 6, 3);
            out_value += in_4d(batch_index, c, out_height+6, out_width+4) * mask_4d(mapout_index, c, 6, 4);
            out_value += in_4d(batch_index, c, out_height+6, out_width+5) * mask_4d(mapout_index, c, 6, 5);
            out_value += in_4d(batch_index, c, out_height+6, out_width+6) * mask_4d(mapout_index, c, 6, 6);

        }
        out_4d(batch_index, mapout_index, out_height, out_width) = out_value;
    }
}

	
__host__ void GPUInterface::conv_forward_gpu_prolog(const float *host_output, const float *host_input, const float *host_mask, float **device_output_ptr, float **device_input_ptr, float **device_mask_ptr, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    // Allocate memory and copy over the relevant data structures to the GPU

    // We pass double pointers for you to initialize the relevant device pointers,
    //  which are passed to the other two functions.

    // Useful snippet for error checking
    // cudaError_t error = cudaGetLastError();
    // if(error != cudaSuccess)
    // {
    //     std::cout<<"CUDA error: "<<cudaGetErrorString(error)<<std::endl;
    //     exit(-1);
    // }
    int size_input = Batch * Channel * Height * Width * sizeof(float);
    int size_output = Batch * Map_out * (Height - K + 1) * (Width - K + 1) * sizeof(float);
    int size_mask = Map_out * Channel * K * K *sizeof(float);

    cudaMalloc((void **)device_input_ptr, size_input);
    cudaMalloc((void **)device_output_ptr, size_output);

    cudaMemcpy(*device_input_ptr, host_input, size_input, cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(kernel_mask, host_mask, size_mask);
}


__host__ void GPUInterface::conv_forward_gpu(float *device_output, const float *device_input, const float *device_mask, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    // Set the kernel dimensions and call the kernel
    const int OUTPUT_TILE_WIDTH = INPUT_TILE_WIDTH + 1 - K;
    const int height_out = Height - K + 1;
    const int width_out = Width - K + 1;
    const int grid_x = (width_out - 1)/OUTPUT_TILE_WIDTH + 1;
    const int grid_y = (height_out - 1)/OUTPUT_TILE_WIDTH + 1;

    dim3 DimGrid(Batch, Map_out, grid_x*grid_y);
    dim3 DimBlock(OUTPUT_TILE_WIDTH, OUTPUT_TILE_WIDTH, 1);

    conv_forward_kernel<<<DimGrid, DimBlock>>>(device_output, device_input, Batch, Map_out, Channel, Height, Width, K);
}


__host__ void GPUInterface::conv_forward_gpu_epilog(float *host_output, float *device_output, float *device_input, float *device_mask, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    // Copy the output back to host
    int size_output = Batch * Map_out * (Height - K + 1) * (Width - K + 1) * sizeof(float);
    cudaMemcpy(host_output, device_output, size_output, cudaMemcpyDeviceToHost);

    // Free device memory
    cudaFree(device_output); 
    cudaFree(device_input); 
}


__host__ void GPUInterface::get_device_properties()
{
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);

    for(int dev = 0; dev < deviceCount; dev++)
    {
        cudaDeviceProp deviceProp;
        cudaGetDeviceProperties(&deviceProp, dev);

        std::cout<<"Device "<<dev<<" name: "<<deviceProp.name<<std::endl;
        std::cout<<"Computational capabilities: "<<deviceProp.major<<"."<<deviceProp.minor<<std::endl;
        std::cout<<"Max Global memory size: "<<deviceProp.totalGlobalMem<<std::endl;
        std::cout<<"Max Constant memory size: "<<deviceProp.totalConstMem<<std::endl;
        std::cout<<"Max Shared memory size per block: "<<deviceProp.sharedMemPerBlock<<std::endl;
        std::cout<<"Max threads per block: "<<deviceProp.maxThreadsPerBlock<<std::endl;
        std::cout<<"Max block dimensions: "<<deviceProp.maxThreadsDim[0]<<" x, "<<deviceProp.maxThreadsDim[1]<<" y, "<<deviceProp.maxThreadsDim[2]<<" z"<<std::endl;
        std::cout<<"Max grid dimensions: "<<deviceProp.maxGridSize[0]<<" x, "<<deviceProp.maxGridSize[1]<<" y, "<<deviceProp.maxGridSize[2]<<" z"<<std::endl;
        std::cout<<"Warp Size: "<<deviceProp.warpSize<<std::endl;
    }
}