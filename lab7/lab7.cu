// Histogram Equalization

#include <wb.h>

#define HISTOGRAM_LENGTH 256
#define TILE_WIDTH 16

//@@ insert code here

__global__ void float_to_char(float* float_image, unsigned char* char_image, int width, int height, int channels){
  int bx = blockIdx.x; int by = blockIdx.y; 
  int tx = threadIdx.x; int ty = threadIdx.y; int tz = threadIdx.z;

  int total_width = bx * blockDim.x + tx;
  int total_height = by * blockDim.y + ty;
  int total_index = total_height*width*channels + total_width*channels + tz;
  
  if((total_width < width)&&(total_height < height)){
    char_image[total_index] = (unsigned char) (255*float_image[total_index]);
  }
}

__global__ void char_to_gray(unsigned char* char_image, unsigned char* gray_image, int width, int height, int channels)
{
  int bx = blockIdx.x; int by = blockIdx.y; 
  int tx = threadIdx.x; int ty = threadIdx.y; 

  int total_width = bx * blockDim.x + tx;
  int total_height = by * blockDim.y + ty;
  int total_index = total_height*width + total_width;

  if((total_width < width)&&(total_height < height)){
    unsigned char r = char_image[3*total_index];
    unsigned char g = char_image[3*total_index+1];
    unsigned char b = char_image[3*total_index+2];
    gray_image[total_index] = (unsigned char) (0.21*r + 0.71*g + 0.07*b);
  }
}

__global__ void gray_to_histo(unsigned char* gray_image, unsigned int* histo, int width, int height)
{
  __shared__ unsigned int histo_private[HISTOGRAM_LENGTH];
  int bx = blockIdx.x; int by = blockIdx.y; 
  int tx = threadIdx.x; int ty = threadIdx.y; 
  
  int index = ty * blockDim.x + tx;
  if (index < HISTOGRAM_LENGTH){
    histo_private[index] = 0;
  }
  __syncthreads();

  int total_width = bx * blockDim.x + tx;
  int total_height = by * blockDim.y + ty;
  int total_index = total_height * width + total_width;

  if((total_width < width)&&(total_height < height)){
    atomicAdd(&(histo_private[gray_image[total_index]]), 1);
  }

  __syncthreads();

  if (index < HISTOGRAM_LENGTH){
    atomicAdd(&(histo[index]), histo_private[index]);
  }
}

__global__ void histo_to_cdf(unsigned int* histo, float* cdf, int width, int height){

  __shared__ unsigned int private_histo[HISTOGRAM_LENGTH];

  int tx = threadIdx.x;
  int stride = 1;
  int len = HISTOGRAM_LENGTH;

  private_histo[tx] = histo[tx];
  if(blockDim.x + tx < len){
    private_histo[tx + blockDim.x] = histo[blockDim.x + tx];
  }else{
    private_histo[tx + blockDim.x] = 0.0;
  }

  while(stride < 2*blockDim.x){
    __syncthreads();
    int index = (tx + 1) * stride*2 - 1;
    if(index < 2*blockDim.x){
      private_histo[index] += private_histo[index - stride];
    }
    stride = stride*2;
  }

  stride = blockDim.x/2;
  while(stride >= 1){
    __syncthreads();
    int index = (tx + 1) * stride*2 - 1;
    if(index < 2*blockDim.x){
      private_histo[index + stride] += private_histo[index];
    }
    stride = stride/2;
  }

  __syncthreads();
  cdf[tx] = private_histo[tx]/(width*height*1.0);
  if(blockDim.x + tx < len){
    cdf[blockDim.x + tx] = private_histo[tx + blockDim.x]/(width*height*1.0);
  }
}

__global__ void correct_color(unsigned char* char_image, float* cdf, int width, int height, int channels){
  int bx = blockIdx.x; int by = blockIdx.y; 
  int tx = threadIdx.x; int ty = threadIdx.y; int tz = threadIdx.z;

  int total_width = bx * blockDim.x + tx;
  int total_height = by * blockDim.y + ty;
  int total_index = total_height*width*channels + total_width*channels + tz;

  if((total_width < width)&&(total_height < height)){
    char_image[total_index] = min(max(255.0*(cdf[char_image[total_index]] - cdf[0])/(1.0 - cdf[0]), 0.0), 255.0);
  }
}

__global__ void char_to_float(unsigned char* char_image, float* float_image, int width, int height, int channels){
  int bx = blockIdx.x; int by = blockIdx.y; 
  int tx = threadIdx.x; int ty = threadIdx.y; int tz = threadIdx.z;

  int total_width = bx * blockDim.x + tx;
  int total_height = by * blockDim.y + ty;
  int total_index = total_height*width*channels + total_width*channels + tz;

  if((total_width < width)&&(total_height < height)){
    float_image[total_index] = (float) (char_image[total_index]/255.0);
  }
}

int main(int argc, char **argv) {
  wbArg_t args;
  int imageWidth;
  int imageHeight;
  int imageChannels;
  wbImage_t inputImage;
  wbImage_t outputImage;
  float *hostInputImageData;
  float *hostOutputImageData;
  const char *inputImageFile;

  //@@ Insert more code here
  float *RGB_float_image;
  unsigned char *RGB_char_image;
  unsigned char *GRAY_image;
  unsigned int *histo;
  float *cdf;

  args = wbArg_read(argc, argv); /* parse the input arguments */

  inputImageFile = wbArg_getInputFile(args, 0);

  inputImage = wbImport(inputImageFile);
  imageWidth = wbImage_getWidth(inputImage);
  imageHeight = wbImage_getHeight(inputImage);
  imageChannels = wbImage_getChannels(inputImage);
  outputImage = wbImage_new(imageWidth, imageHeight, imageChannels);
  hostInputImageData = wbImage_getData(inputImage);
  hostOutputImageData = wbImage_getData(outputImage);

  //@@ insert code here
  int RGB_image_element = imageWidth * imageHeight * imageChannels;
  int GRAY_image_element = imageWidth * imageHeight;
  int histo_size = HISTOGRAM_LENGTH * sizeof(unsigned int);
  int cdf_size =  HISTOGRAM_LENGTH * sizeof(float);

  cudaMalloc((void **)&RGB_float_image, RGB_image_element * sizeof(float));
  cudaMalloc((void **)&RGB_char_image, RGB_image_element * sizeof(unsigned char));
  cudaMalloc((void **)&GRAY_image, GRAY_image_element * sizeof(unsigned char));
  cudaMalloc((void **)&histo, histo_size);
  cudaMalloc((void **)&cdf, cdf_size);
  cudaMemset((void*) histo, 0 , histo_size);
  cudaMemset((void*) cdf, 0 , cdf_size);

  cudaMemcpy(RGB_float_image, hostInputImageData, RGB_image_element * sizeof(float), cudaMemcpyHostToDevice);

  dim3 float2charGrid((imageWidth - 1)/(TILE_WIDTH) + 1, (imageHeight - 1)/(TILE_WIDTH) + 1, 1);
  dim3 float2charBlock(TILE_WIDTH, TILE_WIDTH, imageChannels);

  dim3 char2GRAYGrid((imageWidth - 1)/(TILE_WIDTH) + 1, (imageHeight - 1)/(TILE_WIDTH) + 1, 1);
  dim3 char2GRAYBlock(TILE_WIDTH, TILE_WIDTH, 1);

  dim3 GRAY2hisoGrid((imageWidth - 1)/(TILE_WIDTH) + 1, (imageHeight - 1)/(TILE_WIDTH) + 1, 1);
  dim3 GRAY2hisoBlock(TILE_WIDTH, TILE_WIDTH, 1);

  dim3 histo2CDFGrid(1,1,1);
  dim3 histo2CDFBlock(HISTOGRAM_LENGTH/2 ,1,1);

  dim3 correctColorGrid = float2charGrid;
  dim3 correctColorBlock = float2charBlock;

  dim3 chat2floatGrid = float2charGrid;
  dim3 chat2floatBlock = float2charBlock;

  float_to_char<<<float2charGrid, float2charBlock>>>(RGB_float_image, RGB_char_image, imageWidth, imageHeight, imageChannels);

  char_to_gray<<<char2GRAYGrid, char2GRAYBlock>>>(RGB_char_image, GRAY_image, imageWidth, imageHeight, imageChannels);
  
  gray_to_histo<<<GRAY2hisoGrid, GRAY2hisoBlock>>>(GRAY_image, histo, imageWidth, imageHeight);

  histo_to_cdf<<<histo2CDFGrid, histo2CDFBlock>>>(histo, cdf, imageWidth, imageHeight);

  correct_color<<<correctColorGrid, correctColorBlock>>>(RGB_char_image, cdf, imageWidth, imageHeight, imageChannels);

  char_to_float<<<chat2floatGrid, chat2floatBlock>>>(RGB_char_image, RGB_float_image, imageWidth, imageHeight, imageChannels);

  cudaDeviceSynchronize();

  cudaMemcpy(hostOutputImageData, RGB_float_image, RGB_image_element*sizeof(float), cudaMemcpyDeviceToHost);

  wbSolution(args, outputImage);

  //@@ insert code here
  cudaFree(RGB_float_image);
  cudaFree(RGB_char_image);
  cudaFree(GRAY_image);
  cudaFree(histo);
  cudaFree(cdf);
  free(hostOutputImageData);
  free(hostInputImageData);

  return 0;
}

