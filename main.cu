#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
void Check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <typename T> class DeviceBuffer {
 public:
  explicit DeviceBuffer(size_t n) { Check(cudaMalloc(&ptr_, n * sizeof(T))); }
  ~DeviceBuffer() { cudaFree(ptr_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  T* get() const { return ptr_; }
 private:
  T* ptr_ = nullptr;
};

__global__ void Grayscale(const unsigned char* rgb, unsigned char* gray, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) gray[i] = (77 * rgb[3*i] + 150 * rgb[3*i+1] + 29 * rgb[3*i+2] + 128) >> 8;
}
__device__ int Clamp(int x, int hi) { return max(0, min(x, hi)); }
__global__ void Blur(const unsigned char* in, unsigned char* out, int w, int h) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  int sum = 0;
  for (int dy = -1; dy <= 1; ++dy)
    for (int dx = -1; dx <= 1; ++dx)
      sum += (dx == 0 ? 2 : 1) * (dy == 0 ? 2 : 1) *
          in[Clamp(y+dy,h-1)*w + Clamp(x+dx,w-1)];
  out[y*w+x] = (sum + 8) / 16;
}
__global__ void Sobel(const unsigned char* in, unsigned char* out, int w, int h) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  int gx = 0, gy = 0;
  for (int dy = -1; dy <= 1; ++dy)
    for (int dx = -1; dx <= 1; ++dx) {
      int v = in[Clamp(y+dy,h-1)*w + Clamp(x+dx,w-1)];
      gx += dx * (dy == 0 ? 2 : 1) * v;
      gy += dy * (dx == 0 ? 2 : 1) * v;
    }
  out[y*w+x] = min(255, static_cast<int>(sqrtf(float(gx*gx+gy*gy))));
}
struct Image { int w, h; std::vector<unsigned char> pixels; };
Image Read(const fs::path& path) {
  std::ifstream f(path, std::ios::binary);
  std::string magic; int w=0,h=0,peak=0;
  if (!(f >> magic >> w >> h >> peak) || magic != "P6" || peak != 255 || w < 1 || h < 1 || w > 4096 || h > 4096)
    throw std::runtime_error("Invalid PPM: " + path.string());
  f.get();
  Image im{w,h,std::vector<unsigned char>(size_t(w)*h*3)};
  if (!f.read(reinterpret_cast<char*>(im.pixels.data()), im.pixels.size())) throw std::runtime_error("Truncated image");
  return im;
}
void Write(const fs::path& path, int w, int h, const std::vector<unsigned char>& pixels) {
  std::ofstream f(path, std::ios::binary);
  f << "P5\n" << w << ' ' << h << "\n255\n";
  f.write(reinterpret_cast<const char*>(pixels.data()), pixels.size());
  if (!f) throw std::runtime_error("Write failed: " + path.string());
}
// Independent CPU reference used only to validate GPU output.
void Verify(const Image& im, const std::vector<unsigned char>& gray,
            const std::vector<unsigned char>& blur, const std::vector<unsigned char>& edge) {
  auto at = [&](const std::vector<unsigned char>& a,int x,int y) {
    return int(a[std::clamp(y,0,im.h-1)*im.w+std::clamp(x,0,im.w-1)]);
  };
  for (int y=0;y<im.h;++y) for(int x=0;x<im.w;++x) {
    int i=y*im.w+x;
    int g=(77*im.pixels[3*i]+150*im.pixels[3*i+1]+29*im.pixels[3*i+2]+128)/256;
    int sum=0,gx=0,gy=0;
    for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
      sum+=(dx==0?2:1)*(dy==0?2:1)*at(gray,x+dx,y+dy);
      gx+=dx*(dy==0?2:1)*at(blur,x+dx,y+dy);
      gy+=dy*(dx==0?2:1)*at(blur,x+dx,y+dy);
    }
    int e=std::min(255,int(std::sqrt(double(gx*gx+gy*gy))));
    if(gray[i]!=g || blur[i]!=(sum+8)/16 || std::abs(int(edge[i])-e)>1)
      throw std::runtime_error("GPU verification failed");
  }
}
int main(int argc, char** argv) {
  try {
    if (argc != 4) { std::cerr << "Usage: ./batch_image INPUT_DIR OUTPUT_DIR DEVICE_ID\n"; return 1; }
    int device=std::stoi(argv[3]); Check(cudaSetDevice(device));
    cudaDeviceProp prop{}; Check(cudaGetDeviceProperties(&prop,device));
    std::cout << "GPU: " << prop.name << " (device " << device << ")\n";
    fs::path output=argv[2]; fs::create_directories(output);
    std::vector<fs::path> paths;
    for(const auto& entry:fs::directory_iterator(argv[1]))
      if(entry.is_regular_file() && entry.path().extension()==".ppm") paths.push_back(entry.path());
    std::sort(paths.begin(),paths.end());
    if(paths.empty()) throw std::runtime_error("No PPM inputs");
    std::ofstream csv(output/"metrics.csv");
    if(!csv) throw std::runtime_error("Cannot create metrics");
    csv << "image,width,height,kernel_ms,verified\n";
    cudaEvent_t start,stop; Check(cudaEventCreate(&start)); Check(cudaEventCreate(&stop));
    double total=0; auto wall=std::chrono::steady_clock::now();
    for(const auto& path:paths) {
      Image im=Read(path); int n=im.w*im.h;
      DeviceBuffer<unsigned char> rgb(3*n),g(n),b(n),e(n);
      Check(cudaMemcpy(rgb.get(),im.pixels.data(),3*n,cudaMemcpyHostToDevice));
      dim3 block(16,16),grid((im.w+15)/16,(im.h+15)/16);
      Check(cudaEventRecord(start));
      Grayscale<<<(n+255)/256,256>>>(rgb.get(),g.get(),n); Check(cudaGetLastError());
      Blur<<<grid,block>>>(g.get(),b.get(),im.w,im.h); Check(cudaGetLastError());
      Sobel<<<grid,block>>>(b.get(),e.get(),im.w,im.h); Check(cudaGetLastError());
      Check(cudaEventRecord(stop)); Check(cudaEventSynchronize(stop));
      float ms=0; Check(cudaEventElapsedTime(&ms,start,stop)); total+=ms;
      std::vector<unsigned char> gray(n),blur(n),edge(n);
      Check(cudaMemcpy(gray.data(),g.get(),n,cudaMemcpyDeviceToHost));
      Check(cudaMemcpy(blur.data(),b.get(),n,cudaMemcpyDeviceToHost));
      Check(cudaMemcpy(edge.data(),e.get(),n,cudaMemcpyDeviceToHost));
      Verify(im,gray,blur,edge);
      std::string stem=path.stem().string();
      Write(output/(stem+"_gray.pgm"),im.w,im.h,gray);
      Write(output/(stem+"_blur.pgm"),im.w,im.h,blur);
      Write(output/(stem+"_edge.pgm"),im.w,im.h,edge);
      csv << path.filename().string() << ',' << im.w << ',' << im.h << ',' << ms << ",PASS\n";
      std::cout << "Processed " << path.filename().string() << " | kernel_ms=" << ms << " | PASS\n";
    }
    Check(cudaEventDestroy(start)); Check(cudaEventDestroy(stop));
    std::cout << "Images processed: " << paths.size() << "\nTotal kernel ms: " << total
              << "\nEnd-to-end seconds: " << std::chrono::duration<double>(std::chrono::steady_clock::now()-wall).count() << "\nVerification: PASS\n";
    return 0;
  } catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
