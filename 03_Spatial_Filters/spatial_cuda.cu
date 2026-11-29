// Use the original CPU lab as a reference, without its entry point.
#include <cuda_runtime.h>
#define main cpu_lab_main
#include "main.cpp"
#undef main

#define CUDA_OK(call) do { cudaError_t status=(call); if(status!=cudaSuccess) throw std::runtime_error(std::string(#call)+": "+cudaGetErrorString(status)); } while(0)
template<class T> struct DeviceBuffer {
    T* p=nullptr; size_t n;
    explicit DeviceBuffer(size_t count):n(count){CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~DeviceBuffer(){if(p)cudaFree(p);}
    DeviceBuffer(const DeviceBuffer&)=delete;
    void upload(const T* host){CUDA_OK(cudaMemcpy(p,host,n*sizeof(T),cudaMemcpyHostToDevice));}
    void download(T* host){CUDA_OK(cudaMemcpy(host,p,n*sizeof(T),cudaMemcpyDeviceToHost));}
};
__device__ int bound(int v,int n){return v<0?0:(v>=n?n-1:v);}
__device__ int reflectGpu(int v,int n){if(n<=1)return 0;while(v<0||v>=n){v=v<0?-v:2*n-2-v;}return v;}
__device__ unsigned char pixelRound(double v){int a=(int)floor(v+0.5);return (unsigned char)bound(a,256);}
__global__ void histogramMinMax(const unsigned char* src,int n,unsigned int* hist,int* range){
    __shared__ unsigned int local[256];
    int t=threadIdx.x;local[t]=0;__syncthreads();
    int i=blockIdx.x*blockDim.x+t;
    if(i<n){int v=src[i];atomicAdd(&local[v],1u);atomicMin(range,v);atomicMax(range+1,v);}
    __syncthreads();if(local[t])atomicAdd(hist+t,local[t]);
}
__global__ void cdfAndLut(const unsigned int* h,unsigned int* c,unsigned char* lut){
    unsigned int s=0,first=0;for(int i=0;i<256;++i){s+=h[i];c[i]=s;if(!first&&s)first=s;}
    for(int i=0;i<256;++i)lut[i]=s==first?i:pixelRound(255.0*(double(c[i])-first)/(s-first));
}
__global__ void stretchGpu(const unsigned char* src,unsigned char* dst,int n,const int* range){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    int lo=range[0],hi=range[1];dst[i]=lo==hi?src[i]:pixelRound(255.0*(src[i]-lo)/(hi-lo));
}
__global__ void applyLut(const unsigned char* src,unsigned char* dst,int n,const unsigned char* lut){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)dst[i]=lut[src[i]];}
// One block per tile. Threads build a shared histogram; thread zero clips and makes the CDF LUT.
__global__ void tileLuts(const unsigned char* src,int w,int h,int tw,int th,unsigned char* luts){
    __shared__ int hist[256];int t=threadIdx.x, tile=blockIdx.x, tx=tile%8,ty=tile/8,area=tw*th;
    hist[t]=0;__syncthreads();
    for(int k=t;k<area;k+=blockDim.x){int x=reflectGpu(tx*tw+k%tw,w),y=reflectGpu(ty*th+k/tw,h);atomicAdd(&hist[src[y*w+x]],1);}
    __syncthreads();
    if(t==0){int limit=area*2/256;if(limit<1)limit=1;int extra=0;
        for(int i=0;i<256;++i)if(hist[i]>limit){extra+=hist[i]-limit;hist[i]=limit;}
        int base=extra/256,rem=extra%256;for(int i=0;i<256;++i)hist[i]+=base;
        if(rem){int step=256/rem;if(step<1)step=1;for(int i=0;i<256&&rem;i+=step,--rem)++hist[i];}
        int s=0;for(int i=0;i<256;++i){s+=hist[i];luts[tile*256+i]=pixelRound(255.0*s/area);}
    }
}
__global__ void claheGpu(const unsigned char* src,unsigned char* dst,int w,int h,int tw,int th,const unsigned char* luts){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=w*h)return;int x=i%w,y=i/w,v=src[i];
    double fx=double(x)/tw-0.5,fy=double(y)/th-0.5;int ix=(int)floor(fx),iy=(int)floor(fy);double wx=fx-ix,wy=fy-iy;
    int x0=bound(ix,8),x1=bound(ix+1,8),y0=bound(iy,8),y1=bound(iy+1,8);
    double top=(1-wx)*luts[(y0*8+x0)*256+v]+wx*luts[(y0*8+x1)*256+v];
    double bot=(1-wx)*luts[(y1*8+x0)*256+v]+wx*luts[(y1*8+x1)*256+v];dst[i]=pixelRound((1-wy)*top+wy*bot);
}
__global__ void meanGpu(const unsigned char* src,unsigned char* dst,int w,int h){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=w*h)return;int x=i%w,y=i/w,s=0;
    for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx)s+=src[reflectGpu(y+dy,h)*w+reflectGpu(x+dx,w)];dst[i]=pixelRound(s/9.0);
}
__global__ void medianGpu(const unsigned char* src,unsigned char* dst,int w,int h){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=w*h)return;int x=i%w,y=i/w,k=0;unsigned char a[25];
    for(int dy=-2;dy<=2;++dy)for(int dx=-2;dx<=2;++dx)a[k++]=src[bound(y+dy,h)*w+bound(x+dx,w)];
    for(int j=1;j<25;++j){unsigned char v=a[j];int p=j-1;while(p>=0&&a[p]>v){a[p+1]=a[p];--p;}a[p+1]=v;}dst[i]=a[12];
}
int main(int argc,char** argv) try {
    cv::Mat src=cv::imread(argc>1?argv[1]:"input.png",cv::IMREAD_GRAYSCALE);if(src.empty())throw std::runtime_error("Invalid input");
    fs::path out=argc>2?argv[2]:"cuda_outputs";fs::create_directories(out);int w=src.cols,h=src.rows,n=w*h,blocks=(n+255)/256,tw=(w+7)/8,th=(h+7)/8;
    cv::Mat low(src.size(),CV_8UC1),gaussian=src.clone(),salt=src.clone();
    std::mt19937 rng(42);std::normal_distribution<double> normal(0,18);std::uniform_real_distribution<double> uniform(0,1);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){int v=src.at<uchar>(y,x);low.at<uchar>(y,x)=clamp8(60+0.5*v);gaussian.at<uchar>(y,x)=clamp8(v+normal(rng));double p=uniform(rng);if(p<0.04)salt.at<uchar>(y,x)=0;else if(p>0.96)salt.at<uchar>(y,x)=255;}
    cudaDeviceProp prop{};CUDA_OK(cudaGetDeviceProperties(&prop,0));
    DeviceBuffer<unsigned char> dLow(n),dGauss(n),dSalt(n),dOut(n),dLut(256),dTiles(64*256);
    DeviceBuffer<unsigned int> dHist(256),dCdf(256);DeviceBuffer<int> dRange(2);
    dLow.upload(low.ptr<uchar>());dGauss.upload(gaussian.ptr<uchar>());dSalt.upload(salt.ptr<uchar>());
    int range[2]={255,0};dRange.upload(range);CUDA_OK(cudaMemset(dHist.p,0,256*sizeof(unsigned int)));
    histogramMinMax<<<blocks,256>>>(dLow.p,n,dHist.p,dRange.p);CUDA_OK(cudaGetLastError());
    cdfAndLut<<<1,1>>>(dHist.p,dCdf.p,dLut.p);CUDA_OK(cudaGetLastError());
    unsigned int gh[256],gc[256];dHist.download(gh);dCdf.download(gc);dRange.download(range);
    Hist ch=histogram(low,1),cc=cdf(ch);bool histOk=true,cdfOk=true;for(int i=0;i<256;++i){histOk &= gh[i]==ch[i];cdfOk &= gc[i]==cc[i];}
    std::ofstream report(out/"cuda_measurements.txt"),csv(out/"cuda_histogram_cdf.csv");if(!report||!csv)throw std::runtime_error("Cannot open reports");
    auto both=[&](const std::string& s){std::cout<<s<<'\n';report<<s<<'\n';};
    both(std::string("GPU: ")+prop.name);both("Min/max: "+std::to_string(range[0])+" / "+std::to_string(range[1]));both(std::string("Histogram equality: ")+(histOk?"PASS":"FAIL"));both(std::string("CDF equality: ")+(cdfOk?"PASS":"FAIL"));
    csv<<"intensity,gpu_histogram,gpu_cdf,cpu_histogram,cpu_cdf\n";for(int i=0;i<256;++i)csv<<i<<','<<gh[i]<<','<<gc[i]<<','<<ch[i]<<','<<cc[i]<<'\n';
    bool all=histOk&&cdfOk;int lo=0,hi=255;while(lo<255&&!ch[lo])++lo;while(hi>0&&!ch[hi])--hi;all &= range[0]==lo&&range[1]==hi;
    auto compare=[&](const std::string& label,const cv::Mat& ref){CUDA_OK(cudaGetLastError());cv::Mat actual(src.size(),CV_8UC1);dOut.download(actual.ptr<uchar>());save(out/(label+".png"),actual);double error=mae(actual,ref);both(label+" CPU/GPU MAE: "+std::to_string(error));all &= error==0;};
    save(out/"low_contrast.png",low);save(out/"gaussian_noise.png",gaussian);save(out/"salt_pepper.png",salt);
    stretchGpu<<<blocks,256>>>(dLow.p,dOut.p,n,dRange.p);compare("stretch",stretch(low,1));
    applyLut<<<blocks,256>>>(dLow.p,dOut.p,n,dLut.p);compare("equalize",equalize(low,1));
    tileLuts<<<64,256>>>(dLow.p,w,h,tw,th,dTiles.p);CUDA_OK(cudaGetLastError());claheGpu<<<blocks,256>>>(dLow.p,dOut.p,w,h,tw,th,dTiles.p);compare("clahe",manualCLAHE(low,1));
    meanGpu<<<blocks,256>>>(dGauss.p,dOut.p,w,h);compare("mean3",mean3(gaussian,1));
    medianGpu<<<blocks,256>>>(dSalt.p,dOut.p,w,h);compare("median5",median5(salt,1));
    both(std::string("All CPU/GPU comparisons: ")+(all?"PASS":"DIFFERENCES FOUND"));return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
