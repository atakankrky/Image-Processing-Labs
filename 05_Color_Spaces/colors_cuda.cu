#include <cuda_runtime.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
namespace fs=std::filesystem;
#define CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess) throw std::runtime_error(std::string(#x)+": "+cudaGetErrorString(e)); } while(0)
template<class T> struct Device {
    T* p=nullptr; size_t n;
    explicit Device(size_t count):n(count){CHECK(cudaMalloc(&p,n*sizeof(T)));}
    ~Device(){if(p)cudaFree(p);}
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    void upload(const T* src){CHECK(cudaMemcpy(p,src,n*sizeof(T),cudaMemcpyHostToDevice));}
    void download(T* dst){CHECK(cudaMemcpy(dst,p,n*sizeof(T),cudaMemcpyDeviceToHost));}
};
__device__ int ds(int x,int n){return (x+(1<<(n-1)))>>n;}
__device__ unsigned char clamp8(int x){return (unsigned char)(x<0?0:(x>255?255:x));}
__global__ void histogram(const unsigned char* src,int n,unsigned int* hist){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)for(int c=0;c<3;++c)atomicAdd(hist+c*256+src[3*i+c],1u);
}
__global__ void grayKernel(const unsigned char* src,unsigned char* dst,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    int b=src[3*i],g=src[3*i+1],r=src[3*i+2];dst[i]=(3735*b+19235*g+9798*r+16384)>>15;
}
// 0 RGB, 1 HSV, 2 YCrCb, 3 YUV. Integer coefficients match the CPU implementation.
__global__ void convertKernel(const unsigned char* src,unsigned char* dst,int n,int mode,const int* sd,const int* hd){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    int b=src[3*i],g=src[3*i+1],r=src[3*i+2];int a=0,c=0,d=0;
    if(mode==0){a=r;c=g;d=b;}
    else if(mode==1){
        int v=max(r,max(g,b)),delta=v-min(r,min(g,b));
        int s=ds(delta*sd[v],12);int h=v==r?g-b:(v==g?b-r+2*delta:r-g+4*delta);
        h=ds(h*hd[delta],12);if(h<0)h+=180;a=h;c=s;d=v;
    }else{
        a=ds(1868*b+9617*g+4899*r,14);
        if(mode==2){c=ds((r-a)*11682+(128<<14),14);d=ds((b-a)*9241+(128<<14),14);}
        else {c=ds((b-a)*8061+(128<<14),14);d=ds((r-a)*14369+(128<<14),14);}
    }
    dst[3*i]=clamp8(a);dst[3*i+1]=clamp8(c);dst[3*i+2]=clamp8(d);
}
__global__ void paletteKernel(const unsigned char* gray,const unsigned char* lut,unsigned char* dst,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    int k=3*gray[i];for(int c=0;c<3;++c)dst[3*i+c]=lut[k+c];
}
struct PixelStats{double sad,mae,mx;};
PixelStats diffStats(const cv::Mat& a,const cv::Mat& b){
    cv::Mat d;cv::absdiff(a,b,d);cv::Mat flat=d.reshape(1);double mx;cv::minMaxLoc(flat,nullptr,&mx);double sad=cv::sum(flat)[0];return {sad,sad/(a.total()*a.channels()),mx};
}
void save(const fs::path& p,const cv::Mat& m){if(!cv::imwrite(p.string(),m))throw std::runtime_error("Cannot save "+p.string());}
bool report(std::ofstream& f,const std::string& name,const cv::Mat& a,const cv::Mat& b){
    auto e=diffStats(a,b);std::cout<<name<<" SAD="<<e.sad<<" MAE="<<e.mae<<" max="<<e.mx<<'\n';f<<name<<','<<e.sad<<','<<e.mae<<','<<e.mx<<'\n';return e.sad==0;
}
cv::Mat grayGPU(const cv::Mat& src){
    int n=static_cast<int>(src.total());Device<unsigned char> in(3ull*n),out(n);in.upload(src.ptr<unsigned char>());
    grayKernel<<<(n+255)/256,256>>>(in.p,out.p,n);CHECK(cudaGetLastError());cv::Mat g(src.size(),CV_8UC1);out.download(g.ptr<unsigned char>());return g;
}
int main(int argc,char** argv){try{
    if(argc<3){std::cerr<<"Usage: ./colors_cuda input.png cuda_outputs [xray_inputs]\n";return 1;}
    cudaDeviceProp prop{};CHECK(cudaGetDeviceProperties(&prop,0));std::cout<<"GPU: "<<prop.name<<'\n';
    cv::Mat src=cv::imread(argv[1],cv::IMREAD_COLOR);if(src.empty())throw std::runtime_error("Cannot load input");if(!src.isContinuous())src=src.clone();
    fs::path out=argv[2];fs::create_directories(out);int n=static_cast<int>(src.total());int blocks=(n+255)/256;
    Device<unsigned char> in(3ull*n), converted(3ull*n);in.upload(src.ptr<unsigned char>());
    Device<unsigned int> hist(768);CHECK(cudaMemset(hist.p,0,768*sizeof(unsigned int)));histogram<<<blocks,256>>>(in.p,n,hist.p);CHECK(cudaGetLastError());
    std::vector<unsigned int> gh(768),cpu(768);hist.download(gh.data());for(int i=0;i<n;++i)for(int c=0;c<3;++c)++cpu[c*256+src.ptr<unsigned char>()[3*i+c]];
    bool ok=gh==cpu;std::cout<<"Histogram equality: "<<(ok?"PASS":"FAIL")<<'\n';
    std::ofstream hf(out/"histogram_cuda.csv");hf<<"bin,GPU_B,GPU_G,GPU_R,CPU_B,CPU_G,CPU_R\n";
    for(int i=0;i<256;++i){hf<<i;for(int c=0;c<3;++c)hf<<','<<gh[c*256+i];for(int c=0;c<3;++c)hf<<','<<cpu[c*256+i];hf<<'\n';}
    for(int c=0;c<3;++c){cv::Mat plot(300,512,CV_8UC3,cv::Scalar(245,245,245));unsigned int peak=*std::max_element(gh.begin()+c*256,gh.begin()+(c+1)*256);cv::Scalar ink=c==0?cv::Scalar(255,0,0):c==1?cv::Scalar(0,180,0):cv::Scalar(0,0,255);if(peak)for(int i=0;i<256;++i){int height=cvRound(280.0*gh[c*256+i]/peak);if(height)cv::rectangle(plot,cv::Point(2*i,299-height),cv::Point(2*i+1,299),ink,cv::FILLED);}save(out/(std::string("hist_")+"BGR"[c]+"_cuda.png"),plot);}
    std::ofstream f(out/"conversion_errors_cuda.csv");f<<"conversion,SAD,MAE,max_error\n";
    cv::Mat gray=grayGPU(src),ref;cv::cvtColor(src,ref,cv::COLOR_BGR2GRAY);ok=report(f,"GRAY",gray,ref)&&ok;save(out/"gray_cuda.png",gray);
    int sdiv[256]={},hdiv[256]={};for(int i=1;i<256;++i){sdiv[i]=cvRound((255<<12)/double(i));hdiv[i]=cvRound((180<<12)/(6.0*i));}
    Device<int> sd(256),hd(256);sd.upload(sdiv);hd.upload(hdiv);
    const char* names[]={"RGB","HSV","YCrCb","YUV"};const int codes[]={cv::COLOR_BGR2RGB,cv::COLOR_BGR2HSV,cv::COLOR_BGR2YCrCb,cv::COLOR_BGR2YUV};
    const char* labels[4][3]={{"R","G","B"},{"H","S","V"},{"Y","Cr","Cb"},{"Y","U","V"}};
    for(int mode=0;mode<4;++mode){convertKernel<<<blocks,256>>>(in.p,converted.p,n,mode,sd.p,hd.p);CHECK(cudaGetLastError());cv::Mat m(src.size(),CV_8UC3);converted.download(m.ptr<unsigned char>());cv::cvtColor(src,ref,codes[mode]);ok=report(f,names[mode],m,ref)&&ok;std::vector<cv::Mat> ch;cv::split(m,ch);for(int c=0;c<3;++c)save(out/(std::string(names[mode])+"_"+labels[mode][c]+"_cuda.png"),ch[c]);}
    int count=0;
    if(argc>=4){
        cv::Mat ramp(256,1,CV_8UC1),lut;for(int i=0;i<256;++i)ramp.at<unsigned char>(i,0)=i;cv::applyColorMap(ramp,lut,cv::COLORMAP_VIRIDIS);Device<unsigned char> dlut(768);dlut.upload(lut.ptr<unsigned char>());
        std::vector<fs::path> paths;for(const auto& p:fs::directory_iterator(argv[3]))if(p.is_regular_file())paths.push_back(p.path());std::sort(paths.begin(),paths.end());
        std::ofstream xf(out/"xray_cuda.csv");xf<<"file,gray_CPU_GPU_MAE,palette_CPU_GPU_MAE,original_vs_palette_MAE\n";
        for(const auto& p:paths){if(count==5)break;cv::Mat x=cv::imread(p.string(),cv::IMREAD_COLOR);if(x.empty())continue;if(!x.isContinuous())x=x.clone();int size=static_cast<int>(x.total());cv::Mat g=grayGPU(x),color(x.size(),CV_8UC3),cg,cc;Device<unsigned char> dg(size),dc(3ull*size);dg.upload(g.ptr<unsigned char>());paletteKernel<<<(size+255)/256,256>>>(dg.p,dlut.p,dc.p,size);CHECK(cudaGetLastError());dc.download(color.ptr<unsigned char>());cv::cvtColor(x,cg,cv::COLOR_BGR2GRAY);cv::applyColorMap(cg,cc,cv::COLORMAP_VIRIDIS);auto ge=diffStats(g,cg),ce=diffStats(color,cc),oe=diffStats(x,color);ok=(ge.sad==0&&ce.sad==0)&&ok;++count;std::string base="xray_"+std::to_string(count);save(out/(base+"_gray_cuda.png"),g);save(out/(base+"_viridis_cuda.png"),color);xf<<p.filename().string()<<','<<ge.mae<<','<<ce.mae<<','<<oe.mae<<'\n';std::cout<<base<<" gray MAE="<<ge.mae<<" palette MAE="<<ce.mae<<" original vs palette MAE="<<oe.mae<<'\n';}
        std::cout<<"X-ray images processed: "<<count<<" / 5\n";ok=(count==5)&&ok;
    }else std::cout<<"X-ray: not requested\n";
    std::cout<<"All CPU/GPU comparisons: "<<(ok?"PASS":"FAIL")<<'\n';return ok?0:2;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
