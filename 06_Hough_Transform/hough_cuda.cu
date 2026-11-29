#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA(call) do { cudaError_t s = (call); if (s != cudaSuccess) \
    throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(s)); } while (0)

constexpr int angles = 180;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

// Each CUDA thread votes for one (edge pixel, angle) pair.
__global__ void houghVote(const int2* points, int n, const double* cs,
                          const double* sn, int d, int* accumulator) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * angles) return;
    int k = i % angles;
    int2 p = points[i / angles];
    int rho = __double2int_rn(__dadd_rn(__dmul_rn(double(p.x), cs[k]),
                                      __dmul_rn(double(p.y), sn[k])));
    if (rho >= -d && rho <= d)
        atomicAdd(&accumulator[(rho + d) * angles + k], 1);
}

void cpuVote(const std::vector<int2>& points, const std::vector<double>& cs,
             const std::vector<double>& sn, int d, std::vector<int>& accumulator) {
    std::fill(accumulator.begin(), accumulator.end(), 0);
    for (const auto& p : points) for (int k = 0; k < angles; ++k) {
        int rho = cvRound(p.x * cs[k] + p.y * sn[k]);
        if (rho >= -d && rho <= d) ++accumulator[(rho + d) * angles + k];
    }
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end()); return v[v.size()/2];
}
struct Peak { int rho, theta, votes; };
std::vector<Peak> peaks(const std::vector<int>& a, int d, int threshold) {
    std::vector<Peak> all, out;
    for (int r = -d; r <= d; ++r) for (int t = 0; t < angles; ++t) {
        int v = a[(r+d)*angles+t];
        if (v >= threshold) all.push_back({r,t,v});
    }
    std::sort(all.begin(), all.end(), [](const Peak& a, const Peak& b) {
        if (a.votes != b.votes) return a.votes > b.votes;
        if (a.rho != b.rho) return a.rho < b.rho;
        return a.theta < b.theta;
    });
    for (auto p : all) {
        bool near = false;
        for (auto q : out) {
            int dt = std::abs(p.theta-q.theta);
            if ((dt <= 5 && std::abs(p.rho-q.rho)<=10) ||
                (dt >= 175 && std::abs(p.rho+q.rho)<=10)) { near=true; break; }
        }
        if (!near) out.push_back(p);
        if (out.size() >= 12) break;
    }
    return out;
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("Usage: ./hough_cuda input.png cuda_outputs");
        cv::Mat src=cv::imread(argv[1],cv::IMREAD_COLOR), gray, edge;
        if(src.empty()) throw std::runtime_error("Input could not be opened");
        fs::path out=argv[2]; fs::create_directories(out);
        cv::cvtColor(src,gray,cv::COLOR_BGR2GRAY); cv::Canny(gray,edge,50,120,3);
        std::vector<cv::Point> found; cv::findNonZero(edge,found);
        std::vector<int2> points; for(auto p:found) points.push_back(make_int2(p.x,p.y));
        if(points.empty()) throw std::runtime_error("No edge pixels found");
        int d=int(std::ceil(std::hypot(src.cols,src.rows)));
        std::vector<double> cs(angles),sn(angles);
        for(int k=0;k<angles;++k){ double t=k*CV_PI/angles; cs[k]=std::cos(t); sn[k]=std::sin(t); }
        std::vector<int> cpu((2*d+1)*angles),gpu(cpu.size());
        size_t pointBytes=points.size()*sizeof(int2), tableBytes=angles*sizeof(double), accBytes=cpu.size()*sizeof(int);
        int2* dp=nullptr; double *dc=nullptr,*ds=nullptr; int* da=nullptr;
        CUDA(cudaMalloc(&dp,pointBytes)); CUDA(cudaMalloc(&dc,tableBytes));
        CUDA(cudaMalloc(&ds,tableBytes)); CUDA(cudaMalloc(&da,accBytes));
        cudaEvent_t start,stop; CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&stop));
        int threads=256, blocks=(int(points.size())*angles+threads-1)/threads;
        std::vector<double> ct,gt,kt;
        // One warm-up plus 11 measured runs. I/O, allocation, Canny and peak extraction excluded.
        for(int run=-1;run<11;++run){
            auto a=Clock::now(); cpuVote(points,cs,sn,d,cpu); auto b=Clock::now();
            auto c=Clock::now();
            CUDA(cudaMemcpy(dp,points.data(),pointBytes,cudaMemcpyHostToDevice));
            CUDA(cudaMemcpy(dc,cs.data(),tableBytes,cudaMemcpyHostToDevice));
            CUDA(cudaMemcpy(ds,sn.data(),tableBytes,cudaMemcpyHostToDevice));
            CUDA(cudaMemset(da,0,accBytes));
            CUDA(cudaEventRecord(start));
            houghVote<<<blocks,threads>>>(dp,int(points.size()),dc,ds,d,da);
            CUDA(cudaGetLastError()); CUDA(cudaEventRecord(stop)); CUDA(cudaEventSynchronize(stop));
            float kernelMs=0; CUDA(cudaEventElapsedTime(&kernelMs,start,stop));
            CUDA(cudaMemcpy(gpu.data(),da,accBytes,cudaMemcpyDeviceToHost));
            auto e=Clock::now();
            if(run>=0){ct.push_back(std::chrono::duration<double,std::milli>(b-a).count());
                gt.push_back(std::chrono::duration<double,std::milli>(e-c).count()); kt.push_back(kernelMs);}
        }
        CUDA(cudaEventDestroy(start)); CUDA(cudaEventDestroy(stop));
        CUDA(cudaFree(dp)); CUDA(cudaFree(dc)); CUDA(cudaFree(ds)); CUDA(cudaFree(da));
        long long sum=0; size_t diff=0; int maxDiff=0;
        for(size_t i=0;i<gpu.size();++i){sum+=gpu[i]; if(cpu[i]!=gpu[i]) ++diff; maxDiff=std::max(maxDiff,std::abs(cpu[i]-gpu[i]));}
        auto detected=peaks(gpu,d,65);
        cv::Mat acc(2*d+1,angles,CV_32S,gpu.data()), norm, heat;
        cv::normalize(acc,norm,0,255,cv::NORM_MINMAX,CV_8U); cv::applyColorMap(norm,heat,cv::COLORMAP_VIRIDIS);
        cv::Mat draw=src.clone(); std::ofstream csv(out/"cuda_lines.csv"); csv<<"rho,theta_deg,votes\n";
        for(auto p:detected){
            double t=p.theta*CV_PI/angles, c=std::cos(t),s=std::sin(t);
            cv::line(draw,cv::Point(cvRound(p.rho*c-1000*s),cvRound(p.rho*s+1000*c)),
                cv::Point(cvRound(p.rho*c+1000*s),cvRound(p.rho*s-1000*c)),cv::Scalar(255,100,0),1,cv::LINE_AA);
            csv<<p.rho<<','<<p.theta<<','<<p.votes<<'\n';
        }
        if(!cv::imwrite((out/"cuda_accumulator.png").string(),heat) ||
           !cv::imwrite((out/"cuda_lines.png").string(),draw)) throw std::runtime_error("Could not save images");
        cudaDeviceProp prop{}; CUDA(cudaGetDeviceProperties(&prop,0));
        bool pass=diff==0 && sum==static_cast<long long>(points.size())*angles;
        std::ofstream metrics(out/"cuda_measurements.txt");
        auto report=[&](std::ostream& os){os<<std::fixed<<std::setprecision(6)
            <<"GPU: "<<prop.name<<'\n'<<"Edge pixels: "<<points.size()<<'\n'
            <<"CPU voting median (ms): "<<median(ct)<<'\n'
            <<"CUDA kernel median (ms): "<<median(kt)<<'\n'
            <<"CUDA voting + transfers median (ms): "<<median(gt)<<'\n'
            <<"Speedup including transfers: "<<median(ct)/median(gt)<<'\n'
            <<"Accumulator different cells: "<<diff<<'\n'<<"Max cell difference: "<<maxDiff<<'\n'
            <<"Total votes: "<<sum<<" / expected "<<static_cast<long long>(points.size())*angles<<'\n'
            <<"Accumulator equality: "<<(pass?"PASS":"FAIL")<<'\n'<<"Detected lines: "<<detected.size()<<'\n';};
        report(std::cout); report(metrics);
        return pass?0:2;
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n'; return 1;}
}
