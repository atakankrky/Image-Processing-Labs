#include <opencv2/opencv.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>
using Hist = std::array<uint64_t,256>;
namespace fs = std::filesystem;

// Independent contiguous ranges, with one worker per range.
template<class F> void ranges(int n, int workers, F fn) {
    if(workers == 1) { fn(0,n,0); return; }
    std::vector<std::thread> threads;
    for(int i=0;i<workers;++i) threads.emplace_back([&,i]{fn(n*i/workers,n*(i+1)/workers,i);});
    for(auto& t:threads) t.join();
}
int clamp8(double v) { return std::clamp(int(std::lround(v)),0,255); }
Hist histogram(const cv::Mat& src,int workers) {
    std::vector<Hist> locals(workers, Hist{});
    ranges(src.rows,workers,[&](int a,int b,int i){
        for(int y=a;y<b;++y) for(int x=0;x<src.cols;++x) ++locals[i][src.at<uchar>(y,x)];
    });
    Hist h{}; for(const auto& local:locals) for(int i=0;i<256;++i) h[i]+=local[i]; return h;
}
// Linear contrast stretch; no normalize/minMaxLoc.
cv::Mat stretch(const cv::Mat& src,int workers) {
    int lo=255, hi=0; for(int y=0;y<src.rows;++y) for(int x=0;x<src.cols;++x){int v=src.at<uchar>(y,x);lo=std::min(lo,v);hi=std::max(hi,v);}
    cv::Mat dst(src.size(),CV_8UC1);
    ranges(src.rows,workers,[&](int a,int b,int){for(int y=a;y<b;++y) for(int x=0;x<src.cols;++x) dst.at<uchar>(y,x)=hi==lo?src.at<uchar>(y,x):clamp8(255.0*(src.at<uchar>(y,x)-lo)/(hi-lo));});
    return dst;
}
Hist cdf(const Hist& h) { Hist c{}; c[0]=h[0]; for(int i=1;i<256;++i)c[i]=c[i-1]+h[i]; return c; }
cv::Mat equalize(const cv::Mat& src,int workers) {
    Hist c=cdf(histogram(src,workers)); uint64_t first=0;for(auto v:c)if(v){first=v;break;}
    cv::Mat dst(src.size(),CV_8UC1);
    ranges(src.rows,workers,[&](int a,int b,int){for(int y=a;y<b;++y)for(int x=0;x<src.cols;++x){int v=src.at<uchar>(y,x);dst.at<uchar>(y,x)=c[255]==first?v:clamp8(255.0*(double(c[v])-first)/(c[255]-first));}});
    return dst;
}
// Reflect-101 boundary, same convention as the default OpenCV blur.
int reflect101(int x,int n) {if(n<=1)return 0;while(x<0||x>=n){if(x<0)x=-x;else x=2*n-2-x;}return x;}
// CLAHE: clip tile histograms, redistribute surplus, compute local CDF LUTs,
// then bilinearly interpolate the four surrounding tile-center LUTs.
cv::Mat manualCLAHE(const cv::Mat& src,int workers,double clipLimit=2.0,int grid=8) {
    int tw=(src.cols+grid-1)/grid, th=(src.rows+grid-1)/grid, area=tw*th;
    using Lut=std::array<uchar,256>; std::vector<Lut> luts(grid*grid);
    int limit=std::max(1,int(clipLimit*area/256));
    ranges(grid*grid,workers,[&](int a,int b,int){for(int t=a;t<b;++t){
        int ty=t/grid, tx=t%grid;std::array<int,256> h{};
        for(int j=0;j<th;++j)for(int i=0;i<tw;++i)++h[src.at<uchar>(reflect101(ty*th+j,src.rows),reflect101(tx*tw+i,src.cols))];
        int extra=0;for(auto& v:h)if(v>limit){extra+=v-limit;v=limit;}
        int base=extra/256, rem=extra%256; for(auto& v:h)v+=base;
        if(rem){int step=std::max(256/rem,1);for(int k=0;k<256&&rem>0;k+=step,--rem)++h[k];}
        int sum=0;for(int i=0;i<256;++i){sum+=h[i];luts[t][i]=clamp8(255.0*sum/area);}
    }});
    cv::Mat dst(src.size(),CV_8UC1);
    ranges(src.rows,workers,[&](int a,int b,int){for(int y=a;y<b;++y)for(int x=0;x<src.cols;++x){
        double fx=double(x)/tw-0.5,fy=double(y)/th-0.5;
        int ix=int(std::floor(fx)),iy=int(std::floor(fy));double wx=fx-ix,wy=fy-iy;
        int x0=std::clamp(ix,0,grid-1),x1=std::clamp(ix+1,0,grid-1),y0=std::clamp(iy,0,grid-1),y1=std::clamp(iy+1,0,grid-1);
        int v=src.at<uchar>(y,x);
        double top=(1-wx)*luts[y0*grid+x0][v]+wx*luts[y0*grid+x1][v];
        double bottom=(1-wx)*luts[y1*grid+x0][v]+wx*luts[y1*grid+x1][v];
        dst.at<uchar>(y,x)=clamp8((1-wy)*top+wy*bottom);
    }});return dst;
}
// 3x3 box convolution: symmetric kernel 1/9, manual boundary handling.
cv::Mat mean3(const cv::Mat& src,int workers) {
    cv::Mat dst(src.size(),CV_8UC1);
    ranges(src.rows,workers,[&](int a,int b,int){for(int y=a;y<b;++y)for(int x=0;x<src.cols;++x){int sum=0;for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx)sum+=src.at<uchar>(reflect101(y+dy,src.rows),reflect101(x+dx,src.cols));dst.at<uchar>(y,x)=clamp8(sum/9.0);}});return dst;
}
// 5x5 median: replicate edge pixels like OpenCV medianBlur.
cv::Mat median5(const cv::Mat& src,int workers) {
    cv::Mat dst(src.size(),CV_8UC1);
    ranges(src.rows,workers,[&](int a,int b,int){for(int y=a;y<b;++y)for(int x=0;x<src.cols;++x){std::array<uchar,25> w{};int k=0;for(int dy=-2;dy<=2;++dy)for(int dx=-2;dx<=2;++dx)w[k++]=src.at<uchar>(std::clamp(y+dy,0,src.rows-1),std::clamp(x+dx,0,src.cols-1));std::nth_element(w.begin(),w.begin()+12,w.end());dst.at<uchar>(y,x)=w[12];}});return dst;
}
double mae(const cv::Mat& a,const cv::Mat& b){return cv::norm(a,b,cv::NORM_L1)/a.total();}
void save(const fs::path& p,const cv::Mat& img){if(!cv::imwrite(p.string(),img))throw std::runtime_error("Cannot write "+p.string());}
int main(int argc,char** argv) try {
    cv::Mat src=cv::imread(argc>1?argv[1]:"input.png",cv::IMREAD_GRAYSCALE);if(src.empty())throw std::runtime_error("Invalid input image");
    fs::path out=argc>2?argv[2]:"outputs";fs::create_directories(out);
    cv::Mat low(src.size(),CV_8UC1),gaussian=src.clone(),salt=src.clone();
    std::mt19937 rng(42);std::normal_distribution<double> normal(0,18);std::uniform_real_distribution<double> uniform(0,1);
    for(int y=0;y<src.rows;++y)for(int x=0;x<src.cols;++x){int v=src.at<uchar>(y,x);low.at<uchar>(y,x)=clamp8(60+0.5*v);gaussian.at<uchar>(y,x)=clamp8(v+normal(rng));double p=uniform(rng);if(p<0.04)salt.at<uchar>(y,x)=0;else if(p>0.96)salt.at<uchar>(y,x)=255;}
    auto st=stretch(low,4),eq=equalize(low,4),clahe=manualCLAHE(low,4),avg=mean3(gaussian,4),med=median5(salt,4);
    cv::Mat refClahe,refMedian;cv::createCLAHE(2.0,cv::Size(8,8))->apply(low,refClahe);cv::medianBlur(salt,refMedian,5);
    save(out/"01_original.png",src);save(out/"02_low_contrast.png",low);save(out/"03_stretched.png",st);save(out/"04_equalized.png",eq);save(out/"05_clahe_opencv.png",refClahe);save(out/"06_clahe_manual.png",clahe);save(out/"07_gaussian_noise.png",gaussian);save(out/"08_mean3.png",avg);save(out/"09_salt_pepper.png",salt);save(out/"10_median_opencv.png",refMedian);save(out/"11_median_manual.png",med);
    Hist h=histogram(low,4),c=cdf(h),eh=histogram(eq,4);std::ofstream csv(out/"histogram_cdf.csv");csv<<"intensity,count,cdf_count,cdf_normalized,equalized_count\n";for(int i=0;i<256;++i)csv<<i<<','<<h[i]<<','<<c[i]<<','<<double(c[i])/src.total()<<','<<eh[i]<<'\n';
    int lo=0,hi=255;while(lo<255&&!h[lo])++lo;while(hi>0&&!h[hi])--hi;
    std::ofstream report(out/"measurements.txt");
    auto show=[&](std::ostream& s){s<<"Input low contrast min/max: "<<lo<<" / "<<hi<<'\n'<<"Histogram sum: "<<c[255]<<" (expected "<<src.total()<<")\n"<<"CLAHE manual vs OpenCV MAE: "<<mae(clahe,refClahe)<<'\n'<<"Median manual vs OpenCV MAE: "<<mae(med,refMedian)<<'\n'<<"Gaussian noise MAE before/after mean: "<<mae(gaussian,src)<<" / "<<mae(avg,src)<<'\n'<<"Salt-pepper MAE before/after median: "<<mae(salt,src)<<" / "<<mae(med,src)<<'\n'<<"Single vs four thread MAE (stretch/equalize/CLAHE/mean/median): "<<mae(st,stretch(low,1))<<" / "<<mae(eq,equalize(low,1))<<" / "<<mae(clahe,manualCLAHE(low,1))<<" / "<<mae(avg,mean3(gaussian,1))<<" / "<<mae(med,median5(salt,1))<<'\n';};
    show(std::cout);show(report);if(!csv||!report)throw std::runtime_error("Cannot write report");return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
