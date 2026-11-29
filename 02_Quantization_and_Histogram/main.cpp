#include <opencv2/opencv.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

using Hist = std::array<std::uint64_t, 256>;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

// The four non-overlapping quadrants cover every pixel exactly once.
std::array<cv::Rect,4> quadrants(const cv::Mat& image) {
    int x = image.cols/2, y = image.rows/2;
    return {cv::Rect(0,0,x,y), cv::Rect(x,0,image.cols-x,y),
            cv::Rect(0,y,x,image.rows-y), cv::Rect(x,y,image.cols-x,image.rows-y)};
}
void fourThreads(const std::function<void(int)>& f) {
    std::array<std::thread,4> workers;
    for (int i=0;i<4;++i) workers[i]=std::thread([&,i]{ f(i); });
    for (auto& t:workers) t.join();
}
void brightness(const cv::Mat& src, cv::Mat& dst, const cv::Rect& r, int delta) {
    for (int y=r.y;y<r.y+r.height;++y) {
        const auto* a=src.ptr<uchar>(y); auto* b=dst.ptr<uchar>(y);
        for (int x=r.x;x<r.x+r.width;++x)
            b[x]=cv::saturate_cast<uchar>(static_cast<int>(a[x])+delta);
    }
}
Hist histogram(const cv::Mat& src, const cv::Rect& r) {
    Hist h{};
    for (int y=r.y;y<r.y+r.height;++y) {
        const auto* p=src.ptr<uchar>(y);
        for (int x=r.x;x<r.x+r.width;++x) ++h[p[x]];
    }
    return h;
}
void writeImage(const fs::path& path,const cv::Mat& m) {
    if (!cv::imwrite(path.string(),m)) throw std::runtime_error("Cannot write "+path.string());
}
double measure(const std::function<void()>& f, int repeats=11) {
    f(); // warm-up
    std::vector<double> times;
    for(int i=0;i<repeats;++i) {
        auto start=Clock::now(); f(); auto end=Clock::now();
        times.push_back(std::chrono::duration<double,std::milli>(end-start).count());
    }
    std::sort(times.begin(),times.end()); return times[times.size()/2];
}
int main(int argc,char** argv) try {
    if(argc<2 || argc>3) { std::cerr<<"Usage: ./quantization input_image [output_dir]\n"; return 1; }
    const cv::Mat src=cv::imread(argv[1],cv::IMREAD_GRAYSCALE);
    if(src.empty() || src.rows<2 || src.cols<2) throw std::runtime_error("Expected a readable image of at least 2x2");
    const fs::path out=argc==3?argv[2]:"outputs"; fs::create_directories(out);
    const auto regions=quadrants(src);
    const std::array<int,4> deltas{-60,-20,20,60};
    cv::Mat codes(src.size(),CV_8UC1),quantized(src.size(),CV_8UC1),
            single(src.size(),CV_8UC1),parallel(src.size(),CV_8UC1),
            scaled(src.size(),CV_8UC1),scaledOffset(src.size(),CV_8UC1),diff(src.size(),CV_8UC1);
    // 8-bit -> 6-bit: 64 codes (0..63). For viewing, map back to 0..252.
    // PNG still stores 8-bit samples; codes are numerically 6-bit, not bit-packed.
    for(int y=0;y<src.rows;++y) for(int x=0;x<src.cols;++x) {
        const int v=src.at<uchar>(y,x);
        codes.at<uchar>(y,x)=static_cast<uchar>(v>>2);
        quantized.at<uchar>(y,x)=static_cast<uchar>((v>>2)<<2);
        scaled.at<uchar>(y,x)=cv::saturate_cast<uchar>(0.75*v);
        scaledOffset.at<uchar>(y,x)=cv::saturate_cast<uchar>(0.75*v+20.0);
    }
    auto oneBrightness=[&]{ for(int i=0;i<4;++i) brightness(src,single,regions[i],deltas[i]); };
    auto fourBrightness=[&]{ fourThreads([&](int i){brightness(src,parallel,regions[i],deltas[i]);}); };
    double b1=measure(oneBrightness),b4=measure(fourBrightness);
    if(cv::countNonZero(single!=parallel)!=0) throw std::runtime_error("Brightness mismatch");
    Hist h1{},h4{}; std::array<Hist,4> local{};
    auto oneHist=[&]{ h1=histogram(src,cv::Rect(0,0,src.cols,src.rows)); };
    auto fourHist=[&]{
        fourThreads([&](int i){local[i]=histogram(src,regions[i]);});
        h4.fill(0);
        for(const auto& h:local) for(int b=0;b<256;++b) h4[b]+=h[b];
    };
    double htime1=measure(oneHist),htime4=measure(fourHist);
    if(h1!=h4) throw std::runtime_error("Histogram mismatch");
    std::uint64_t sum=0; for(auto n:h4) sum+=n;
    if(sum!=src.total()) throw std::runtime_error("Histogram pixel count mismatch");
    cv::absdiff(scaled,scaledOffset,diff);
    writeImage(out/"original_gray.png",src); writeImage(out/"quantized_codes.png",codes);
    writeImage(out/"quantized_visible.png",quantized); writeImage(out/"brightness_1_thread.png",single);
    writeImage(out/"brightness_4_threads.png",parallel); writeImage(out/"scaled.png",scaled);
    writeImage(out/"scaled_plus_20.png",scaledOffset); writeImage(out/"absolute_difference.png",diff);
    std::ofstream csv(out/"histogram.csv");
    csv<<"intensity,single_thread,four_threads,top_left,top_right,bottom_left,bottom_right\n";
    auto maxBin=*std::max_element(h4.begin(),h4.end());
    cv::Mat plot(300,512,CV_8UC1,cv::Scalar(255));
    for(int i=0;i<256;++i) {
        csv<<i<<','<<h1[i]<<','<<h4[i]; for(const auto& h:local) csv<<','<<h[i]; csv<<'\n';
        int height=static_cast<int>(299.0*h4[i]/maxBin);
        if(height>0) cv::rectangle(plot,cv::Point(i*2,300-height),cv::Point(i*2+1,299),cv::Scalar(0),cv::FILLED);
    }
    writeImage(out/"histogram.png",plot);
    std::ofstream report(out/"measurements.txt");
    auto show=[&](std::ostream& s){
        s<<std::fixed<<std::setprecision(6)<<"Image: "<<src.cols<<" x "<<src.rows<<'\n'
         <<"Median of 11 runs; four-thread timing includes thread creation/join; excludes file I/O.\n"
         <<"Brightness 1 thread (ms): "<<b1<<"\nBrightness 4 threads (ms): "<<b4
         <<"\nBrightness speedup: "<<(b4>0?b1/b4:0)<<'\n'
         <<"Histogram 1 thread (ms): "<<htime1<<"\nHistogram 4 threads (ms): "<<htime4
         <<"\nHistogram speedup: "<<(htime4>0?htime1/htime4:0)<<'\n'
         <<"Brightness equality: PASS\nHistogram equality: PASS\nHistogram pixel count: "<<sum<<'\n'
         <<"Mean (0.75*I): "<<cv::mean(scaled)[0]<<"\nMean (0.75*I+20): "<<cv::mean(scaledOffset)[0]
         <<"\nMean absolute difference: "<<cv::mean(diff)[0]<<'\n';
    };
    show(std::cout); show(report); if(!csv || !report) throw std::runtime_error("Cannot write text output");
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
