#include <opencv2/opencv.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
using namespace cv;
using namespace std;
namespace fs=std::filesystem;
using Hist=array<array<uint64_t,256>,3>;
using PixelFn=Vec3b(*)(Vec3b);

// OpenCV imread stores B,G,R, rather than R,G,B.
uchar grayPixel(Vec3b p){return uchar((3735*p[0]+19235*p[1]+9798*p[2]+16384)>>15);}
Mat manualGray(const Mat& src){Mat dst(src.size(),CV_8UC1);for(int y=0;y<src.rows;++y)for(int x=0;x<src.cols;++x)dst.at<uchar>(y,x)=grayPixel(src.at<Vec3b>(y,x));return dst;}
Hist manualHistogram(const Mat& src){Hist h{};for(int y=0;y<src.rows;++y)for(int x=0;x<src.cols;++x){auto p=src.at<Vec3b>(y,x);for(int c=0;c<3;++c)++h[c][p[c]];}return h;}
int descale(int x,int n){return (x+(1<<(n-1)))>>n;}
Vec3b bgrToRgb(Vec3b p){return Vec3b(p[2],p[1],p[0]);}
Vec3b bgrToYCrCb(Vec3b p){int b=p[0],g=p[1],r=p[2];int y=descale(1868*b+9617*g+4899*r,14);return Vec3b(uchar(y),saturate_cast<uchar>(descale((r-y)*11682+(128<<14),14)),saturate_cast<uchar>(descale((b-y)*9241+(128<<14),14)));}
Vec3b bgrToYuv(Vec3b p){int b=p[0],g=p[1],r=p[2];int y=descale(1868*b+9617*g+4899*r,14);return Vec3b(uchar(y),saturate_cast<uchar>(descale((b-y)*8061+(128<<14),14)),saturate_cast<uchar>(descale((r-y)*14369+(128<<14),14)));}
Vec3b bgrToHsv(Vec3b p){
    // Fixed-point evaluation of hue and saturation (8-bit OpenCV range).
    static const auto sdiv=[](){array<int,256>a{};for(int i=1;i<256;++i)a[i]=cvRound((255<<12)/double(i));return a;}();
    static const auto hdiv=[](){array<int,256>a{};for(int i=1;i<256;++i)a[i]=cvRound((180<<12)/(6.0*i));return a;}();
    int b=p[0],g=p[1],r=p[2],v=max({r,g,b}),d=v-min({r,g,b});
    int s=descale(d*sdiv[v],12);int h=(v==r)?g-b:(v==g)?b-r+2*d:r-g+4*d;
    h=descale(h*hdiv[d],12);if(h<0)h+=180;return Vec3b(uchar(h),uchar(s),uchar(v));
}
Mat convertManual(const Mat& src,PixelFn fn){Mat dst(src.size(),CV_8UC3);for(int y=0;y<src.rows;++y)for(int x=0;x<src.cols;++x)dst.at<Vec3b>(y,x)=fn(src.at<Vec3b>(y,x));return dst;}
struct PixelError{double sum,mae,maxError;};
PixelError calculatePixelError(const Mat& a,const Mat& b){Mat d;absdiff(a,b,d);Mat flat=d.reshape(1);double mx;minMaxLoc(flat,nullptr,&mx);double total=sum(flat)[0];return {total,total/(a.total()*a.channels()),mx};}
void report(ofstream& f,const string& name,const Mat& a,const Mat& b){auto e=calculatePixelError(a,b);cout<<name<<" SAD="<<e.sum<<" MAE="<<e.mae<<" max="<<e.maxError<<'\n';f<<name<<','<<e.sum<<','<<e.mae<<','<<e.maxError<<'\n';}
void saveChannels(const Mat& m,const fs::path& out,const string& prefix,const array<string,3>& labels){vector<Mat> v;split(m,v);for(int c=0;c<3;++c)imwrite((out/(prefix+"_"+labels[c]+".png")).string(),v[c]);}
void xray(const fs::path& dir,const fs::path& out){
    if(!fs::exists(dir)){cout<<"X-ray: no dataset folder; skipped.\n";return;}
    vector<fs::path> paths;for(auto& p:fs::directory_iterator(dir))if(p.is_regular_file())paths.push_back(p.path());sort(paths.begin(),paths.end());
    ofstream csv(out/"xray_measurements.csv");csv<<"file,width,height,original_vs_palette_MAE,original_vs_gray_BGR_MAE\n";
    int n=0;for(auto& p:paths){if(n==5)break;Mat src=imread(p.string(),IMREAD_COLOR);if(src.empty())continue;++n;
        Mat gray=manualGray(src),color,grayBgr;applyColorMap(gray,color,COLORMAP_VIRIDIS);cvtColor(gray,grayBgr,COLOR_GRAY2BGR);
        string base="xray_"+to_string(n);imwrite((out/(base+"_gray.png")).string(),gray);imwrite((out/(base+"_viridis.png")).string(),color);
        auto e=calculatePixelError(src,color),g=calculatePixelError(src,grayBgr);csv<<p.filename().string()<<','<<src.cols<<','<<src.rows<<','<<e.mae<<','<<g.mae<<'\n';cout<<base<<" "<<p.filename()<<": palette MAE="<<e.mae<<'\n';
    }cout<<"X-ray images processed: "<<n<<" / 5\n";
}
int main(int argc,char** argv){
    if(argc<3){cerr<<"Usage: ./colors input.png outputs [xray_inputs]\n";return 1;}
    Mat src=imread(argv[1],IMREAD_COLOR);if(src.empty()){cerr<<"Cannot load input\n";return 1;}fs::path out=argv[2];fs::create_directories(out);
    Hist h=manualHistogram(src);vector<Mat> channels;split(src,channels);array<string,3> labels={"B","G","R"};
    ofstream histFile(out/"histogram.csv");histFile<<"bin,manual_B,manual_G,manual_R,opencv_B,opencv_G,opencv_R\n";
    array<Mat,3> ref;int bins=256;float ranges[]={0,256};const float* r[]={ranges};int ch=0;
    for(int c=0;c<3;++c)calcHist(&channels[c],1,&ch,Mat(),ref[c],1,&bins,r);
    for(int i=0;i<256;++i){histFile<<i;for(int c=0;c<3;++c)histFile<<','<<h[c][i];for(int c=0;c<3;++c)histFile<<','<<ref[c].at<float>(i);histFile<<'\n';}
    for(int c=0;c<3;++c){uint64_t total=0;double sad=0;for(int i=0;i<256;++i){total+=h[c][i];sad+=abs(double(h[c][i])-ref[c].at<float>(i));}cout<<"Histogram "<<labels[c]<<" total="<<total<<" SAD="<<sad<<'\n';}
    for(int c=0;c<3;++c){Mat plot(300,512,CV_8UC3,Scalar(245,245,245));uint64_t peak=*max_element(h[c].begin(),h[c].end());Scalar ink=c==0?Scalar(255,0,0):c==1?Scalar(0,180,0):Scalar(0,0,255);if(peak)for(int i=0;i<256;++i){int height=cvRound(280.0*h[c][i]/peak);if(height)rectangle(plot,Point(2*i,299-height),Point(2*i+1,299),ink,FILLED);}imwrite((out/("hist_"+labels[c]+".png")).string(),plot);}
    ofstream results(out/"conversion_errors.csv");results<<"conversion,SAD,MAE,max_error\n";
    Mat gray=manualGray(src),refGray;cvtColor(src,refGray,COLOR_BGR2GRAY);report(results,"GRAY",gray,refGray);imwrite((out/"gray_manual.png").string(),gray);imwrite((out/"gray_opencv.png").string(),refGray);
    struct Conversion{string name;PixelFn fn;int code;array<string,3> labels;};
    vector<Conversion> conversions={{"RGB",bgrToRgb,COLOR_BGR2RGB,{"R","G","B"}},{"HSV",bgrToHsv,COLOR_BGR2HSV,{"H","S","V"}},{"YCrCb",bgrToYCrCb,COLOR_BGR2YCrCb,{"Y","Cr","Cb"}},{"YUV",bgrToYuv,COLOR_BGR2YUV,{"Y","U","V"}}};
    for(const auto& c:conversions){Mat a=convertManual(src,c.fn),b;cvtColor(src,b,c.code);report(results,c.name,a,b);saveChannels(a,out,c.name+"_manual",c.labels);saveChannels(b,out,c.name+"_opencv",c.labels);}
    if(argc>=4)xray(argv[3],out);else cout<<"X-ray: not requested.\n";
    return 0;
}
