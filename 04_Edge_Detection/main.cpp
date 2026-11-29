#include <opencv2/opencv.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <queue>
#include <string>
#include <vector>
namespace fs = std::filesystem;
using namespace cv;
using namespace std;
using Clock = chrono::steady_clock;

// Explicit correlation with replicated boundaries; symmetric kernels are convolution.
Mat correlate(const Mat& img, const Mat& k) {
    CV_Assert(img.type()==CV_32FC1 && k.type()==CV_32FC1);
    Mat out(img.size(), CV_32F);
    int ry=k.rows/2, rx=k.cols/2;
    for(int y=0;y<img.rows;++y) for(int x=0;x<img.cols;++x) {
        float sum=0;
        for(int j=-ry;j<=ry;++j) for(int i=-rx;i<=rx;++i)
            sum += img.at<float>(clamp(y+j,0,img.rows-1),clamp(x+i,0,img.cols-1))*k.at<float>(j+ry,i+rx);
        out.at<float>(y,x)=sum;
    }
    return out;
}
Mat smooth5(const Mat& img) {
    Mat f; img.convertTo(f,CV_32F);
    Mat k(5,5,CV_32F); float sum=0;
    for(int y=0;y<5;++y) for(int x=0;x<5;++x) {
        float v=exp(-((x-2)*(x-2)+(y-2)*(y-2))/2.f);
        k.at<float>(y,x)=v; sum+=v;
    }
    k/=sum; return correlate(f,k);
}
struct Grad { Mat x,y,mag; };
Grad gradient(const Mat& f,bool sobel) {
    float w=sobel?2.f:1.f;
    Mat kx=(Mat_<float>(3,3)<<-1,0,1,-w,0,w,-1,0,1);
    Mat ky=kx.t();
    Grad g{correlate(f,kx),correlate(f,ky),Mat()};
    g.mag.create(f.size(),CV_32F);
    for(int y=0;y<f.rows;++y) for(int x=0;x<f.cols;++x)
        g.mag.at<float>(y,x)=hypot(g.x.at<float>(y,x),g.y.at<float>(y,x));
    return g;
}
Mat nonMaximumSuppression(const Grad& g) {
    Mat out=Mat::zeros(g.mag.size(),CV_32F);
    for(int y=1;y<out.rows-1;++y) for(int x=1;x<out.cols-1;++x) {
        float a=atan2(g.y.at<float>(y,x),g.x.at<float>(y,x))*180.f/CV_PI;
        if(a<0) a+=180; if(a>=180) a-=180;
        int dx=1,dy=0;
        if(a>=22.5f && a<67.5f){dx=1;dy=1;}
        else if(a>=67.5f && a<112.5f){dx=0;dy=1;}
        else if(a>=112.5f && a<157.5f){dx=-1;dy=1;}
        float m=g.mag.at<float>(y,x);
        if(m>=g.mag.at<float>(y+dy,x+dx) && m>=g.mag.at<float>(y-dy,x-dx)) out.at<float>(y,x)=m;
    }
    return out;
}
Mat hysteresisThreshold(const Mat& nms,float low,float high) {
    Mat edges=Mat::zeros(nms.size(),CV_8U); queue<Point> q;
    for(int y=1;y<nms.rows-1;++y) for(int x=1;x<nms.cols-1;++x)
        if(nms.at<float>(y,x)>=high){edges.at<uchar>(y,x)=255;q.emplace(x,y);}
    while(!q.empty()) {
        Point p=q.front();q.pop();
        for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
            int x=p.x+dx,y=p.y+dy;
            if(x<=0||y<=0||x>=nms.cols-1||y>=nms.rows-1) continue;
            if(!edges.at<uchar>(y,x)&&nms.at<float>(y,x)>=low){edges.at<uchar>(y,x)=255;q.emplace(x,y);}
        }
    }
    return edges;
}
Mat manualCanny(const Mat& img) {
    Mat f=smooth5(img); Grad g=gradient(f,true);
    return hysteresisThreshold(nonMaximumSuppression(g),50,100);
}
Mat asFloat(const Mat& img){Mat f;img.convertTo(f,CV_32F);return f;}
Mat lapResponse(const Mat& f){Mat k=(Mat_<float>(3,3)<<0,1,0,1,-4,1,0,1,0);return correlate(f,k);}
Mat logResponse(const Mat& f) {
    Mat k(7,7,CV_32F); float sum=0; float s=1.2f;
    for(int y=0;y<7;++y) for(int x=0;x<7;++x){
        float r2=float((x-3)*(x-3)+(y-3)*(y-3));
        float v=(r2-2*s*s)/(s*s*s*s)*exp(-r2/(2*s*s));k.at<float>(y,x)=v;sum+=v;
    }
    k-=sum/49.f; return correlate(f,k);
}
Mat zeroCross(const Mat& f,float minDiff){
    Mat out=Mat::zeros(f.size(),CV_8U);
    for(int y=1;y<f.rows-1;++y) for(int x=1;x<f.cols-1;++x){
        float a=f.at<float>(y,x); bool hit=false;
        for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx){
            if(!dx&&!dy)continue; float b=f.at<float>(y+dy,x+dx);
            if(((a>=0 && b<0)||(a<0 && b>=0)) && abs(a-b)>=minDiff && abs(a)<=abs(b)) hit=true;
        }
        if(hit)out.at<uchar>(y,x)=255;
    }
    return out;
}
Mat binaryMagnitude(const Mat& f,float t){Mat b; compare(f,t,b,CMP_GE);return b;}
Mat cvCanny(const Mat& img){Mat blur,out;GaussianBlur(img,blur,Size(5,5),1,1,BORDER_REPLICATE);Canny(blur,out,50,100,3,true);return out;}
void saveResponse(const fs::path& dir,const string& name,const Mat& f){Mat absf,u;absdiff(f,Scalar(0),absf);normalize(absf,u,0,255,NORM_MINMAX,CV_8U);imwrite((dir/name).string(),u);}
struct Method {string name;function<Mat(const Mat&)> run;};
struct Score{double p,r,f;};
// Tolerance-based edge matching (not exact pixel correspondence).
Score score(const Mat& pred,const Mat& gt){
    Mat kernel=getStructuringElement(MORPH_ELLIPSE,Size(5,5)),dg,dp,m1,m2;
    dilate(gt,dg,kernel);dilate(pred,dp,kernel);bitwise_and(pred,dg,m1);bitwise_and(gt,dp,m2);
    double p=double(countNonZero(m1))/max(1,countNonZero(pred));
    double r=double(countNonZero(m2))/max(1,countNonZero(gt));return {p,r,p+r?2*p*r/(p+r):0};
}
int main(int argc,char**argv){
    if(argc!=3){cerr<<"Usage: ./edges input.png outputs\n";return 1;}
    Mat img=imread(argv[1],IMREAD_GRAYSCALE);if(img.empty()){cerr<<"Image could not be read\n";return 2;}
    fs::path dir=argv[2];fs::create_directories(dir);setNumThreads(1);
    Mat sm=smooth5(img);Grad p=gradient(sm,false),s=gradient(sm,true);
    imwrite((dir/"01_gaussian.png").string(),[&]{Mat u;sm.convertTo(u,CV_8U);return u;}());
    saveResponse(dir,"02_prewitt_x.png",p.x);saveResponse(dir,"03_prewitt_y.png",p.y);saveResponse(dir,"04_prewitt_magnitude.png",p.mag);
    saveResponse(dir,"05_sobel_x.png",s.x);saveResponse(dir,"06_sobel_y.png",s.y);saveResponse(dir,"07_sobel_magnitude.png",s.mag);
    saveResponse(dir,"08_laplacian_response.png",lapResponse(sm));saveResponse(dir,"09_log_response.png",logResponse(asFloat(img)));
    saveResponse(dir,"10_canny_nms.png",nonMaximumSuppression(s));
    vector<Method> methods={
        {"prewitt_raw",[](const Mat&i){return binaryMagnitude(gradient(asFloat(i),false).mag,75);}},
        {"prewitt_gaussian",[](const Mat&i){return binaryMagnitude(gradient(smooth5(i),false).mag,75);}},
        {"sobel_raw",[](const Mat&i){return binaryMagnitude(gradient(asFloat(i),true).mag,100);}},
        {"sobel_gaussian",[](const Mat&i){return binaryMagnitude(gradient(smooth5(i),true).mag,100);}},
        {"laplacian_raw",[](const Mat&i){return zeroCross(lapResponse(asFloat(i)),15);}},
        {"laplacian_gaussian",[](const Mat&i){return zeroCross(lapResponse(smooth5(i)),15);}},
        {"log_7x7",[](const Mat&i){return zeroCross(logResponse(asFloat(i)),25);}},
        {"canny_opencv",cvCanny},{"canny_manual",manualCanny}
    };
    // Independent synthetic reference, with reproducible Gaussian noise.
    Mat clean(256,256,CV_8U,Scalar(35)),gt=Mat::zeros(clean.size(),CV_8U);
    Rect box(48,48,160,160);rectangle(clean,box,Scalar(215),FILLED);rectangle(gt,box,Scalar(255),1);
    Mat noise(clean.size(),CV_32F),noisy;RNG rng(42);rng.fill(noise,RNG::NORMAL,0,10);Mat n=asFloat(clean)+noise;n.convertTo(noisy,CV_8U);
    imwrite((dir/"synthetic_clean.png").string(),clean);imwrite((dir/"synthetic_noisy.png").string(),noisy);imwrite((dir/"synthetic_reference.png").string(),gt);
    ofstream csv(dir/"measurements.csv");csv<<"method,median_ms,edge_pixels,synthetic_precision_tol2,synthetic_recall_tol2,synthetic_f1_tol2\n";
    cout<<"Median of 5 runs; includes filtering and allocation; excludes I/O.\n";
    cout<<"Accuracy proxy: tolerance-based F1 on noisy synthetic rectangle only.\n";
    for(auto& m:methods){
        Mat result=m.run(img); vector<double> times;
        for(int j=0;j<5;++j){auto a=Clock::now();Mat tmp=m.run(img);auto b=Clock::now();times.push_back(chrono::duration<double,milli>(b-a).count());}
        sort(times.begin(),times.end());Mat syn=m.run(noisy);Score v=score(syn,gt);
        imwrite((dir/(m.name+".png")).string(),result);imwrite((dir/("synthetic_"+m.name+".png")).string(),syn);
        csv<<m.name<<','<<times[2]<<','<<countNonZero(result)<<','<<v.p<<','<<v.r<<','<<v.f<<'\n';
        cout<<m.name<<": "<<times[2]<<" ms, edge pixels="<<countNonZero(result)<<", synthetic F1="<<v.f<<'\n';
    }
    return 0;
}
