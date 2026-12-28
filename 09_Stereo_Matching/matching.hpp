#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

namespace stereo {
using cv::Mat;
constexpr int D=32, R=3, K=2*R+1;
constexpr float INF=1e9f;
using Cost = float (*)(const Mat&,const Mat&,int,int,int);

// a = col3 (referans), b = col1. Adayin merkezi (x+d,y).
inline float sad(const Mat& a,const Mat& b,int x,int y,int d) {
    int sum=0;
    for(int j=y-R;j<=y+R;++j) {
        auto u=a.ptr<uchar>(j)+x, v=b.ptr<uchar>(j)+x+d;
        for(int i=-R;i<=R;++i) sum+=std::abs(u[i]-v[i]);
    }
    return float(sum);
}
inline float ssd(const Mat& a,const Mat& b,int x,int y,int d) {
    int sum=0;
    for(int j=y-R;j<=y+R;++j) {
        auto u=a.ptr<uchar>(j)+x, v=b.ptr<uchar>(j)+x+d;
        for(int i=-R;i<=R;++i) {int z=u[i]-v[i]; sum+=z*z;}
    }
    return float(sum);
}
inline float zncc(const Mat& a,const Mat& b,int x,int y,int d) {
    double s=0,t=0,ss=0,tt=0,st=0;
    for(int j=y-R;j<=y+R;++j) {
        auto u=a.ptr<uchar>(j)+x, v=b.ptr<uchar>(j)+x+d;
        for(int i=-R;i<=R;++i) {
            s+=u[i]; t+=v[i]; ss+=u[i]*u[i]; tt+=v[i]*v[i]; st+=u[i]*v[i];
        }
    }
    double n=K*K, vu=n*ss-s*s, vv=n*tt-t*t;
    if(vu<=0 || vv<=0) return INF;
    double corr=(n*st-s*t)/std::sqrt(vu*vv);
    return float(1.0-std::clamp(corr,-1.0,1.0));
}
inline Mat edges(const Mat& a) {
    Mat temp,e;
    cv::GaussianBlur(a,temp,{3,3},0.8);
    cv::Canny(temp,e,45,100);
    return e;
}

// Iki goruntude de sadece kenar merkezlerini eslestirmek icin sparse=true.
inline Mat blocks(const Mat& a,const Mat& b,Cost cost,bool sparse=false) {
    Mat ea,eb;
    if(sparse) {ea=edges(a); eb=edges(b);}
    Mat out(a.size(),CV_32F,cv::Scalar(-1));
    for(int y=R;y<a.rows-R;++y) for(int x=R;x<a.cols-R;++x) {
        if(sparse && !ea.at<uchar>(y,x)) continue;
        float best=INF;
        for(int d=0;d<D && x+d<a.cols-R;++d) {
            if(sparse && !eb.at<uchar>(y,x+d)) continue;
            float c=cost(a,b,x,y,d);
            if(c<best) {best=c;out.at<float>(y,x)=float(d);}
        }
    }
    return out;
}

// Yari global blok eslestirme. Her piksel icin D adet ortalama SAD maliyeti.
inline Mat semiGlobal(const Mat& a,const Mat& b,float p1,float p2) {
    CV_Assert(p2>=p1 && p1>=0);
    const int w=a.cols,h=a.rows;
    const size_t count=size_t(h)*w*D;
    std::vector<float> C(count,INF),S(count,0);
    auto pos=[w](int x,int y){return (y*w+x)*D;};
    auto valid=[=](int x,int y){return x>=R && x<w-R && y>=R && y<h-R;};
    for(int y=R;y<h-R;y++) for(int x=R;x<w-R;x++)
        for(int d=0;d<D && x+d<w-R;d++) C[pos(x,y)+d]=sad(a,b,x,y,d)/(K*K);

    // Her yon icin sinirdan basla ve cizgi boyunca L(p,d) degerlerini topla.
    for(int dy=-1;dy<=1;dy++) for(int dx=-1;dx<=1;dx++) {
        if(!dx && !dy) continue;
        for(int sy=R;sy<h-R;sy++) for(int sx=R;sx<w-R;sx++) {
            if(valid(sx-dx,sy-dy)) continue;
            std::vector<float> prev(D,0),cur(D);
            for(int x=sx,y=sy;valid(x,y);x+=dx,y+=dy) {
                int i=pos(x,y);
                float low=*std::min_element(prev.begin(),prev.end());
                for(int d=0;d<D;d++) {
                    float v=std::min(prev[d],low+p2);
                    if(d>0) v=std::min(v,prev[d-1]+p1);
                    if(d+1<D) v=std::min(v,prev[d+1]+p1);
                    cur[d]=C[i+d]+(v-low);
                    S[i+d]+=cur[d];
                }
                prev.swap(cur);
            }
        }
    }
    Mat out(a.size(),CV_32F,cv::Scalar(-1));
    for(int y=R;y<h-R;y++) for(int x=R;x<w-R;x++) {
        auto first=S.begin()+pos(x,y);
        out.at<float>(y,x)=float(std::min_element(first,first+D)-first);
    }
    return out;
}

inline Mat opencvMatch(const Mat& a,const Mat& b,bool useSGBM) {
    // OpenCV x-d yonunu arar. Yatay cevirme ile col3 referansini koru.
    Mat left,right,raw,disp;
    cv::flip(a,left,1);cv::flip(b,right,1);
    if(useSGBM) {
        auto s=cv::StereoSGBM::create(0,D,K,8*K*K,32*K*K,1,31,5,0,0,
                                    cv::StereoSGBM::MODE_SGBM);
        s->compute(left,right,raw);
    } else {
        auto m=cv::StereoBM::create(D,K);
        m->compute(left,right,raw);
    }
    cv::flip(raw,raw,1);
    raw.convertTo(disp,CV_32F,1.0/16);
    return disp;
}
}
