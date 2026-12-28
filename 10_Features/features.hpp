#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace features {
using cv::Mat;

// Her piksel icin en sik parlaklik araligini bul. Esitlikte kucuk indis kazanir.
inline Mat localMode(const Mat& gray, int n) {
    CV_Assert(gray.type()==CV_8UC1 && n>0 && n%2==1);
    Mat best(gray.size(),CV_32F,cv::Scalar(-1));
    Mat output=Mat::zeros(gray.size(),CV_8U);
    for(int bin=0;bin<8;++bin) {
        Mat mask, count, take;
        cv::inRange(gray,32*bin,32*bin+31,mask);
        mask/=255;
        cv::boxFilter(mask,count,CV_32F,{n,n},{-1,-1},false,cv::BORDER_REFLECT_101);
        cv::compare(count,best,take,cv::CMP_GT);
        count.copyTo(best,take);
        output.setTo(32*bin,take);
    }
    return output;
}

// Sol ust komsudan baslayip saat yonunde ilerle. Ilk komsu en yuksek bit.
inline Mat lbp(const Mat& gray) {
    const int dx[8]={-1,0,1,1,1,0,-1,-1},dy[8]={-1,-1,-1,0,1,1,1,0};
    Mat padded,out(gray.size(),CV_8U);
    cv::copyMakeBorder(gray,padded,1,1,1,1,cv::BORDER_REFLECT_101);
    for(int y=0;y<gray.rows;++y) for(int x=0;x<gray.cols;++x) {
        int code=0;
        for(int k=0;k<8;++k) {
            int p=padded.at<uchar>(y+1+dy[k],x+1+dx[k]);
            code=2*code+(p>=gray.at<uchar>(y,x));
        }
        out.at<uchar>(y,x)=uchar(code);
    }
    return out;
}

constexpr int CELL=8, BINS=9;
struct Hog {
    Mat cells;   // Her satirda bir hucrenin dokuz yon oyu
    Mat blocks;  // Her satirda 2x2 hucrenin normalize edilmis 36 degeri
    int nx,ny;
};
inline Hog hog(const Mat& gray) {
    CV_Assert(gray.type()==CV_8UC1 && gray.cols>=16 && gray.rows>=16);
    const int nx=gray.cols/CELL,ny=gray.rows/CELL;
    Mat dx,dy;
    cv::Sobel(gray,dx,CV_32F,1,0,1);
    cv::Sobel(gray,dy,CV_32F,0,1,1);
    Mat cells=Mat::zeros(nx*ny,BINS,CV_32F);
    // 180 derece periyodik aci. Komsu iki yone acisal interpolasyonla oy dagit.
    for(int y=0;y<ny*CELL;++y) for(int x=0;x<nx*CELL;++x) {
        float gx=dx.at<float>(y,x),gy=dy.at<float>(y,x);
        float mag=std::hypot(gx,gy);
        if(mag==0) continue;
        double angle=std::atan2(double(gy),double(gx))*180/CV_PI;
        if(angle<0) angle+=180;
        double pos=angle*BINS/180;
        int lo=int(pos)%BINS;
        float alpha=float(pos-std::floor(pos));
        float* hist=cells.ptr<float>((y/CELL)*nx+x/CELL);
        hist[lo]+=(1-alpha)*mag;
        hist[(lo+1)%BINS]+=alpha*mag;
    }
    Mat blocks((ny-1)*(nx-1),4*BINS,CV_32F);
    for(int y=0;y<ny-1;++y) for(int x=0;x<nx-1;++x) {
        float* p=blocks.ptr<float>(y*(nx-1)+x);
        for(int k=0;k<4;++k) {
            auto src=cells.ptr<float>((y+k/2)*nx+x+k%2);
            std::copy(src,src+BINS,p+k*BINS);
        }
        // L2-Hys: normalize et, 0.2 ile sinirla, tekrar normalize et.
        for(int pass=0;pass<2;++pass) {
            double ss=1e-10;
            for(int j=0;j<4*BINS;++j) ss+=double(p[j])*p[j];
            float scale=float(1/std::sqrt(ss));
            for(int j=0;j<4*BINS;++j) {
                p[j]*=scale;
                if(!pass) p[j]=std::min(0.2f,p[j]);
            }
        }
    }
    return {cells,blocks,nx,ny};
}

inline Mat drawHog(const Hog& h) {
    constexpr int step=16;
    Mat view=Mat::zeros(h.ny*step,h.nx*step,CV_8U);
    double peak;
    cv::minMaxLoc(h.cells,nullptr,&peak);
    if(!peak) return view;
    for(int y=0;y<h.ny;y++) for(int x=0;x<h.nx;x++) {
        cv::Point center(x*step+8,y*step+8);
        const float* p=h.cells.ptr<float>(y*h.nx+x);
        std::array<int,BINS> order={0,1,2,3,4,5,6,7,8};
        std::sort(order.begin(),order.end(),[&](int i,int j){return p[i]<p[j];});
        for(int b:order) {
            if(p[b]<=0) continue;
            double theta=b*CV_PI/BINS;
            cv::Point delta(cvRound(7*std::cos(theta)),cvRound(7*std::sin(theta)));
            double intensity=255*std::min(1.0,3.2*std::pow(p[b]/peak,0.65));
            cv::line(view,center-delta,center+delta,cv::Scalar(intensity),1,cv::LINE_AA);
        }
    }
    return view;
}
}
