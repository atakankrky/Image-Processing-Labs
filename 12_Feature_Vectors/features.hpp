#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace features {
using cv::Mat;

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

}
