#pragma once
#include "features.hpp"

namespace features {
constexpr int SIDE = 128;
constexpr int COLOR_DIM = 8*8*8, LBP_DIM = 256;
constexpr int HOG_DIM = (SIDE/CELL-1)*(SIDE/CELL-1)*4*BINS;
constexpr int DIM = COLOR_DIM + LBP_DIM + HOG_DIM;

struct Descriptor {
    Mat color, texture, gradient, grayHist, combined;
};

// L2 normu sıfır olan öznitelik (ör. sabit bölgede HOG) sıfır kalır.
inline Mat unit(const Mat& v) {
    Mat out;
    cv::normalize(v,out,1,0,cv::NORM_L2,CV_32F);
    return out;
}

inline Descriptor extract(const Mat& roi) {
    CV_Assert(roi.type()==CV_8UC3 && !roi.empty());
    Mat patch,gray;
    cv::resize(roi,patch,cv::Size(SIDE,SIDE),0,0,
               roi.cols>SIDE && roi.rows>SIDE ? cv::INTER_AREA : cv::INTER_LINEAR);
    cv::cvtColor(patch,gray,cv::COLOR_BGR2GRAY);
    Mat codes=lbp(gray);
    Mat rgb=Mat::zeros(1,COLOR_DIM,CV_32F);
    Mat texture=Mat::zeros(1,LBP_DIM,CV_32F);
    Mat intensity=Mat::zeros(1,16,CV_32F);
    for(int y=0;y<SIDE;++y) for(int x=0;x<SIDE;++x) {
        const auto p=patch.at<cv::Vec3b>(y,x);
        // OpenCV BGR okur. Ortak RGB histogramında mavi en hızlı değişir.
        int bin=(p[2]/32)*64+(p[1]/32)*8+p[0]/32;
        rgb.at<float>(0,bin)++;
        texture.at<float>(0,codes.at<uchar>(y,x))++;
        intensity.at<float>(0,gray.at<uchar>(y,x)/16)++;
    }
    for(auto m:{rgb,texture,intensity}) CV_Assert(cv::sum(m)[0]==SIDE*SIDE);
    auto h=hog(gray);
    Descriptor d;
    d.color=unit(rgb);
    d.texture=unit(texture);
    d.gradient=unit(h.blocks.reshape(1,1));
    d.grayHist=unit(intensity);
    Mat row;
    cv::hconcat(std::vector<Mat>{d.color,d.texture,d.gradient},row);
    d.combined=unit(row);
    CV_Assert(d.combined.type()==CV_32FC1 && d.combined.rows==1 &&
              d.combined.cols==DIM && cv::checkRange(d.combined));
    return d;
}

// d(a,b) = sqrt(sum((a_i - b_i)^2)). Küçük uzaklık daha fazla benzerlik demektir.
inline double distanceL2(const Mat& a,const Mat& b) {
    CV_Assert(a.rows==1 && b.rows==1 && a.cols==b.cols &&
              a.type()==CV_32FC1 && b.type()==CV_32FC1 && !a.empty());
    double total=0;
    for(int k=0;k<a.cols;++k) {
        double diff=double(a.at<float>(0,k))-b.at<float>(0,k);
        total+=diff*diff;
    }
    return std::sqrt(total);
}
}
