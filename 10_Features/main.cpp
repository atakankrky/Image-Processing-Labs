#include "features.hpp"
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <numeric>

using namespace cv;
using namespace std;
using namespace features;

void save(const string& name,const Mat& img) {
    if(!imwrite("outputs/"+name+".png",img)) throw runtime_error(name);
}
ofstream fileOut(const string& name) {
    ofstream f("outputs/"+name);
    f.exceptions(ios::failbit|ios::badbit);
    f<<setprecision(8);
    return f;
}

// Hizli yontemi tum piksellerde dogrudan sayim ile karsilastir.
void checkLocal(const Mat& gray,const Mat& result,int n) {
    Mat p;
    int r=n/2;
    copyMakeBorder(gray,p,r,r,r,r,BORDER_REFLECT_101);
    for(int y=0;y<gray.rows;y++) for(int x=0;x<gray.cols;x++) {
        int counts[8]={};
        for(int j=0;j<n;j++) for(int i=0;i<n;i++)
            counts[p.at<uchar>(y+j,x+i)/32]++;
        int bin=int(max_element(counts,counts+8)-counts);
        CV_Assert(result.at<uchar>(y,x)==bin*32);
    }
}
void tests() {
    Mat levels=(Mat_<uchar>(1,6)<<0,31,32,63,224,255);
    Mat expected=(Mat_<uchar>(1,6)<<0,0,32,32,224,224);
    CV_Assert(norm(localMode(levels,1),expected,NORM_INF)==0);
    Mat tie=(Mat_<uchar>(3,3)<<70,70,70,70,200,200,200,200,230);
    CV_Assert(localMode(tie,3).at<uchar>(1,1)==64);
    Mat patch=(Mat_<uchar>(3,3)<<6,4,3,1,5,7,0,9,2);
    CV_Assert(lbp(patch).at<uchar>(1,1)==148);
    Mat uniform(24,24,CV_8U,Scalar(125));
    CV_Assert(countNonZero(lbp(uniform)!=255)==0);
    CV_Assert(countNonZero(hog(uniform).blocks)==0);
    Mat ramp(24,24,CV_8U);
    for(int x=0;x<24;x++) ramp.col(x).setTo(5*x);
    Hog h=hog(ramp);
    CV_Assert(countNonZero(h.cells.colRange(1,9))==0);
    CV_Assert(h.cells.at<float>(4,0)==640);
    CV_Assert(abs(norm(h.blocks.row(0))-1)<1e-5);
}
void hogCsv(const Hog& h) {
    auto out=fileOut("hog.csv");
    out<<"block_x,block_y";
    for(int i=0;i<4;i++) for(int j=0;j<BINS;j++) out<<",cell"<<i<<"_"<<j*20<<"deg";
    out<<'\n';
    for(int i=0;i<h.blocks.rows;i++) {
        out<<i%(h.nx-1)<<','<<i/(h.nx-1);
        for(int j=0;j<h.blocks.cols;j++) out<<','<<h.blocks.at<float>(i,j);
        out<<'\n';
    }
}
struct PointsResult {Mat image; int count,width;};
PointsResult describe(const Mat& color,const Mat& gray,const Ptr<Feature2D>& algo,
                      const string& name,Scalar ink) {
    vector<KeyPoint> key;
    Mat desc;
    algo->detectAndCompute(gray,noArray(),key,desc);
    CV_Assert(!desc.empty() && desc.rows==int(key.size()));
    CV_Assert(desc.cols==algo->descriptorSize() && checkRange(desc));
    auto csv=fileOut(name+".csv");
    csv<<"x,y,size,angle,response,octave";
    for(int j=0;j<desc.cols;j++) csv<<",d"<<j;
    csv<<'\n';
    for(int i=0;i<desc.rows;i++) {
        const auto& k=key[i];
        csv<<k.pt.x<<','<<k.pt.y<<','<<k.size<<','<<k.angle<<','<<k.response<<','<<k.octave;
        for(int j=0;j<desc.cols;j++) {
            if(desc.type()==CV_8U) csv<<','<<int(desc.at<uchar>(i,j));
            else csv<<','<<desc.at<float>(i,j);
        }
        csv<<'\n';
    }
    // CSV tum noktalari tutar. Gorselde ust uste binen noktalarin guclu olanini tut.
    stable_sort(key.begin(),key.end(),[](const KeyPoint& a,const KeyPoint& b){
        return a.response>b.response;
    });
    vector<KeyPoint> visible;
    for(auto k:key) {
        k.size=clamp(k.size,10.f,30.f);
        bool crowded=any_of(visible.begin(),visible.end(),[&](const KeyPoint& other) {
            return norm(k.pt-other.pt)<(k.size+other.size)*0.45+4;
        });
        if(!crowded) visible.push_back(k);
        if(visible.size()==120) break;
    }
    Mat vis;
    drawKeypoints(color,visible,vis,ink,DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
    save(name,vis);
    return {vis,desc.rows,desc.cols};
}
void panel(const vector<pair<string,Mat>>& views) {
    const int w=450,h=300,g=14,title=40;
    Mat all(2*(h+title)+g,3*w+4*g,CV_8UC3,Scalar(36,29,24));
    for(int i=0;i<int(views.size());i++) {
        int x=g+(i%3)*(w+g),y=(i/3)*(h+title);
        Mat img,small;
        if(views[i].second.channels()==1) cvtColor(views[i].second,img,COLOR_GRAY2BGR);
        else img=views[i].second;
        resize(img,small,{w,h},0,0,INTER_AREA);
        small.copyTo(all(Rect(x,y+title,w,h)));
        putText(all,views[i].first,{x+2,y+27},FONT_HERSHEY_SIMPLEX,0.59,Scalar(242,239,232),1,LINE_AA);
    }
    save("comparison",all);
}
int main() try {
    setNumThreads(1);
    tests();
    filesystem::create_directories("outputs");
    Mat color=imread("data/input.png",IMREAD_COLOR),gray;
    if(color.empty()) throw runtime_error("data/input.png okunamadi.");
    cvtColor(color,gray,COLOR_BGR2GRAY);
    const int n=5;
    Mat local=localMode(gray,n),texture=lbp(gray);
    checkLocal(gray,local,n);
    save("gray",gray); save("local_histogram",local);save("lbp",texture);
    array<int,8> modes{};
    array<int,256> codes{};
    for(int y=0;y<gray.rows;y++) for(int x=0;x<gray.cols;x++) {
        modes.at(local.at<uchar>(y,x)/32)++;
        codes.at(texture.at<uchar>(y,x))++;
    }
    int total=accumulate(codes.begin(),codes.end(),0);
    CV_Assert(total==int(gray.total()) && accumulate(modes.begin(),modes.end(),0)==total);
    auto hist=fileOut("histograms.csv");
    hist<<"value,lbp_count,local_mode_count\n";
    for(int k=0;k<256;k++) hist<<k<<','<<codes[k]<<','<<(k%32==0?modes[k/32]:0)<<'\n';
    Hog h=hog(gray);
    CV_Assert(checkRange(h.blocks) && h.blocks.cols==36);
    for(int i=0;i<h.blocks.rows;++i) {
        double length=norm(h.blocks.row(i));
        CV_Assert(length==0 || abs(length-1)<1e-4);
    }
    Mat hv=drawHog(h);
    save("hog",hv);hogCsv(h);
    auto sift=describe(color,gray,SIFT::create(), "sift",Scalar(83,255,100));
    auto orb=describe(color,gray,ORB::create(500),"orb",Scalar(255,235,45));
    panel({{"01   Orijinal",color},{"02   Yerel histogram  /  5 x 5",local},{"03   LBP  /  8 komsu",texture},
           {"04   HOG  /  9 yon",hv},{"05   SIFT  /  "+to_string(sift.count)+" nokta",sift.image},
           {"06   ORB  /  "+to_string(orb.count)+" nokta",orb.image}});
    auto results=fileOut("results.txt");
    for(ostream* out:vector<ostream*>{&cout,&results}) {
        *out<<"OpenCV "<<CV_VERSION<<" | Image: "<<gray.cols<<" x "<<gray.rows<<'\n'
            <<"Local histogram (5x5, 8 bins): PASS | pixels checked: "<<total<<'\n'
            <<"Local output counts (0,32,...,224): ";
        for(int c:modes) *out<<c<<' ';
        *out<<"\nLBP histogram sum: "<<total<<" | distinct codes: "<<count_if(codes.begin(),codes.end(),[](int v){return v>0;})<<'\n'
            <<"HOG: "<<h.nx<<" x "<<h.ny<<" cells | "<<h.blocks.rows<<" blocks x "<<h.blocks.cols<<" = "<<h.blocks.total()<<" values\n"
            <<"SIFT: "<<sift.count<<" keypoints | "<<sift.width<<" floats per descriptor\n"
            <<"ORB: "<<orb.count<<" keypoints | "<<orb.width<<" bytes per descriptor\n"
            <<"LBP, HOG and descriptor checks: PASS\n";
    }
    return 0;
} catch(const exception& error) {cerr<<error.what()<<'\n';return 1;}
