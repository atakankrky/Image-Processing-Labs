#include "vectors.hpp"
#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <set>

using namespace std;
using namespace cv;
using namespace features;

struct Region {
    string id;
    Rect rect;
    Descriptor d;
};

ofstream output(const string& name) {
    ofstream f("outputs/"+name);
    f.exceptions(ios::failbit|ios::badbit);
    f<<setprecision(9);
    return f;
}

void tests() {
    Mat a=(Mat_<float>(1,2)<<0,0), b=(Mat_<float>(1,2)<<3,4);
    CV_Assert(distanceL2(a,b)==5 && distanceL2(a,a)==0);
    Mat flat(SIDE,SIDE,CV_8UC3,Scalar(0,0,255));
    auto d=extract(flat);
    CV_Assert(d.color.at<float>(0,448)==1 && d.texture.at<float>(0,255)==1);
    CV_Assert(countNonZero(d.gradient)==0 && abs(norm(d.combined)-1)<1e-6);
    Mat test=(Mat_<uchar>(3,3)<<6,4,3,1,5,7,0,9,2);
    CV_Assert(lbp(test).at<uchar>(1,1)==148);
}

vector<Region> loadRegions(const Mat& image) {
    ifstream in("data/regions.csv");
    vector<Region> regions;
    set<string> names;
    string line;
    getline(in,line);
    while(getline(in,line)) {
        if(line.empty()) continue;
        replace(line.begin(),line.end(),',',' ');
        istringstream s(line);
        Region r;
        auto& box=r.rect;
        if(!(s>>r.id>>box.x>>box.y>>box.width>>box.height) ||
           box.empty() || (box & Rect(0,0,image.cols,image.rows))!=box ||
           !names.insert(r.id).second)
            throw runtime_error("Gecersiz bolge: "+line);
        r.d=extract(image(box));
        regions.push_back(r);
    }
    if(regions.size()<2) throw runtime_error("En az iki bolge gerekli.");
    return regions;
}

void saveRows(const vector<Region>& regions,const string& name,Mat Descriptor::*part) {
    auto file=output(name+".csv");
    int dim=(regions.front().d.*part).cols;
    file<<"id";
    for(int i=0;i<dim;++i) file<<",f"<<i;
    file<<'\n';
    for(const auto& r:regions) {
        const Mat& row=r.d.*part;
        file<<r.id;
        for(int i=0;i<dim;++i) file<<','<<row.at<float>(0,i);
        file<<'\n';
    }
}

void drawRegions(Mat image,const vector<Region>& regions) {
    const Scalar ink(50,244,245), dark(27,26,18);
    for(const auto& r:regions) {
        Rect box=r.rect;
        rectangle(image,box,dark,4);
        rectangle(image,box,ink,2);
        Point pos=box.tl();
        rectangle(image,Rect(pos,Size(26,24)),ink,FILLED);
        putText(image,r.id,pos+Point(6,18),FONT_HERSHEY_SIMPLEX,.58,dark,2,LINE_AA);
    }
    if(!imwrite("outputs/regions.png",image)) throw runtime_error("Gorsel kaydedilemedi.");
}

int main() try {
    tests();
    filesystem::create_directories("outputs");
    Mat image=imread("data/input.png");
    if(image.empty()) throw runtime_error("data/input.png okunamadi.");
    auto regions=loadRegions(image);
    drawRegions(image.clone(),regions);
    saveRows(regions,"color",&Descriptor::color);
    saveRows(regions,"lbp",&Descriptor::texture);
    saveRows(regions,"hog",&Descriptor::gradient);
    saveRows(regions,"gray",&Descriptor::grayHist);
    saveRows(regions,"vectors",&Descriptor::combined);

    auto pairs=output("distances.csv");
    pairs<<"roi_1,roi_2,color,lbp,hog,gray,combined\n";
    auto summary=output("results.txt");
    ostringstream report;
    report<<fixed<<setprecision(6)<<"OpenCV "<<CV_VERSION<<" | ROI: "<<regions.size()
          <<" | "<<SIDE<<" x "<<SIDE<<" | CV_32F\n"
          <<"RGB "<<COLOR_DIM<<" + LBP "<<LBP_DIM<<" + HOG "<<HOG_DIM<<" = "<<DIM
          <<"\nEk gri histogram: 16 (ayri)\n\n";
    double best=1e10;
    string closest;
    for(size_t i=0;i<regions.size();++i) {
        const auto& a=regions[i];
        CV_Assert(distanceL2(a.d.combined,a.d.combined)==0);
        for(size_t j=i+1;j<regions.size();++j) {
            const auto& b=regions[j];
            pairs<<a.id<<','<<b.id;
            for(auto part:{&Descriptor::color,&Descriptor::texture,&Descriptor::gradient,
                           &Descriptor::grayHist,&Descriptor::combined}) {
                const Mat& u=a.d.*part;
                const Mat& v=b.d.*part;
                double value=distanceL2(u,v);
                CV_Assert(abs(value-norm(u,v,NORM_L2))<1e-6 && value==distanceL2(v,u));
                pairs<<','<<value;
            }
            pairs<<'\n';
            double d=distanceL2(a.d.combined,b.d.combined);
            string pair=a.id+" - "+b.id;
            report<<pair<<"   "<<d<<'\n';
            if(d<best) {best=d; closest=pair;}
        }
    }
    report<<"\nEn yakin cift: "<<closest<<" ("<<best<<")\n"
          <<"Histogram, boyut, simetri ve OpenCV uzaklik kontrolleri: PASS\n";
    cout<<report.str();
    summary<<report.str();
    return 0;
} catch(const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
