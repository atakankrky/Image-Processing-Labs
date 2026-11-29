#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
using namespace cv;
using namespace std;
namespace fs=std::filesystem;
struct Trig {
    vector<double> c,s;
    explicit Trig(int n,double span):c(n),s(n) {
        for(int i=0;i<n;++i){double a=i*span/n;c[i]=cos(a);s[i]=sin(a);}
    }
};
struct LinePeak{int rho,theta,votes;};
struct CirclePeak{int x,y,r,votes;};
Mat lineVotes(const Mat& edge,const Trig& t,int d){
    Mat a=Mat::zeros(2*d+1,180,CV_32S);
    vector<Point> points;findNonZero(edge,points);
    for(const auto& p:points)for(int k=0;k<180;++k){
        int rho=cvRound(p.x*t.c[k]+p.y*t.s[k]);
        ++a.at<int>(rho+d,k); // explicit vote for rho=x*cos(theta)+y*sin(theta)
    }
    return a;
}
vector<LinePeak> linePeaks(const Mat& a,int d,int threshold){
    vector<LinePeak> all,out;
    for(int y=0;y<a.rows;++y)for(int t=0;t<a.cols;++t){int v=a.at<int>(y,t);if(v>=threshold)all.push_back({y-d,t,v});}
    sort(all.begin(),all.end(),[](auto a,auto b){return a.votes>b.votes;});
    for(auto p:all){bool near=false;for(auto q:out){int dt=abs(p.theta-q.theta);if((dt<=5 && abs(p.rho-q.rho)<=10)||(dt>=175 && abs(p.rho+q.rho)<=10)){near=true;break;}}
        if(!near)out.push_back(p);if(out.size()>=12)break;
    }return out;
}
void drawLine(Mat& image,double rho,double theta,Scalar color){
    double c=cos(theta),s=sin(theta);Point a(cvRound(rho*c-1000*s),cvRound(rho*s+1000*c)),b(cvRound(rho*c+1000*s),cvRound(rho*s-1000*c));line(image,a,b,color,1,LINE_AA);
}
// Index order: radius, y, x. All three dimensions are retained during voting.
struct CircleAccumulator{
    int width,height,rmin,rmax;vector<int> v;
    CircleAccumulator(int w,int h,int lo,int hi):width(w),height(h),rmin(lo),rmax(hi),v(size_t(w)*h*(hi-lo+1),0){}
    size_t idx(int x,int y,int r)const{return (size_t(r-rmin)*height+y)*width+x;}
    int& at(int x,int y,int r){return v[idx(x,y,r)];}
    int at(int x,int y,int r)const{return v[idx(x,y,r)];}
    bool inside(int x,int y)const{return x>=0&&x<width&&y>=0&&y<height;}
};
CircleAccumulator circleVotes(const Mat& edge,const Trig& t,int lo,int hi,int gap=0){
    CircleAccumulator a(edge.cols,edge.rows,lo,hi);
    vector<Point> points;findNonZero(edge,points);
    Mat nearby; // tolerance for rasterized edge positions, only for paired-ring voting
    if(gap>0)dilate(edge,nearby,getStructuringElement(MORPH_RECT,Size(3,3)));
    for(int r=lo;r<=hi;++r){
        vector<Point> inner(t.c.size()),outer(t.c.size());
        for(size_t k=0;k<t.c.size();++k){inner[k]=Point(cvRound(r*t.c[k]),cvRound(r*t.s[k]));outer[k]=Point(cvRound((r+gap)*t.c[k]),cvRound((r+gap)*t.s[k]));}
        for(const auto& p:points)for(size_t k=0;k<inner.size();++k){
            Point center=p-inner[k];if(!a.inside(center.x,center.y))continue;
            if(gap>0){ // vote for a concentric pair, not two circles grouped afterwards
                Point q=center+outer[k];if(!a.inside(q.x,q.y)||!nearby.at<uchar>(q.y,q.x))continue;
            }
            ++a.at(center.x,center.y,r);
        }
    }return a;
}
vector<CirclePeak> circlePeaks(const CircleAccumulator& a,int threshold,int limit){
    vector<CirclePeak> all,out;
    for(int r=a.rmin;r<=a.rmax;++r)for(int y=0;y<a.height;++y)for(int x=0;x<a.width;++x){int v=a.at(x,y,r);if(v>=threshold)all.push_back({x,y,r,v});}
    sort(all.begin(),all.end(),[](auto a,auto b){return a.votes>b.votes;});
    for(auto p:all){bool near=false;for(auto q:out)if(abs(p.x-q.x)<=7&&abs(p.y-q.y)<=7&&abs(p.r-q.r)<=6){near=true;break;}if(!near)out.push_back(p);if(int(out.size())>=limit)break;}return out;
}
Mat circleProjection(const CircleAccumulator& a){
    Mat m=Mat::zeros(a.height,a.width,CV_32F);
    for(int y=0;y<a.height;++y)for(int x=0;x<a.width;++x){int best=0;for(int r=a.rmin;r<=a.rmax;++r)best=max(best,a.at(x,y,r));m.at<float>(y,x)=float(best);}return m;
}
void saveHeat(const Mat& votes,const fs::path& file){Mat n,col;normalize(votes,n,0,255,NORM_MINMAX,CV_8U);applyColorMap(n,col,COLORMAP_VIRIDIS);imwrite(file.string(),col);}
int main(int argc,char** argv){
    if(argc<3){cerr<<"Usage: ./hough input.png outputs\n";return 1;}
    Mat src=imread(argv[1],IMREAD_COLOR);if(src.empty()){cerr<<"Image could not be opened\n";return 1;}
    fs::path out=argv[2];fs::create_directories(out);Mat gray,edge,medianEdge;
    cvtColor(src,gray,COLOR_BGR2GRAY);Canny(gray,edge,50,120,3);medianBlur(edge,medianEdge,3);
    imwrite((out/"01_canny.png").string(),edge);imwrite((out/"02_canny_median.png").string(),medianEdge);
    cout<<"Canny edge pixels: "<<countNonZero(edge)<<"\nMedian-after-Canny edge pixels: "<<countNonZero(medianEdge)<<'\n';
    ofstream csv(out/"detections.csv");csv<<"method,x_or_rho,y_or_theta,radius,votes\n";
    // Required OpenCV workflow plus a raw-edge comparison (median can erase thin edges).
    for(int mode=0;mode<2;++mode){const Mat& e=mode==0?medianEdge:edge;string tag=mode==0?"median":"raw";
        vector<Vec2f> lines;vector<Vec4i> segments;HoughLines(e,lines,1,CV_PI/180,50);HoughLinesP(e,segments,1,CV_PI/180,30,30,12);
        Mat a=src.clone(),b=src.clone();for(auto l:lines){drawLine(a,l[0],l[1],Scalar(0,255,0));csv<<"opencv_lines_"<<tag<<','<<l[0]<<','<<l[1]*180/CV_PI<<",,\n";}for(auto l:segments)line(b,Point(l[0],l[1]),Point(l[2],l[3]),Scalar(0,0,255),2,LINE_AA);
        imwrite((out/("opencv_lines_"+tag+".png")).string(),a);imwrite((out/("opencv_segments_"+tag+".png")).string(),b);
        cout<<"OpenCV "<<tag<<" lines / segments: "<<lines.size()<<" / "<<segments.size()<<'\n';
    }
    Trig lt(180,CV_PI);int d=int(ceil(hypot(src.cols,src.rows)));Mat la=lineVotes(edge,lt,d);saveHeat(la,out/"line_accumulator.png");
    auto lp=linePeaks(la,d,65);Mat ldraw=src.clone();for(auto p:lp){drawLine(ldraw,p.rho,p.theta*CV_PI/180,Scalar(255,100,0));csv<<"manual_line,"<<p.rho<<','<<p.theta<<",,"<<p.votes<<'\n';}
    imwrite((out/"manual_lines.png").string(),ldraw);cout<<"Manual lines (raw edge): "<<lp.size()<<'\n';
    // HoughCircles has its own gradient/Canny stage; test requested binary input and ordinary gray input separately.
    for(int mode=0;mode<2;++mode){const Mat& input=mode==0?medianEdge:gray;string tag=mode==0?"median_edges":"gray";vector<Vec3f> circles;
        HoughCircles(input,circles,HOUGH_GRADIENT,1.0,12,120,22,25,60);Mat draw=src.clone();for(auto p:circles){circle(draw,Point(cvRound(p[0]),cvRound(p[1])),cvRound(p[2]),Scalar(0,255,255),2);csv<<"opencv_circle_"<<tag<<','<<p[0]<<','<<p[1]<<','<<p[2]<<",\n";}
        imwrite((out/("opencv_circles_"+tag+".png")).string(),draw);cout<<"OpenCV circles "<<tag<<": "<<circles.size()<<'\n';
    }
    Trig ct(180,2*CV_PI);auto ca=circleVotes(edge,ct,25,60);saveHeat(circleProjection(ca),out/"circle_accumulator_projection.png");auto cp=circlePeaks(ca,65,8);Mat cd=src.clone();for(auto p:cp){circle(cd,Point(p.x,p.y),p.r,Scalar(255,0,255),2);csv<<"manual_circle,"<<p.x<<','<<p.y<<','<<p.r<<','<<p.votes<<'\n';}
    imwrite((out/"manual_circles.png").string(),cd);cout<<"Manual circles: "<<cp.size()<<'\n';
    constexpr int gap=20;auto pa=circleVotes(edge,ct,25,40,gap);saveHeat(circleProjection(pa),out/"concentric_accumulator_projection.png");auto pp=circlePeaks(pa,55,4);Mat pd=src.clone();for(auto p:pp){circle(pd,Point(p.x,p.y),p.r,Scalar(0,255,0),2);circle(pd,Point(p.x,p.y),p.r+gap,Scalar(0,255,0),2);csv<<"concentric_pair_gap20,"<<p.x<<','<<p.y<<','<<p.r<<','<<p.votes<<'\n';}
    imwrite((out/"manual_concentric.png").string(),pd);cout<<"Concentric pairs (radius gap 20): "<<pp.size()<<'\n';return 0;
}
