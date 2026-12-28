#include "matching.hpp"
#include <opencv2/imgcodecs.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
using namespace cv;
using namespace std;
using namespace stereo;

void save(const string& name,const Mat& image) {
    if(!imwrite("outputs/"+name+".png",image)) throw runtime_error(name);
}
Mat readGray(const string& file) {
    Mat img=imread("data/"+file,IMREAD_GRAYSCALE);
    if(img.empty()) throw runtime_error("Eksik dosya: "+file);
    return img;
}
void checkAlgorithms() {
    Mat a(60,128,CV_8U), b=Mat::zeros(a.size(),CV_8U);
    RNG rng(42); rng.fill(a,RNG::UNIFORM,0,256);
    a(Rect(0,0,116,60)).copyTo(b(Rect(12,0,116,60)));
    Rect roi(8,8,84,44);
    for(auto cost:{sad,ssd,zncc}) {
        Mat result=blocks(a,b,cost);
        CV_Assert(countNonZero(result(roi)!=12)==0);
    }
    Mat flat(a.size(),CV_8U,Scalar(50));
    CV_Assert(zncc(flat,flat,10,10,0)==INF);
    Mat plain=blocks(a,b,sad), nop=semiGlobal(a,b,0,0), sm=semiGlobal(a,b,2,12);
    CV_Assert(norm(plain,nop,NORM_INF)==0 && countNonZero(sm(roi)!=12)==0);
    for(bool sg:{false,true}) {
        Mat cvmap=opencvMatch(a,b,sg);
        CV_Assert(countNonZero(abs(cvmap(roi)-12)<=1)>0.95*roi.area());
    }
    Mat sp=blocks(a,b,sad,true);
    CV_Assert(countNonZero((sp>=0)&(edges(a)==0))==0);
    CV_Assert(countNonZero(sp(roi)==12)>100);
    cout<<"Synthetic shift 12 px, zero penalties, ZNCC and edge tests: PASS\n";
}

struct Metrics {int n;double mae,bad;};
Metrics evaluate(const Mat& pred,const Mat& gt,const Mat& valid) {
    Mat delta; absdiff(pred,gt,delta);
    int n=countNonZero(valid);
    CV_Assert(n>0);
    return {n,mean(delta,valid)[0],100.0*countNonZero((delta>1)&valid)/n};
}
struct Run {
    string name;
    Mat pred;
    double ms;
};
Run measure(const string& name,function<Mat()> fn) {
    vector<double> times;
    Mat ref=fn();
    for(int i=0;i<5;i++) {
        auto t=chrono::steady_clock::now();
        Mat result=fn();
        auto end=chrono::steady_clock::now();
        times.push_back(chrono::duration<double,milli>(end-t).count());
        CV_Assert(norm(result,ref,NORM_INF)==0);
    }
    sort(times.begin(),times.end());
    return {name,ref,times[2]};
}
Mat colorMap(const Mat& d) {
    Mat gray,vis;
    d.convertTo(gray,CV_8U,255.0/(D-1));
    applyColorMap(gray,vis,COLORMAP_JET);
    vis.setTo(Scalar(0,0,0),d<0);
    return vis;
}
Mat tile(const Mat& im,const string& label) {
    Mat top(im.rows+32,im.cols,CV_8UC3,Scalar(34,29,24)),rgb;
    if(im.channels()==1) cvtColor(im,rgb,COLOR_GRAY2BGR); else rgb=im;
    rgb.copyTo(top(Rect(0,32,im.cols,im.rows)));
    putText(top,label,{10,22},FONT_HERSHEY_SIMPLEX,0.54,Scalar::all(248),1,LINE_AA);
    return top;
}
void panel(const vector<Run>& runs,const Mat& truth) {
    vector<Mat> tiles;
    tiles.push_back(tile(colorMap(truth),"Referans | col3"));
    vector<string> names={"OpenCV StereoBM","OpenCV StereoSGBM","SAD | 7x7","SSD | 7x7",
                          "ZNCC | 7x7","SGM | P1=2, P2=12","SGM | P1=6, P2=48","Seyrek SAD | Canny"};
    for(size_t i=0;i<runs.size();i++) tiles.push_back(tile(colorMap(runs[i].pred),names[i]));
    int w=tiles[0].cols,h=tiles[0].rows;
    Mat all(3*h+56,3*w+16,CV_8UC3,Scalar(34,29,24));
    for(int i=0;i<9;i++) tiles[i].copyTo(all(Rect((i%3)*(w+8),(i/3)*h,w,h)));
    Mat scale(15,400,CV_32F);
    for(int x=0;x<scale.cols;x++) scale.col(x).setTo((D-1)*x/399.);
    auto label=[&](string s,int x){putText(all,s,{x,3*h+33},FONT_HERSHEY_SIMPLEX,0.56,Scalar::all(245),1,LINE_AA);};
    label("Uzak | 0 px",16);
    colorMap(scale).copyTo(all(Rect(141,3*h+19,400,15)));
    label("31 px | Yakin",558);label("Siyah = gecersiz veya eslesme yok",800);
    save("comparison",all);
}

int main() try {
    setNumThreads(1);
    checkAlgorithms();
    filesystem::create_directories("outputs");
    Mat a=readGray("scene1.row3.col3.ppm"), b=readGray("scene1.row3.col1.ppm");
    Mat raw=readGray("truedisp.row3.col3.pgm"),gt;
    CV_Assert(a.size()==b.size() && a.size()==raw.size() && a.size()==Size(384,288));
    // Tek kamera adiminda PGM / 16, col3 ile col1 arasi iki adim.
    raw.convertTo(gt,CV_32F,2.0/16);
    gt.setTo(-1,raw==0);
    Mat valid=raw>0, edge=edges(a), inputPair;
    hconcat(tile(b,"1 | col1"),tile(a,"3 | col3 (referans)"),inputPair);
    save("pair",inputPair); save("edges_col3",edge);save("edges_col1",edges(b));
    vector<Run> run;
    run.push_back(measure("StereoBM",[&]{return opencvMatch(a,b,false);}));
    run.push_back(measure("StereoSGBM",[&]{return opencvMatch(a,b,true);}));
    for(auto [name,fn]:vector<pair<string,Cost>>{{"SAD",sad},{"SSD",ssd},{"ZNCC",zncc}})
        run.push_back(measure(name,[&]{return blocks(a,b,fn);}));
    run.push_back(measure("SGM_2_12",[&]{return semiGlobal(a,b,2,12);}));
    run.push_back(measure("SGM_6_48",[&]{return semiGlobal(a,b,6,48);}));
    run.push_back(measure("Sparse_SAD",[&]{return blocks(a,b,sad,true);}));
    panel(run,gt);
    Mat shared=valid.clone();
    for(const auto& r:run) {
        shared&=(r.pred>=0);
        save(r.name,colorMap(r.pred));
        // 16 bit PNG'de 0 gecersiz, digerleri 16*d+1.
        Mat px;
        r.pred.convertTo(px,CV_16U,16,1);
        save(r.name+"_raw",px);
    }
    save("shared_edges",shared);
    int total=countNonZero(valid),nShared=countNonZero(shared);
    cout<<"Tsukuba "<<a.cols<<"x"<<a.rows<<" | valid GT: "<<total<<" | shared edges: "<<nShared<<'\n';
    ofstream csv("outputs/metrics.csv"),md("outputs/results.md");
    csv.exceptions(ios::failbit|ios::badbit);md.exceptions(ios::failbit|ios::badbit);
    md<<fixed<<setprecision(3);csv<<fixed<<setprecision(6);cout<<fixed<<setprecision(3);
    csv<<"method,ms,valid_count,coverage_pct,mae_px,bad1_pct,common_edge_count,common_edge_mae_px,common_edge_bad1_pct\n";
    md<<"# Stereo eşleştirme sonuçları\n\nTsukuba • 384×288 • OpenCV "<<CV_VERSION<<" • CPU, tek iş parçacığı\n\n"
      <<"## Hız ve kapsama\n\n"
      <<"Her yöntem için bir ısınma ve beş ölçüm yapıldı. Süreler medyandır. Okuma, çizim ve kaydetme hariç, seyrek yöntemde iki görüntünün kenar tespiti dahildir.\n\n"
      <<"| Yöntem | Süre (ms) | Geçerli piksel | Kapsama (%) | MAE (px) | Hata > 1 px (%) |\n|---|---:|---:|---:|---:|---:|\n";
    ostringstream summary;summary<<fixed<<setprecision(3);
    summary<<"\n## Aynı kenarlarda doğruluk\n\nHer yöntemin sonuç verdiği "<<nShared<<" ortak kenar pikseli kullanıldı. "
           <<"MAE, tahmin ile referans arasındaki mutlak farkın ortalamasıdır. Düşük değer daha iyidir.\n\n"
           <<"| Yöntem | MAE (px) | Hata > 1 px (%) |\n|---|---:|---:|\n";
    for(const auto& r:run) {
        auto local=evaluate(r.pred,gt,valid&(r.pred>=0)),same=evaluate(r.pred,gt,shared);
        double coverage=100.0*local.n/total;
        csv<<r.name<<','<<r.ms<<','<<local.n<<','<<coverage<<','<<local.mae<<','<<local.bad<<','<<same.n<<','<<same.mae<<','<<same.bad<<'\n';
        md<<"| "<<r.name<<" | "<<r.ms<<" | "<<local.n<<" | "<<coverage<<" | "<<local.mae<<" | "<<local.bad<<" |\n";
        summary<<"| "<<r.name<<" | "<<same.mae<<" | "<<same.bad<<" |\n";
        cout<<r.name<<" | "<<r.ms<<" ms | coverage "<<coverage<<"% | MAE "<<local.mae<<" | shared edge MAE "<<same.mae<<'\n';
    }
    md<<"\nKapsama, referansı geçerli "<<total<<" pikselden kaçında tahmin yapıldığını gösterir. İlk tablodaki hata değerleri her yöntemin kendi geçerli piksellerine aittir.\n"
      <<summary.str()<<"\n## Yorum\n\n";
    // Yalnizca SAD ile seyrek SAD'in ortak oldugu kenarlar, diger yontemlerden bagimsiz.
    auto& dense=run[2];auto& sparse=run.back();
    Mat common=valid&(dense.pred>=0)&(sparse.pred>=0);
    auto d=evaluate(dense.pred,gt,common),s=evaluate(sparse.pred,gt,common);
    double speed=dense.ms/sparse.ms;
    md<<"- Yoğun SAD / seyrek SAD süre oranı "<<speed<<". Seyrek yöntemde yalnızca iki karede de kenar olan adaylar taranır.\n"
      <<"- İki SAD yönteminin eşleştiği "<<d.n<<" pikselde yoğun MAE "<<d.mae<<" px, seyrek MAE "<<s.mae
      <<" px. Kenar dışındaki alanlar seyrek haritada boş kalır. Doğru aday diğer görüntüde kenar olarak bulunmazsa yanlış eşleşme olabilir.\n"
      <<"- Yumuşatma cezaları (2, 12) iken MAE "<<evaluate(run[5].pred,gt,valid).mae
      <<" px, (6, 48) iken "<<evaluate(run[6].pred,gt,valid).mae
      <<" px. Fazla yumuşatma ince nesnelerin sınırlarını silebilir.\n"
      <<"- Bu ölçümler tek sahneye ve kullanılan CPU’ya aittir. Örtülen bölgeler ayrıca maskelenmedi.\n\n"
      <<"[Sayısal sonuçlar](metrics.csv) · [Renkli haritalar](comparison.png)\n";
    cout<<"SAD speed ratio: "<<speed<<" | pair edges: "<<d.n<<" | dense/sparse MAE: "<<d.mae<<" / "<<s.mae<<'\n';
    return 0;
} catch(const exception& ex) {cerr<<ex.what()<<'\n';return 1;}
