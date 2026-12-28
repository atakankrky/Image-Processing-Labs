#include <iomanip>
#include <cctype>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <vector>
using namespace cv;
using namespace std;
namespace fs = std::filesystem;

Mat readImage(const fs::path& file) {
    Mat im = imread(file.string(), IMREAD_COLOR);
    if (im.empty()) throw runtime_error("Okunamadi: " + file.string());
    return im;
}
void save(const string& file, const Mat& im) {
    if (!imwrite(file, im)) throw runtime_error("Yazilamadi: " + file);
}
ofstream report(const string& path) {
    ofstream f(path);
    f.exceptions(ios::failbit | ios::badbit);
    f << fixed << setprecision(3);
    return f;
}

// HSI: H derece/2, S ve I 0..255 araliginda saklanir.
Vec3b hsiPixel(Vec3b p) {
    double b=p[0], g=p[1], r=p[2], i=(r+g+b)/3;
    if (r==g && g==b) return Vec3b(0,0,p[0]);
    double h=atan2(sqrt(3.0)*(g-b),2*r-g-b)*180/CV_PI;
    if (h<0) h+=360;
    double s=1-min({r,g,b})/i;
    return Vec3b(int(h/2),saturate_cast<uchar>(255*s),saturate_cast<uchar>(i));
}
Mat skin(const Mat& bgr, string mode) {
    Mat c, mask;
    if (mode=="YCrCb") {
        cvtColor(bgr,c,COLOR_BGR2YCrCb);
        inRange(c,Scalar(0,133,77),Scalar(255,173,127),mask);
    } else if (mode=="HSV") {
        cvtColor(bgr,c,COLOR_BGR2HSV);
        inRange(c,Scalar(0,30,50),Scalar(25,180,255),mask);
    } else {
        mask=Mat::zeros(bgr.size(),CV_8U);
        for (int y=0; y<bgr.rows; y++) for (int x=0; x<bgr.cols; x++) {
            Vec3b p=bgr.at<Vec3b>(y,x);
            int r=p[2],g=p[1],b=p[0];
            if (r>95 && g>40 && b>20 && r>g && r>b && abs(r-g)>15 &&
                max({r,g,b})-min({r,g,b})>15) mask.at<uchar>(y,x)=255;
        }
    }
    return mask;
}
void divideByTwo(const Mat& src, Mat& dst) {
    for (int y=0;y<src.rows;y++) {
        const uchar* a=src.ptr(y);
        uchar* b=dst.ptr(y);
        for(int j=0;j<src.cols*3;j++) b[j]=a[j]/2;
    }
}
void runStill(bool show) {
    auto f=report("outputs/measurements.md");
    Mat photo=readImage("data/coffee.png"), square, gray;
    int n=min(photo.cols,photo.rows);
    resize(photo(Rect((photo.cols-n)/2,(photo.rows-n)/2,n,n)),square,Size(1000,1000),0,0,INTER_CUBIC);
    save("outputs/color.bmp",square);
    Mat color=readImage("outputs/color.bmp");
    cvtColor(color,gray,COLOR_BGR2GRAY);
    save("outputs/gray.bmp",gray);
    CV_Assert(norm(gray,imread("outputs/gray.bmp",IMREAD_UNCHANGED),NORM_INF)==0);
    if(show) {
        imshow("1000 x 1000 BGR",color); imshow("1000 x 1000 Gray",gray);
        waitKey(0); destroyAllWindows();
    }
    auto a=fs::file_size("outputs/color.bmp"), b=fs::file_size("outputs/gray.bmp");
    f<<"# Ölçümler\n\nOpenCV "<<CV_VERSION<<" • CPU\n\n"
     <<"- 1000 × 1000 renkli BMP (3 kanal) "<<a<<" bayt, gri BMP (1 kanal) "<<b<<" bayt.\n"
     <<"- Çözünürlük sabitken dosya boyutu %"<<100.0*(a-b)/a<<" azaldı. "
     <<"Ham piksel verileri 3.000.000 ve 1.000.000 bayt. Farkın geri kalanı başlık ve gri paletle ilgili.\n";
    cout<<"BMP bytes (color / gray): "<<a<<" / "<<b<<'\n';
    fs::create_directories("large");
    Mat big;
    resize(photo,big,Size(7680,4320),0,0,INTER_NEAREST);
    save("large/input8k.bmp",big);
    big.release();
    big=readImage("large/input8k.bmp");
    CV_Assert(big.size()==Size(7680,4320) && big.type()==CV_8UC3);
    Mat half(big.size(),big.type());
    divideByTwo(big,half);
    vector<double> times;
    for(int k=0;k<7;k++) {
        auto start=chrono::steady_clock::now();
        divideByTwo(big,half);
        auto end=chrono::steady_clock::now();
        times.push_back(chrono::duration<double,milli>(end-start).count());
    }
    sort(times.begin(),times.end());
    save("large/half8k.bmp",half);
    Mat check=readImage("large/half8k.bmp");
    CV_Assert(check.size()==big.size());
    for(int y=0;y<big.rows;y++)
        for(int j=0;j<3*big.cols;j++) CV_Assert(check.ptr(y)[j]==big.ptr(y)[j]/2);
    Mat small, smallHalf, compare;
    resize(big,small,Size(480,270),0,0,INTER_AREA);
    resize(check,smallHalf,small.size(),0,0,INTER_AREA);
    hconcat(small,smallHalf,compare);
    save("outputs/before_after.png",compare);
    f<<"- 7680 × 4320 BMP için kanal değerlerini ikiye bölme süresi "<<times[3]
     <<" ms (7 tekrarın ortancası, aralık "<<times.front()<<"–"<<times.back()<<" ms). "
     <<"Okuma, yazma ve bellek ayırma ölçümün dışında.\n"
     <<"- Tekrar açılan çıktıda "<<big.total()*3<<" kanal değerinin tamamı tam sayı bölmesiyle eşleşti.\n";
    cout<<"8K median (ms): "<<times[3]<<" | 8K verification: PASS\n";

    Mat hsi(color.size(),CV_8UC3);
    for (int y=0;y<color.rows;y++) for(int x=0;x<color.cols;x++)
        hsi.at<Vec3b>(y,x)=hsiPixel(color.at<Vec3b>(y,x));
    save("outputs/HSI.bmp",hsi);
    for(auto [name,code]:map<string,int>{{"HSV",COLOR_BGR2HSV},{"YUV",COLOR_BGR2YUV},{"Lab",COLOR_BGR2Lab}}) {
        Mat out;
        cvtColor(color,out,code);
        save("outputs/"+name+".bmp",out);
    }
    Mat portrait=readImage("data/portrait.jpg");
    vector<Mat> views{portrait};
    f<<"\n## Ten maskeleri\n\n| Yöntem | Piksel | Görüntüdeki payı |\n|---|---:|---:|\n";
    for(string mode:{"RGB","YCrCb","HSV"}) {
        Mat mask=skin(portrait,mode), result=portrait.clone();
        result.setTo(Scalar(0,0,255),mask==0);
        save("outputs/skin_"+mode+".png",result);
        views.push_back(result);
        int count=countNonZero(mask);
        f<<"| "<<mode<<" | "<<count<<" | %"<<100.0*count/portrait.total()<<" |\n";
        cout<<mode<<" mask pixels: "<<count<<'\n';
    }
    Mat panel;
    hconcat(views,panel);
    resize(panel,panel,Size(),0.5,0.5,INTER_AREA);
    save("outputs/skin_compare.jpg",panel);
    f<<"\nBu oranlar yalnızca seçilen alanı gösterir. Elle etiketlenmiş ten maskesi olmadığı için doğruluk ölçümü yapılmadı.\n";
}

struct MotionResult { Mat view; int regions=0, pixels=0; };
MotionResult track(const Mat& frame, Mat& previous) {
    Mat gray, diff;
    cvtColor(frame,gray,COLOR_BGR2GRAY);
    GaussianBlur(gray,gray,Size(5,5),0);
    MotionResult result{frame.clone()};
    if(previous.empty() || previous.size()!=gray.size()) { previous=gray; return result; }
    absdiff(previous,gray,diff);
    previous=gray;
    threshold(diff,diff,24,255,THRESH_BINARY);
    morphologyEx(diff,diff,MORPH_OPEN,Mat());
    dilate(diff,diff,Mat(),Point(-1,-1),2);
    vector<vector<Point>> contours;
    findContours(diff.clone(),contours,RETR_EXTERNAL,CHAIN_APPROX_SIMPLE);
    Mat paint=Mat::zeros(gray.size(),CV_8U);
    for(const auto& contour:contours) {
        if(contourArea(contour)<max(120.0,gray.total()*0.001)) continue;
        Rect roi=boundingRect(contour);
        Mat mask=skin(frame(roi),"YCrCb") & diff(roi);
        paint(roi).setTo(255,mask);
        result.regions++;
    }
    result.view.setTo(Scalar(0,255,0),paint);
    result.pixels=countNonZero(paint);
    return result;
}
void tests() {
    CV_Assert(hsiPixel({0,0,0})==Vec3b(0,0,0));
    CV_Assert(hsiPixel({128,128,128})==Vec3b(0,0,128));
    CV_Assert(hsiPixel({0,0,255})==Vec3b(0,255,85));
    CV_Assert(abs(hsiPixel({0,255,0})[0]-60)<=1 && abs(hsiPixel({255,0,0})[0]-120)<=1);
    Mat bg=Mat::zeros(240,320,CV_8UC3), previous;
    Scalar tone(90,130,180);
    rectangle(bg,Rect(20,20,55,55),tone,FILLED);
    CV_Assert(track(bg,previous).pixels==0);
    CV_Assert(track(bg,previous).regions==0);
    Mat next=bg.clone();
    rectangle(next,Rect(160,120,50,50),tone,FILLED);
    MotionResult m=track(next,previous);
    CV_Assert(m.regions==1 && m.pixels==2500);
    CV_Assert(m.view.at<Vec3b>(30,30)==bg.at<Vec3b>(30,30));
    CV_Assert(track(next,previous).pixels==0);
    rectangle(next,Rect(80,140,45,45),Scalar(0,255,255),FILLED);
    CV_Assert(track(next,previous).pixels==0);
    cout<<"HSI and synthetic motion tests: PASS\n";
}
void camera(int index) {
    VideoCapture cam(index);
    if(!cam.isOpened()) throw runtime_error("Kamera acilamadi. Izin ve kamera numarasini kontrol edin.");
    Mat frame,prev;
    while(cam.read(frame)) {
        auto m=track(frame,prev);
        imshow("Hareketli ten - ESC veya q",m.view);
        int key=waitKey(1);
        if(key==27 || key=='q') break;
    }
    destroyAllWindows();
}
void frames(fs::path dir) {
    vector<fs::path> files;
    for(auto& e:fs::directory_iterator(dir))
        if(e.path().extension()==".jpg") files.push_back(e.path());
    sort(files.begin(),files.end());
    if(files.size()<2) throw runtime_error("En az iki kare gerekli.");
    Mat prev,best;
    int most=-1,active=0;
    for(auto& path:files) {
        auto m=track(readImage(path),prev);
        if(m.regions) active++;
        if(m.pixels>most) { best=m.view; most=m.pixels; }
    }
    save((dir/"preview.png").string(),best);
    cout<<"Frames: "<<files.size()<<" | Motion frames: "<<active<<" | Max moving skin pixels: "<<most<<'\n';
}

struct Ring {
    Point center;
    Size axes;
    double coverage=0, fill=0;
    bool detected() const { return coverage>=0.82 && fill<0.48; }
    double score() const { return (detected()?2:0)+coverage-0.3*fill; }
};
Ring findRedRing(Mat mask) {
    morphologyEx(mask,mask,MORPH_CLOSE,getStructuringElement(MORPH_ELLIPSE,Size(3,3)));
    vector<vector<Point>> contours;
    findContours(mask.clone(),contours,RETR_EXTERNAL,CHAIN_APPROX_SIMPLE);
    Ring best;
    for(const auto& contour:contours) {
        Rect box=boundingRect(contour);
        if(min(box.width,box.height)<16 || max(box.width,box.height)>2*min(box.width,box.height)) continue;
        // Dis sinirin kutuyu doldurma orani daire/elipste yaklasik pi/4.
        double area=contourArea(contour)/box.area();
        if(area<0.60 || area>0.93) continue;
        // Egik veya veri setinde esnetilmis levhayi kareye getir.
        Mat square, padded, blurred;
        resize(mask(box),square,Size(100,100),0,0,INTER_NEAREST);
        copyMakeBorder(square,padded,10,10,10,10,BORDER_CONSTANT,Scalar(0));
        GaussianBlur(padded,blurred,Size(5,5),1.3);
        vector<Vec3f> circles;
        HoughCircles(blurred,circles,HOUGH_GRADIENT,1,6,100,18,34,54);
        for(auto c:circles) {
            if(hypot(c[0]-60,c[1]-60)>8) continue;
            Point center(cvRound(c[0]),cvRound(c[1]));
            int radius=cvRound(c[2]),hits=0;
            // 72 yonun her birinde cemberin yakininda kirmizi piksel ara.
            for(int t=0;t<72;t++) {
                double angle=t*2*CV_PI/72;
                for(int d=radius-6;d<=radius+6;d++) {
                    Point p=center+Point(cvRound(d*cos(angle)),cvRound(d*sin(angle)));
                    if(Rect(0,0,120,120).contains(p) && padded.at<uchar>(p)) { hits++; break; }
                }
            }
            Mat inner=Mat::zeros(padded.size(),CV_8U);
            circle(inner,center,cvRound(0.67*radius),255,FILLED);
            Ring r;
            r.coverage=hits/72.0;
            r.fill=mean(padded,inner)[0]/255;
            r.center=box.tl()+Point(cvRound((center.x-10)*box.width/100.),cvRound((center.y-10)*box.height/100.));
            r.axes=Size(cvRound(radius*box.width/100.),cvRound(radius*box.height/100.));
            if(r.score()>best.score()) best=r;
        }
    }
    return best;
}
pair<Ring,Ring> detect(const Mat& bgr) {
    Mat hsv,lo,hi,lab,red;
    cvtColor(bgr,hsv,COLOR_BGR2HSV);
    inRange(hsv,Scalar(0,75,48),Scalar(10,255,255),lo);
    inRange(hsv,Scalar(170,75,48),Scalar(179,255,255),hi);
    cvtColor(bgr,lab,COLOR_BGR2Lab);
    inRange(lab,Scalar(10,157,131),Scalar(255,255,255),red);
    return {findRedRing(lo|hi),findRedRing(red)};
}
void signTests() {
    Mat test(160,160,CV_8UC3,Scalar::all(255));
    circle(test,Point(80,80),55,Scalar(0,0,255),9);
    auto rings=detect(test);
    CV_Assert(rings.first.detected() && rings.second.detected());
    circle(test,Point(80,80),55,Scalar(0,0,255),FILLED);
    auto disk=detect(test);
    CV_Assert(!disk.first.detected() && !disk.second.detected());
    cout<<"Red ring / filled disk: PASS\n";
}
void signs(fs::path root) {
    vector<fs::path> paths;
    for(auto& e:fs::recursive_directory_iterator(root)) {
        string ext=e.path().extension().string();
        for(auto& c:ext) c=tolower((unsigned char)c);
        if(e.is_regular_file() && (ext==".jpg" || ext==".jpeg" || ext==".png"))
            paths.push_back(e.path());
    }
    sort(paths.begin(),paths.end());
    if(paths.empty()) throw runtime_error("Klasorde levha bulunamadi.");
    auto csv=report("outputs/signs.csv");
    csv<<"file,hsv,lab,detected,x160,y160,rx160,ry160,coverage,inner_red\n";
    struct Counts { int n=0,h=0,l=0,either=0; };
    map<string,Counts> groups;
    Counts total;
    Mat panel(4*190,4*180,CV_8UC3,Scalar::all(245));
    map<string,bool> used;
    int i=0;
    for(auto& path: paths) {
        Mat image;
        resize(readImage(path),image,Size(160,160),0,0,INTER_AREA);
        auto [h,l]=detect(image);
        auto best=h.score()>=l.score()?h:l;
        bool yes=best.detected();
        string label=path.parent_path().parent_path().filename().string();
        for(auto c:{&groups[label],&total}) {
            c->n++; c->h+=h.detected(); c->l+=l.detected(); c->either+=yes;
        }
        csv<<fs::relative(path,root).generic_string()<<','<<h.detected()<<','<<l.detected()<<','<<yes
           <<','<<best.center.x<<','<<best.center.y<<','<<best.axes.width<<','<<best.axes.height<<','<<best.coverage<<','<<best.fill<<'\n';
        if(!used[label] && i<16) {
            used[label]=true;
            int x=(i%4)*180+10,y=(i/4)*190+5;
            if(yes) ellipse(image,best.center,best.axes,0,0,360,Scalar(0,255,0),2,LINE_AA);
            image.copyTo(panel(Rect(x,y,160,160)));
            putText(panel,label+(yes?" +":" -"),Point(x,y+177),FONT_HERSHEY_SIMPLEX,0.44,Scalar::all(25),1,LINE_AA);
            i++;
        }
    }
    save("outputs/sign_examples.jpg",panel);
    auto f=report("outputs/sign_report.md");
    f<<"# Kırmızı çember tespiti\n\nHer fotoğrafta en fazla bir halka raporlandı. "
     <<"Sütunlardaki sayılar o yöntemin halka bulduğu fotoğraf sayısıdır. Son sütun iki yöntemin birleşimidir.\n\n"
     <<"| Levha sınıfı | Fotoğraf | HSV | Lab | En az biri |\n|---|---:|---:|---:|---:|\n";
    auto row=[&](string label,Counts c){
        f<<"| "<<label<<" | "<<c.n<<" | "<<c.h<<" | "<<c.l<<" | "<<c.either<<" |\n";
    };
    for(auto& g:groups) row(g.first,g.second);
    row("Toplam",total);
    f<<"\nİki maskenin ortak tespit sayısı "<<total.h+total.l-total.either<<". "
     <<"Sınıf etiketleri çember konumunu belirtmediği için bu tablo doğrudan doğruluk oranı vermez.\n\n"
     <<"Aşağıda her sınıfın dosya sırasındaki ilk fotoğrafı var. Yeşil çember ve + tespit yapıldığını gösterir.\n\n"
     <<"![Örnek tespitler](sign_examples.jpg)\n";
    cout<<"Signs: "<<total.n<<" | HSV: "<<total.h<<" | Lab: "<<total.l<<" | Either: "<<total.either<<'\n';
}
int main(int argc,char** argv) {
    try {
        setNumThreads(1);
        fs::create_directories("outputs");
        string cmd=argc>1?argv[1]:"still";
        if(cmd=="still") runStill(argc>2 && string(argv[2])=="--show");
        else if(cmd=="test") { tests(); signTests(); }
        else if(cmd=="signs" && argc==3) signs(argv[2]);
        else if(cmd=="camera") camera(argc>2?stoi(argv[2]):0);
        else if(cmd=="frames" && argc==3) frames(argv[2]);
        else throw runtime_error("lab still [--show] | test | signs DIR | camera [INDEX] | frames DIR");
    } catch(const exception& e) { cerr<<e.what()<<'\n'; return 1; }
}
