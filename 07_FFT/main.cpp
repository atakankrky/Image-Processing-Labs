#include "fft.hpp"
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <random>
#include <numeric>
#include <limits>
#include <iomanip>
#include <string>
namespace fs=std::filesystem;
using Real=std::vector<double>;
using cv::Mat;
void sinus(Real& v,double phase,double amplitude,double frequency,double fsample){
    if(v.empty() || (v.size()&(v.size()-1)) || fsample<=0)throw std::invalid_argument("Invalid signal parameters");
    for(size_t i=0;i<v.size();++i)v[i]=amplitude*std::sin(2*PI*frequency*i/fsample+phase);
}
Real addNoise(const Real& v,double ratio,std::mt19937& gen){
    if(ratio<0||ratio>1)throw std::invalid_argument("Noise ratio must be in [0,1]");
    double peak=0;for(double x:v)peak=std::max(peak,std::abs(x));
    std::uniform_real_distribution<double> dist(-peak*ratio,peak*ratio);
    Real out=v;for(auto& x:out)x+=dist(gen);return out;
}
Real gauss1(const Real& v){Real o(v.size());const int k[]={1,4,6,4,1};for(int i=0;i<(int)v.size();++i){for(int j=-2;j<=2;++j)o[i]+=k[j+2]*v[std::clamp(i+j,0,(int)v.size()-1)]/16.;}return o;}
Real median1(const Real& v){Real o(v.size());for(int i=0;i<(int)v.size();++i){Real w;for(int j=-2;j<=2;++j)w.push_back(v[std::clamp(i+j,0,(int)v.size()-1)]);std::nth_element(w.begin(),w.begin()+2,w.end());o[i]=w[2];}return o;}
Spectrum transform(const Real& a){return dft(Spectrum(a.begin(),a.end()));}
Real realPart(const Spectrum& a){Real r;for(auto z:a)r.push_back(z.real());return r;}
Real amplitude(const Spectrum& a){Real out(a.size()/2+1);for(size_t i=0;i<out.size();++i)out[i]=std::abs(a[i])*(i==0||i==a.size()/2?1.:2.)/a.size();return out;}
Real thresholdFilter(Spectrum a,double threshold){for(size_t i=0;i<a.size();++i){double amp=std::abs(a[i])*(i==0||i==a.size()/2?1.:2.)/a.size();if(amp<threshold)a[i]=0;}return realPart(dft(a,true));}
void plot(const Real& a,const fs::path& p,const std::string& title,bool bars=false,const Real* compare=nullptr){
    Mat img(360,900,CV_8UC3,cv::Scalar(255,255,255));double lo=*std::min_element(a.begin(),a.end()),hi=*std::max_element(a.begin(),a.end());
    if(compare){lo=std::min(lo,*std::min_element(compare->begin(),compare->end()));hi=std::max(hi,*std::max_element(compare->begin(),compare->end()));}
    lo=std::min(lo,0.);hi=std::max(hi,0.);if(hi-lo<1e-12)hi=lo+1;
    auto pt=[&](size_t i,double v){return cv::Point(55+int(820.*i/std::max<size_t>(1,a.size()-1)),320-int(275*(v-lo)/(hi-lo)));};
    cv::line(img,{55,45},{55,320},{80,80,80},1);cv::line(img,pt(0,0),pt(a.size()-1,0),{100,100,100},1);
    auto draw=[&](const Real& v,cv::Scalar c){for(size_t i=0;i<v.size();++i){if(bars)cv::line(img,pt(i,0),pt(i,v[i]),c,1);else if(i)cv::line(img,pt(i-1,v[i-1]),pt(i,v[i]),c,1,cv::LINE_AA);}};
    draw(a,{180,70,20});if(compare)draw(*compare,{30,90,210});
    cv::putText(img,title,{55,25},cv::FONT_HERSHEY_SIMPLEX,.55,{0,0,0},1,cv::LINE_AA);cv::putText(img,bars?"frequency (Hz)":"sample index",{350,349},cv::FONT_HERSHEY_SIMPLEX,.45,{0,0,0},1);
    cv::putText(img,cv::format("%.2f",hi),{2,48},0,.35,{0,0,0});cv::putText(img,cv::format("%.2f",lo),{2,320},0,.35,{0,0,0});cv::putText(img,std::to_string(a.size()-1),{830,340},0,.4,{0,0,0});
    cv::imwrite(p.string(),img);
}
struct Metrics{double zncc,mae,mse,psnr;};
Metrics measure(const Real& a,const Real& b){if(a.size()!=b.size()||a.empty())throw std::invalid_argument("Size mismatch");double ma=std::accumulate(a.begin(),a.end(),0.)/a.size(),mb=std::accumulate(b.begin(),b.end(),0.)/b.size();double cross=0,va=0,vb=0,abs=0,sq=0;for(size_t i=0;i<a.size();++i){double x=a[i]-ma,y=b[i]-mb,d=a[i]-b[i];cross+=x*y;va+=x*x;vb+=y*y;abs+=std::abs(d);sq+=d*d;}double mse=sq/a.size();return {va*vb>0?cross/std::sqrt(va*vb):std::numeric_limits<double>::quiet_NaN(),abs/a.size(),mse,mse>0?10*std::log10(255.*255./mse):std::numeric_limits<double>::infinity()};}
Real pixels(const Mat& m){Real a;for(int y=0;y<m.rows;++y)for(int x=0;x<m.cols;++x)a.push_back(m.at<unsigned char>(y,x));return a;}
Mat asImage(const Real& v,int rows,int cols){Mat m(rows,cols,CV_8U);for(int y=0;y<rows;++y)for(int x=0;x<cols;++x)m.at<unsigned char>(y,x)=cv::saturate_cast<unsigned char>(v[y*cols+x]);return m;}
Mat gaussianNoise(const Mat& m,double sigma,std::mt19937& gen){Real a=pixels(m);std::normal_distribution<double> d(0,sigma);for(auto& v:a)v+=d(gen);return asImage(a,m.rows,m.cols);}
Mat saltPepper(const Mat& m,double ratio,std::mt19937& gen){Mat out=m.clone();std::uniform_real_distribution<double> d(0,1);for(int y=0;y<m.rows;++y)for(int x=0;x<m.cols;++x){double p=d(gen);if(p<ratio/2)out.at<unsigned char>(y,x)=0;else if(p<ratio)out.at<unsigned char>(y,x)=255;}return out;}
Mat spectrumImage(const Spectrum& s,int rows,int cols){Mat m(rows,cols,CV_64F);for(int y=0;y<rows;++y)for(int x=0;x<cols;++x)m.at<double>((y+rows/2)%rows,(x+cols/2)%cols)=std::log1p(std::abs(s[y*cols+x]));cv::normalize(m,m,0,255,cv::NORM_MINMAX);Mat out;m.convertTo(out,CV_8U);return out;}
Spectrum frequencyMask(Spectrum s,int rows,int cols,const std::string& mode,double low,double high){for(int y=0;y<rows;++y)for(int x=0;x<cols;++x){double r=std::hypot(double(std::min(y,rows-y)),double(std::min(x,cols-x)));bool keep=mode=="lowpass"?r<=low:mode=="highpass"?r>=high:mode=="bandpass"?(r>=low&&r<=high):(r<low||r>high);if(!keep)s[y*cols+x]=0;}return s;}
int main(int argc,char** argv){try{
    if(argc!=3){std::cerr<<"Usage: fft input.png outputs\n";return 1;}fs::path out=argv[2];fs::create_directories(out);std::mt19937 gen(42);constexpr int N=512;constexpr double rate=512.;
    Real a(N),b(N),sum(N);sinus(a,0,12,50,rate);sinus(b,0,5,30,rate);Real noisy=addNoise(a,.30,gen),noisyb=addNoise(b,.30,gen),g=gauss1(noisy),med=median1(noisy);for(int i=0;i<N;++i)sum[i]=noisy[i]+noisyb[i];
    std::vector<std::pair<std::string,Real>> signals={{"signal_50_clean",a},{"signal_50_noisy",noisy},{"signal_30_clean",b},{"signal_30_noisy",noisyb},{"signal_sum_noisy",sum},{"gaussian_filtered",g},{"median_filtered",med}};
    std::ofstream sig(out/"signals.csv");sig<<"sample,time_s";for(auto& v:signals)sig<<','<<v.first;sig<<'\n';for(int i=0;i<N;++i){sig<<i<<','<<i/rate;for(auto& v:signals)sig<<','<<v.second[i];sig<<'\n';}
    std::ofstream harmonics(out/"harmonics.csv");harmonics<<"frequency_hz";for(auto& v:signals)harmonics<<','<<v.first;harmonics<<'\n';std::vector<Real> spectra;
    for(auto& v:signals){plot(v.second,out/(v.first+".png"),v.first);spectra.push_back(amplitude(transform(v.second)));plot(spectra.back(),out/(v.first+"_spectrum.png"),v.first+" - amplitude",true);}
    for(int i=0;i<=N/2;++i){harmonics<<i;for(auto& v:spectra)harmonics<<','<<v[i];harmonics<<'\n';}
    std::ofstream sm(out/"signal_metrics.csv");sm<<"case,MAE\n";auto signalMAE=[](const Real& x,const Real& y){return measure(x,y).mae;};
    for(auto& v:std::vector<std::pair<std::string,Real>>{{"noisy",noisy},{"gaussian",g},{"median",med}}){double m=signalMAE(a,v.second);sm<<v.first<<','<<m<<'\n';std::cout<<"Signal "<<v.first<<" MAE: "<<m<<'\n';}
    Real cleanSum(N);for(int i=0;i<N;++i)cleanSum[i]=a[i]+b[i];
    for(auto& v:std::vector<std::pair<std::string,Real>>{{"50",noisy},{"30",noisyb},{"sum",sum}}){Real f=thresholdFilter(transform(v.second),1.0);const Real& ref=v.first=="50"?a:v.first=="30"?b:cleanSum;plot(f,out/("reconstructed_"+v.first+".png"),"Threshold reconstruction "+v.first+" (blue), clean (red)",false,&ref);double m=signalMAE(ref,f);sm<<"threshold_"<<v.first<<','<<m<<'\n';std::cout<<"Threshold reconstruction "<<v.first<<" MAE: "<<m<<'\n';}
    std::cout<<"Clean 50 Hz amplitude: "<<spectra[0][50]<<"; clean 30 Hz amplitude: "<<spectra[2][30]<<'\n';
    Mat original=cv::imread(argv[1],cv::IMREAD_GRAYSCALE);if(original.empty())throw std::runtime_error("Cannot read input image");int rows=original.rows,cols=original.cols;if((rows&(rows-1))||(cols&(cols-1)))throw std::runtime_error("Input image dimensions must be powers of two");
    Real ref=pixels(original);Mat gn=gaussianNoise(original,20,gen),sp=saltPepper(original,.10,gen);std::ofstream metrics(out/"image_metrics.csv");metrics<<"case,ZNCC,MAE,MSE,PSNR_dB,mean\n";
    auto report=[&](const std::string& name,const Real& v){auto m=measure(ref,v);double mean=std::accumulate(v.begin(),v.end(),0.)/v.size();metrics<<name<<','<<m.zncc<<','<<m.mae<<','<<m.mse<<','<<m.psnr<<','<<mean<<'\n';std::cout<<name<<" ZNCC="<<m.zncc<<" MAE="<<m.mae<<" mean="<<mean<<'\n';};
    for(auto& item:std::vector<std::pair<std::string,Mat>>{{"original",original},{"gaussian_noise",gn},{"salt_pepper",sp}}){auto name=item.first;auto v=pixels(item.second);cv::imwrite((out/(name+".png")).string(),item.second);Spectrum s=dft2(Spectrum(v.begin(),v.end()),rows,cols);cv::imwrite((out/(name+"_spectrum.png")).string(),spectrumImage(s,rows,cols));report(name,v);auto back=realPart(dft2(s,rows,cols,true));Mat reconstructed=asImage(back,rows,cols);cv::imwrite((out/(name+"_inverse.png")).string(),reconstructed);report(name+"_inverse",pixels(reconstructed));
        for(const std::string mode:{"lowpass","highpass","bandpass","bandreject"}){auto filtered=realPart(dft2(frequencyMask(s,rows,cols,mode,25,80),rows,cols,true));report(name+"_"+mode,filtered);Mat view;if(mode=="highpass"||mode=="bandpass"){Real shifted=filtered;for(auto& x:shifted)x+=128;view=asImage(shifted,rows,cols);}else view=asImage(filtered,rows,cols);cv::imwrite((out/(name+"_"+mode+".png")).string(),view);}}
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
