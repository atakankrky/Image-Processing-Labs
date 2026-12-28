#pragma once
#include "vectors.hpp"
#include <opencv2/ml.hpp>
#include <filesystem>
#include <map>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>

namespace lab {
using namespace cv;
using namespace cv::ml;
using namespace std;
constexpr int CLASSES=5;
const vector<string> names={"airplanes","Motorbikes","watch","bonsai","butterfly"};
const vector<string> methods={"SVM_linear","SVM_RBF","RTrees","Manual_1","Manual_3","Manual_5",
                              "OpenCV_1","OpenCV_3","OpenCV_5"};
const vector<string> modes={"all","color","lbp","hog"};
const vector<int> ks={1,3,5};
struct Data {
    Mat x,y;
    vector<string> paths;
    void add(const features::Descriptor& d,int label,const string& path) {
        x.push_back(d.combined);
        y.push_back(label);
        paths.push_back(path);
    }
    Mat view(const string& mode) const {
        using namespace features;
        if(mode=="all") return x;
        int start=mode=="color"?0:mode=="lbp"?COLOR_DIM:COLOR_DIM+LBP_DIM;
        int len=mode=="color"?COLOR_DIM:mode=="lbp"?LBP_DIM:HOG_DIM;
        Mat v=x.colRange(start,start+len).clone();
        for(int i=0;i<v.rows;++i) {
            Mat row=v.row(i);
            normalize(row,row,1,0,NORM_L2);
        }
        return v;
    }
};

using Predictions=map<string,vector<int>>;
inline Predictions manual(const Mat& train,const Mat& labels,const Mat& queries) {
    Predictions out;
    CV_Assert(train.rows>=5 && train.cols==queries.cols);
    for(int i=0;i<queries.rows;++i) {
        vector<pair<double,int>> rank;
        for(int j=0;j<train.rows;++j)
            rank.emplace_back(features::distanceL2(queries.row(i),train.row(j)),j);
        partial_sort(rank.begin(),rank.begin()+5,rank.end());
        // Eşit oy sayısında küçük sınıf numarasını seç.
        for(int k:ks) {
            array<int,CLASSES> votes{};
            for(int n=0;n<k;++n) ++votes.at(labels.at<int>(rank[n].second));
            int result=int(max_element(votes.begin(),votes.end())-votes.begin());
            out["Manual_"+to_string(k)].push_back(result);
        }
    }
    return out;
}

inline void infer(Predictions& out,const Mat& q,const Ptr<KNearest>& knn,
                  const map<string,Ptr<StatModel>>& models) {
    for(int k:ks) {
        Mat pred;
        knn->findNearest(q,k,pred);
        for(int i=0;i<q.rows;++i)
            out["OpenCV_"+to_string(k)].push_back(cvRound(pred.at<float>(i)));
    }
    for(const auto& [name,model]:models) {
        Mat pred;
        model->predict(q,pred);
        for(int i=0;i<q.rows;++i) out[name].push_back(cvRound(pred.at<float>(i)));
    }
}

struct Suite {
    Mat ref,labels;
    Ptr<KNearest> knn;
    map<string,Ptr<StatModel>> models;

    void fit(const Mat& x,const Mat& y,ofstream& log,const string& stage) {
        CV_Assert(x.type()==CV_32F && y.type()==CV_32S && x.rows==y.rows && y.cols==1);
        ref=x; labels=y;
        knn=KNearest::create();
        knn->setIsClassifier(true);
        knn->setAlgorithmType(KNearest::BRUTE_FORCE);
        Mat yf;
        y.convertTo(yf,CV_32F);
        CV_Assert(knn->train(x,ROW_SAMPLE,yf));
        for(int kernel:{SVM::LINEAR,SVM::RBF}) {
            setRNGSeed(42);
            auto m=SVM::create();
            m->setType(SVM::C_SVC);
            m->setKernel(kernel);
            m->setTermCriteria(TermCriteria(TermCriteria::MAX_ITER|TermCriteria::EPS,3000,1e-5));
            auto training=TrainData::create(x,ROW_SAMPLE,y);
            // Üç katlı çapraz doğrulama. C ve RBF gamma değerleri yalnız eğitime dayanır.
            ParamGrid c(.1,11,10), gamma(.1,11,10);
            CV_Assert(m->trainAuto(training,3,c,gamma));
            string key=kernel==SVM::LINEAR?"SVM_linear":"SVM_RBF";
            models[key]=m;
            log<<stage<<','<<key<<','<<m->getC()<<','<<m->getGamma()<<'\n';
        }
        setRNGSeed(42);
        auto forest=RTrees::create();
        forest->setMaxDepth(16);
        forest->setMinSampleCount(2);
        forest->setActiveVarCount(0);
        forest->setTermCriteria(TermCriteria(TermCriteria::MAX_ITER,100,0));
        CV_Assert(forest->train(x,ROW_SAMPLE,y));
        models["RTrees"]=forest;
    }
    Predictions predict(const Mat& q) const {
        auto out=manual(ref,labels,q);
        infer(out,q,knn,models);
        return out;
    }
    void save(const string& dir) const {
        filesystem::create_directories(dir);
        // Elle yazılan k-NN için eğitim örnekleri ve etiketleri yeterli.
        FileStorage f(dir+"/manual.yml.gz",FileStorage::WRITE|FileStorage::BASE64);
        CV_Assert(f.isOpened());
        f<<"x"<<ref<<"y"<<labels;
        f.release();
        knn->save(dir+"/KNearest.yml.gz");
        for(const auto& [name,model]:models) model->save(dir+"/"+name+".yml.gz");
    }
    void load(const string& dir) {
        FileStorage f(dir+"/manual.yml.gz",FileStorage::READ);
        CV_Assert(f.isOpened());
        f["x"]>>ref; f["y"]>>labels;
        knn=KNearest::load(dir+"/KNearest.yml.gz");
        for(string s:{"SVM_linear","SVM_RBF"}) models[s]=SVM::load(dir+"/"+s+".yml.gz");
        models["RTrees"]=RTrees::load(dir+"/RTrees.yml.gz");
        CV_Assert(knn->isTrained() && ref.type()==CV_32F && labels.type()==CV_32S);
        for(const auto& p:models) CV_Assert(p.second->isTrained());
    }
};
}
