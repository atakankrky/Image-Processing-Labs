#include "models.hpp"
#include <opencv2/imgcodecs.hpp>
#include <set>

using namespace lab;
Data fitSet, validation, trainSet, testSet;

void loadSplit(bool testing) {
    ifstream list("split.csv");
    string line;
    getline(list,line);
    while(getline(list,line)) {
        stringstream row(line);
        string id,name,path,sha,part,role;
        getline(row,id,','); getline(row,name,','); getline(row,path,',');
        getline(row,sha,','); getline(row,part,','); getline(row,role);
        if((part=="test")!=testing) continue;
        int label=stoi(id);
        CV_Assert(names.at(label)==name);
        Mat img=imread(path,IMREAD_COLOR);
        if(img.empty()) throw runtime_error(path);
        auto d=features::extract(img);
        if(testing) testSet.add(d,label,path);
        else {
            trainSet.add(d,label,path);
            (role=="fit"?fitSet:validation).add(d,label,path);
        }
    }
}

int correct(const vector<int>& guesses,const Mat& truth) {
    CV_Assert(int(guesses.size())==truth.rows);
    int hits=0;
    for(int i=0;i<truth.rows;++i) hits+=guesses[i]==truth.at<int>(i);
    return hits;
}

int main() try {
    setNumThreads(4);
    setRNGSeed(42);
    filesystem::create_directories("outputs");
    ofstream params("outputs/params.csv"),scores("outputs/validation.csv");
    params<<"stage,model,C,gamma\n";
    scores<<"model,correct,n\n";
    loadSplit(false);
    CV_Assert(trainSet.x.rows==344 && trainSet.x.cols==features::DIM);
    cout<<"OpenCV "<<CV_VERSION<<" | train "<<trainSet.x.size()<<" CV_32F | y CV_32S"<<endl;
    string selected;
    int best=-1;
    {
        Suite s;
        s.fit(fitSet.x,fitSet.y,params,"selection");
        auto pred=s.predict(validation.x);
        for(const auto& name:methods) {
            int hits=correct(pred.at(name),validation.y);
            scores<<name<<','<<hits<<','<<validation.x.rows<<'\n';
            cout<<name<<" validation "<<hits<<"/"<<validation.x.rows<<endl;
            if(hits>best) {best=hits; selected=name;}
        }
    }
    scores.close();
    cout<<"Selected: "<<selected<<endl;
    ofstream("outputs/selected.txt")<<selected<<'\n';
    // Test görüntüleri okunmadan önce bütün modeller eğitilip diske yazılır.
    for(const string& mode:modes) {
        cout<<"Training "<<mode<<endl;
        Suite s;
        s.fit(trainSet.view(mode),trainSet.y,params,mode);
        s.save("models/"+mode);
    }
    params.close();
    loadSplit(true);
    CV_Assert(testSet.x.rows==147 && testSet.y.type()==CV_32S);
    ofstream out("outputs/predictions.csv");
    out<<"features,path,actual";
    for(const auto& name:methods) out<<','<<name;
    out<<'\n';
    for(const string& mode:modes) {
        Suite s;
        s.load("models/"+mode);
        CV_Assert(norm(s.labels,trainSet.y,NORM_INF)==0 && norm(s.ref,trainSet.view(mode),NORM_INF)==0);
        auto pred=s.predict(testSet.view(mode));
        cout<<mode;
        for(const auto& name:methods) cout<<" | "<<name<<' '<<correct(pred.at(name),testSet.y);
        cout<<endl;
        for(int i=0;i<testSet.x.rows;++i) {
            out<<mode<<','<<testSet.paths[i]<<','<<testSet.y.at<int>(i);
            for(const auto& name:methods) out<<','<<pred.at(name)[i];
            out<<'\n';
        }
    }
    out.close();
    ofstream("outputs/version.txt")<<CV_VERSION<<'\n';
    return 0;
} catch(const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
