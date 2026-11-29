#pragma once
#include <vector>
#include <complex>
#include <cmath>
#include <stdexcept>
#include <algorithm>
using Complex = std::complex<double>;
using Spectrum = std::vector<Complex>;
constexpr double PI = 3.14159265358979323846;
// Radix-2 Cooley-Tukey: computes the DFT in O(N log N).
inline Spectrum dft(Spectrum a, bool inverse=false) {
    const size_t n=a.size();
    if(!n || (n & (n-1))) throw std::invalid_argument("Length must be power of two");
    for(size_t i=1,j=0;i<n;++i){
        size_t bit=n>>1; for(;j&bit;bit>>=1) j^=bit; j^=bit;
        if(i<j) std::swap(a[i],a[j]);
    }
    for(size_t len=2;len<=n;len*=2){
        Complex root=std::polar(1.0,(inverse?2:-2)*PI/len);
        for(size_t i=0;i<n;i+=len){Complex w=1;
            for(size_t j=0;j<len/2;++j){Complex u=a[i+j],v=a[i+j+len/2]*w;
                a[i+j]=u+v;a[i+j+len/2]=u-v;w*=root;}
        }
        if(len==n) break;
    }
    if(inverse) for(auto& z:a) z/=double(n);
    return a;
}
inline Spectrum dft2(Spectrum a, size_t rows,size_t cols,bool inverse=false){
    if(a.size()!=rows*cols || !rows || !cols) throw std::invalid_argument("Invalid dimensions");
    for(size_t y=0;y<rows;++y){ Spectrum row(a.begin()+y*cols,a.begin()+(y+1)*cols);row=dft(row,inverse);std::copy(row.begin(),row.end(),a.begin()+y*cols); }
    for(size_t x=0;x<cols;++x){Spectrum col(rows);for(size_t y=0;y<rows;++y)col[y]=a[y*cols+x];col=dft(col,inverse);for(size_t y=0;y<rows;++y)a[y*cols+x]=col[y];}
    return a;
}
