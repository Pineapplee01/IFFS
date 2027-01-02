// Scores I(Y;Q_j | group) in bits for dense group ids and row-major codes[field][sample].
#include <cmath>
#include <vector>
#include <algorithm>
extern "C" void gains(int n,int d,int C,int G,const int* g,const int* y,
                      const unsigned char* codes,const int* radix,double* out){
    std::vector<int> counts(G*C),total(G),mixed;
    std::vector<double> table(n+1);
    for(int i=1;i<=n;i++) table[i]=i*std::log2(double(i));
    for(int i=0;i<n;i++){counts[g[i]*C+y[i]]++;total[g[i]]++;}
    double h=0;
    std::vector<int> map(G,-1);
    int groups=0;
    for(int a=0;a<G;a++){
        int nonzero=0;
        for(int c=0;c<C;c++) nonzero+=counts[a*C+c]>0;
        if(nonzero<2) continue;
        map[a]=groups++;
        h+=table[total[a]];
        for(int c=0;c<C;c++) h-=table[counts[a*C+c]];
    }
    for(int i=0;i<n;i++) if(map[g[i]]>=0) mixed.push_back(i);
    std::vector<int> base(n);
    for(int i:mixed) base[i]=map[g[i]];
    for(int j=0;j<d;j++){
        if(out[j]<=0) continue;
        int b=radix[j];
        std::vector<int> hist(groups*b*(C+1));
        auto q=codes+n*j;
        for(int i:mixed){
            int k=(base[i]*b+q[i])*(C+1);
            hist[k+y[i]]++;hist[k+C]++;
        }
        double after=0;
        for(int k=0;k<groups*b*(C+1);k+=C+1){
            if(!hist[k+C]) continue;
            after+=table[hist[k+C]];
            for(int c=0;c<C;c++) after-=table[hist[k+c]];
        }
        out[j]=std::min(out[j],std::max(0.,(h-after)/n));
    }
}
