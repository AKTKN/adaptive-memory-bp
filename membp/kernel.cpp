// Flooding min-sum on the Tanner graph of a detector error model.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct Graph {
    int m, n;
    const int *rows, *var, *cols, *edges, *check;
    const double *prior;
    const uint32_t *action;
};
struct Workspace {
    std::vector<double> v, mu, post, delta, gamma, history, sum;
    std::vector<uint8_t> bits, residual, flips, flip_sum;
    Workspace(const Graph& g)
        : v(g.rows[g.m]), mu(v.size()), post(g.n), delta(g.n), gamma(g.n),
          history(6*g.n), sum(g.n), bits(g.n), residual(g.m),
          flips(6*g.n), flip_sum(g.n) {}
};
inline double bound(double x, double lo, double hi) {
    return std::max(lo, std::min(hi, x));
}

template<int F>
void decode(const Graph& g, Workspace& s, const uint8_t* syndrome,
            int budget, const double* par, double lo, double hi, double cap,
            double inv_scale, const double* inv_degree, bool additive, int* result) {
    const double initial = par[0], offset = par[1], eta = par[2];
    const double* w = par+3;
    std::copy(g.prior,g.prior+g.n,s.post.begin());
    std::copy(syndrome,syndrome+g.m,s.residual.begin());
    for (int i=0; i<g.n; ++i) {
        s.bits[i] = g.prior[i] <= 0;
        for (int j=g.cols[i]; j<g.cols[i+1]; ++j) {
            int e=g.edges[j];
            s.v[e] = g.prior[i];
            if (s.bits[i]) s.residual[g.check[e]] ^= 1;
        }
    }
    if constexpr (F>0) {
        std::fill(s.delta.begin(),s.delta.end(),0.0);
        std::fill(s.gamma.begin(),s.gamma.end(),initial);
    }
    if constexpr (F==9) {
        std::copy(g.prior,g.prior+g.n,s.history.begin());
        std::copy(g.prior,g.prior+g.n,s.sum.begin());
        std::fill(s.flips.begin(),s.flips.end(),0);
        std::fill(s.flip_sum.begin(),s.flip_sum.end(),0);
    }
    double global_gamma=initial;
    for (int t=1; t<=budget; ++t) {
        for (int a=0; a<g.m; ++a) {
            bool sign=syndrome[a];
            int argmin=-1;
            double min1=1e100, min2=1e100;
            for (int e=g.rows[a]; e<g.rows[a+1]; ++e) {
                double val=s.v[e], mag=std::abs(val);
                sign ^= std::signbit(val);
                if (mag<=min1) { min2=min1; min1=mag; argmin=e; }
                else if (mag<min2) min2=mag;
            }
            for (int e=g.rows[a]; e<g.rows[a+1]; ++e) {
                double mag=(e==argmin)?min2:min1;
                s.mu[e]=(sign!=std::signbit(s.v[e]))?-mag:mag;
            }
        }
        if constexpr (F==0)
            global_gamma=(1-eta)*global_gamma+eta*bound(initial+offset,lo,hi);
        int logical=0;
        const int slot=(t%6)*g.n;
        for (int i=0; i<g.n; ++i) {
            double p=g.prior[i], old=s.post[i], strength=global_gamma;
            int first=g.cols[i], last=g.cols[i+1];
            if constexpr (F>0) {
                double B=p;
                int count=0;
                for (int j=first; j<last; ++j) {
                    int e=g.edges[j];
                    B+=s.mu[e];
                    count+=s.residual[g.check[e]];
                }
                double D=old-p;
                auto scale=[inv_scale](double x){return bound(x*inv_scale,-3.,3.);};
                double target=(additive?s.gamma[i]:initial)+offset+w[0]*scale(B)+w[1]*scale(D)
                    +w[2]*scale(s.delta[i])+w[3]*count*inv_degree[i];
                if constexpr (F==9) {
                    double zero=(std::abs(D)>1e-8)?bound(-B/D,lo,hi):0.;
                    double cost=s.bits[i]?-p:p;
                    target+=w[4]*zero+w[5]*scale(cost)+w[6]*scale(std::abs(old))
                        +w[7]*scale(s.sum[i]/std::min(t,6))
                        +w[8]*s.flip_sum[i]/std::max(1,std::min(t-1,6));
                }
                strength=(1-eta)*s.gamma[i]+eta*bound(target,lo,hi);
                s.gamma[i]=strength;
            }
            double accum=(1-strength)*p+strength*old;
            for (int j=first; j<last; ++j) {
                int e=g.edges[j];
                s.v[e]=accum;
                accum+=s.mu[e];
            }
            double suffix=0.;
            for (int j=last-1; j>=first; --j) {
                int e=g.edges[j];
                s.v[e]=bound(s.v[e]+suffix,-cap,cap);
                suffix+=s.mu[e];
            }
            double next=bound(accum,-cap,cap);
            bool bit=(next<=0);
            if constexpr (F>0) s.delta[i]=next-old;
            if constexpr (F==9) {
                int k=slot+i;
                if (t>=6) s.sum[i]-=s.history[k];
                s.history[k]=next;
                s.sum[i]+=next;
                int flipped=(bit!=bool(s.bits[i]));
                s.flip_sum[i]+=flipped-s.flips[k];
                s.flips[k]=flipped;
            }
            s.post[i]=next;
            s.bits[i]=bit;
            if (bit) logical^=g.action[i];
        }
        std::copy(syndrome,syndrome+g.m,s.residual.begin());
        for (int i=0; i<g.n; ++i) if (s.bits[i]) {
            for (int j=g.cols[i]; j<g.cols[i+1]; ++j)
                s.residual[g.check[g.edges[j]]]^=1;
        }
        bool valid=std::none_of(s.residual.begin(),s.residual.end(),[](uint8_t x){return x!=0;});
        if (valid || t==budget) {
            result[0]=valid; result[1]=logical; result[2]=t;
            return;
        }
    }
}
extern "C" void decode_batch(int m, int n, int shots, int budget, int threads,
        int features, int additive, const int* rows, const int* var, const int* cols,
        const int* edges, const int* check, const double* prior, const uint32_t* action,
        const uint8_t* syndromes, const double* params, double lo, double hi,
        double cap, double scale, int* out) {
    Graph g{m,n,rows,var,cols,edges,check,prior,action};
    std::vector<double> inv_degree(n);
    for (int i=0;i<n;++i) inv_degree[i]=1./std::max(1,cols[i+1]-cols[i]);
    #pragma omp parallel num_threads(threads)
    {
        Workspace s(g);
        #pragma omp for schedule(dynamic,16)
        for (int k=0;k<shots;++k) {
            auto execute=[&](auto dim) {
                decode<decltype(dim)::value>(g,s,syndromes+k*m,budget,params,
                    lo,hi,cap,1./scale,inv_degree.data(),additive,out+3*k);
            };
            if (features==0) execute(std::integral_constant<int,0>{});
            else if (features==4) execute(std::integral_constant<int,4>{});
            else execute(std::integral_constant<int,9>{});
        }
    }
}
