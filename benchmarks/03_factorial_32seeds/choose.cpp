#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#ifdef _WIN32
#define PUBLIC __declspec(dllexport)
#else
#define PUBLIC
#endif
// Incremental qNEI on shared joint paths. Each new pending point enters the baseline.
extern "C" PUBLIC void choose(const double* draws, const double* initial, const unsigned char* mask,
 const int* tie_order, int paths, int n, int batch, int smooth, int* chosen) {
    std::vector<double> best(initial, initial+paths), scores(n);
    std::vector<unsigned char> blocked(mask,mask+n);
    constexpr double tau=1e-6;
    for (int j=0;j<batch;++j) {
        std::fill(scores.begin(),scores.end(),0.);
        for (int s=0;s<paths;++s) {
            const double* row=draws+s*n;
            for (int i=0;i<n;++i) {
                double delta=row[i]-best[s];
                double value=std::max(0.,delta);
                if (smooth) {
                    double u=delta/tau;
                    // BoTorch fatplus with alpha=0.1; softplus tails below machine precision.
                    if (std::abs(u)<36.) value+=tau*std::log1p(std::exp(-std::abs(u)));
                    value+=0.1*tau/(1.+u*u);
                }
                scores[i]+=value;
            }
        }
        double top=-std::numeric_limits<double>::infinity();
        int next=-1;
        for (int k=0;k<n;++k) {
            int i=tie_order[k];
            if (blocked[i]) continue;
            double score=smooth?std::log(scores[i]/paths):scores[i]/paths;
            if (score>top) { top=score; next=i; }
        }
        if (next<0) { std::fill(chosen+j,chosen+batch,-1); return; }
        chosen[j]=next; blocked[next]=1;
        for (int s=0;s<paths;++s) best[s]=std::max(best[s],draws[s*n+next]);
    }
}
