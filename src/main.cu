// src/main.cu

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <mcps/montecarlo.hpp>
#include <proc/aa_ffbar.hpp>

// kernel that computes event weights
__global__ void event_weight_kernel(mcps::event_weight<double, me2_ss_integrand<double>> ew, double* out, unsigned long long n) {
    unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {out[i] = ew(i);}
}

// CUDA calls don't stop the program when they fail, so check each one
void check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::printf("CUDA error: %s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

int main() {

    double Qf     = 1.;
    double alpha  = 1./137.036;
    double e      = std::sqrt(4.*M_PI*alpha);
    double sqrts  = 1000.;
    double mf     = 162.;

    const unsigned long long n = 1000;
    unsigned long long seed = 12345;

    me2_ss_integrand<double> integrand{mf, Qf, e};
    mcps::event_weight ew{integrand, sqrts, mf, mf, seed};

    std::vector<double> h_out(n);   // h_ = host (CPU) memory
    double* d_out = nullptr;        // d_ = device (GPU) memory

    check(cudaMalloc(&d_out, n * sizeof(double)));
    event_weight_kernel<<<(n + 255) / 256, 256>>>(ew, d_out, n);  // 4 blocks of 256 threads
    check(cudaGetLastError());                                // did the launch work?
    check(cudaMemcpy(h_out.data(), d_out, n * sizeof(double),
                     cudaMemcpyDeviceToHost));
    check(cudaFree(d_out));

    double cpu_result(0.);
    std::printf("GPU - CPU = ...\n");
    std::printf("-----------------------\n");
    for (unsigned long long i=0; i<n; i++) {
        cpu_result = ew(i);
        std::printf("%.17g - %.17g = %.17g\n", h_out[i], cpu_result, h_out[i]-cpu_result);
    }
}