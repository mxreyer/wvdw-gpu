// src/main.cu

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <chrono>
#include <mcps/montecarlo.hpp>
#include <proc/aa_ffbar.hpp>

// kernel that computes event weights
__global__ void event_weight_kernel(mcps::event_weight<double, me2_ss_integrand<double>> ew, double* res, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {res[i] = ew(i);}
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

    const unsigned long long n = 10000000;
    unsigned long long seed = 12345;

    me2_ss_integrand<double> integrand{mf, Qf, e};
    mcps::event_weight ew{integrand, sqrts, mf, mf, seed};

    /****************************************************/
    /* GPU                                              */
    /****************************************************/

    std::vector<double> h_gpures(n);   // h_ = host (CPU) memory
    double* d_gpures = nullptr;        // d_ = device (GPU) memory
    check(cudaMalloc(&d_gpures, n * sizeof(double)));

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start);

    event_weight_kernel<<<(n + 255) / 256, 256>>>(ew, d_gpures, n);  // 256 threads per block, enough blocks to cover n

    cudaEventRecord(stop);
    check(cudaGetLastError());         // was kernel launch accepted?
    check(cudaEventSynchronize(stop)); // wait for kernel; ran without errors?
    float gpu_ms = 0;
    cudaEventElapsedTime(&gpu_ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    check(cudaMemcpy(h_gpures.data(), d_gpures, n * sizeof(double),
                     cudaMemcpyDeviceToHost));
    check(cudaFree(d_gpures));


    /****************************************************/
    /* CPU                                              */
    /****************************************************/

    std::vector<double> h_cpures(n);

    auto t0 = std::chrono::steady_clock::now();
    for (unsigned long long i=0; i<n; i++) {
        h_cpures[i] = ew(i);
    }
    auto t1 = std::chrono::steady_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    /****************************************************/
    /* summarize                                        */
    /****************************************************/

    double max_rel_diff(0.);
    for (unsigned long long i=0; i<n; i++) {
        max_rel_diff = std::max(max_rel_diff, std::abs(h_gpures[i]-h_cpures[i])/h_cpures[i]);
    }

    std::printf("max (GPU-CPU)/CPU = %.17g\n", max_rel_diff);
    std::printf("GPU time:  %.3g ms\n", gpu_ms);
    std::printf("CPU time:  %.3g ms\n", cpu_ms);
    std::printf("speedup:   %.3g x\n", cpu_ms/gpu_ms);
}