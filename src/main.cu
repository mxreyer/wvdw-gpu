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
template <typename T>
__global__ void event_weight_kernel(mcps::event_weight<T, me2_ss_integrand<T>> ew, T* res, unsigned long long n) {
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

template <typename Tgpu, typename Tcpu>
void run_gpu_vs_cpu() {

    double Qf_dbl     = 1.;
    double alpha_dbl  = 1./137.036;
    double e_dbl      = std::sqrt(4.*M_PI*alpha_dbl);
    double sqrts_dbl  = 1000.;
    double mf_dbl     = 162.;

    const unsigned long long n = 10000000;
    unsigned long long n_bad = 0;
    unsigned long long seed = 12345;

    me2_ss_integrand<Tgpu> integrand_gpu{Tgpu(mf_dbl), Tgpu(Qf_dbl), Tgpu(e_dbl)};
    mcps::event_weight ew_gpu{integrand_gpu, Tgpu(sqrts_dbl), Tgpu(mf_dbl), Tgpu(mf_dbl), seed};

    me2_ss_integrand<Tcpu> integrand_cpu{Tcpu(mf_dbl), Tcpu(Qf_dbl), Tcpu(e_dbl)};
    mcps::event_weight ew_cpu{integrand_cpu, Tcpu(sqrts_dbl), Tcpu(mf_dbl), Tcpu(mf_dbl), seed};

    /****************************************************/
    /* GPU                                              */
    /****************************************************/

    std::vector<Tgpu> h_gpures(n);   // h_ = host (CPU) memory
    Tgpu* d_gpures = nullptr;        // d_ = device (GPU) memory
    check(cudaMalloc(&d_gpures, n * sizeof(Tgpu)));

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start);

    const int n_rep=100;
    for (int r=0; r<n_rep; r++) {
        event_weight_kernel<<<(n + 255) / 256, 256>>>(ew_gpu, d_gpures, n);  // 256 threads per block, enough blocks to cover n
    }

    cudaEventRecord(stop);
    check(cudaGetLastError());         // was kernel launch accepted?
    check(cudaEventSynchronize(stop)); // wait for kernel; ran without errors?
    float gpu_ms = 0;
    cudaEventElapsedTime(&gpu_ms, start, stop);
    gpu_ms /= n_rep;
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    // copy data back and accumulate XS on cpu
    auto t0_acc = std::chrono::steady_clock::now();
    
    check(cudaMemcpy(h_gpures.data(), d_gpures, n * sizeof(Tgpu),
                     cudaMemcpyDeviceToHost));

    mcps::mcres<double> res_gpu; // accumulate in double regardless of T
    for (unsigned long long i = 0; i < n; i++) {
        add(res_gpu, h_gpures[i]);
    }

    double pbfac=mcps::pb_conv_fac;
    double fxfac=mcps::fluxfac(sqrts_dbl);
    double mean_pb_gpu  = pbfac*fxfac*mcps::meanw(res_gpu);
    double err_pb_gpu   = pbfac*fxfac*mcps::err(res_gpu);

    auto t1_acc = std::chrono::steady_clock::now();
    double mc_acc_ms = std::chrono::duration<double, std::milli>(t1_acc - t0_acc).count();

    check(cudaFree(d_gpures));

    /****************************************************/
    /* CPU                                              */
    /****************************************************/

    std::vector<Tcpu> h_cpures(n);

    auto t0_cpu = std::chrono::steady_clock::now();
    for (unsigned long long i=0; i<n; i++) {
        h_cpures[i] = ew_cpu(i);
    }
    auto t1_cpu = std::chrono::steady_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(t1_cpu - t0_cpu).count();

    // accumulate XS on cpu
    mcps::mcres<double> res_cpu; // accumulate in double regardless of T
    for (unsigned long long i = 0; i < n; i++) {
        add(res_cpu, h_cpures[i]);
    }
    double mean_pb_cpu  = pbfac*fxfac*mcps::meanw(res_cpu);
    double err_pb_cpu   = pbfac*fxfac*mcps::err(res_cpu);

    /****************************************************/
    /* summarize                                        */
    /****************************************************/

    double max_rel_diff(0.);
    for (unsigned long long i=0; i<n; i++) {
        if (!std::isfinite(h_gpures[i])) n_bad++;
        max_rel_diff = std::max(max_rel_diff, std::abs((double)h_gpures[i]-(double)h_cpures[i])/(double)h_cpures[i]);
    }

    std::printf("max (GPU-CPU)/CPU =  %.17g\n",   max_rel_diff);
    std::printf("GPU time:            %.3g ms\n", gpu_ms);
    std::printf("CPU time:            %.3g ms\n", cpu_ms);
    std::printf("speedup:             %.3g x\n",  cpu_ms/gpu_ms);
    std::printf("copy and sum on CPU: %.3g ms\n", mc_acc_ms);
    std::printf("bad gpu pts:         %llu\n",    n_bad);

    // Breit-Wheeler result
    double bw_pb = mcps::pb_conv_fac*breit_wheeler_totxs<double>(sqrts_dbl, mf_dbl, Qf_dbl, alpha_dbl);

    std::printf("XS (BW):  %.7g           pb\n", bw_pb);
    std::printf("XS (CPU): (%.7g +- %.3g) pb = BW %+.3g sigma\n", mean_pb_cpu, err_pb_cpu, (mean_pb_cpu-bw_pb)/err_pb_cpu);
    std::printf("XS (GPU): (%.7g +- %.3g) pb = BW %+.3g sigma\n", mean_pb_gpu, err_pb_gpu, (mean_pb_gpu-bw_pb)/err_pb_gpu);
}

int main() {
    std::printf("--- gpu: double, cpu: double ---\n");
    run_gpu_vs_cpu<double, double>();
    std::printf("--- gpu: float, cpu: float   ---\n");
    run_gpu_vs_cpu<float, float>();
    std::printf("--- gpu: float, cpu: double  ---\n");
    run_gpu_vs_cpu<float, double>();
}