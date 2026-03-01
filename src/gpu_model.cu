#include <cuda_runtime.h>

#include "galaxy_model.h"

#define CUDA_CHECK(expr)                                                      \
    do {                                                                      \
        cudaError_t _err = (expr);                                            \
        if (_err != cudaSuccess) {                                            \
            return (int)_err;                                                 \
        }                                                                     \
    } while (0)

__global__ void halo_mass_kernel(const double *radii_kpc,
                                 size_t n,
                                 double rho_0_Msun_per_kpc3,
                                 double *halo_mass_Msun) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    double r = radii_kpc[idx];
    if (r <= 0.0) {
        halo_mass_Msun[idx] = 0.0;
        return;
    }
    const double four_thirds_pi = 4.1887902047863905; /* 4/3 * pi */
    halo_mass_Msun[idx] = four_thirds_pi * rho_0_Msun_per_kpc3 * r * r * r;
}

int compute_halo_mass_gpu(const GalaxyParams *params,
                          const double *radii_kpc,
                          size_t n,
                          double *halo_mass_Msun,
                          float *elapsed_ms) {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count == 0) {
        return (int)(err != cudaSuccess ? err : cudaErrorNoDevice);
    }

    double *d_radii = nullptr;
    double *d_halo = nullptr;

    CUDA_CHECK(cudaMalloc((void **)&d_radii, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&d_halo, n * sizeof(double)));

    cudaEvent_t start, stop;
    if (elapsed_ms != nullptr) {
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(start, 0));
    }

    CUDA_CHECK(cudaMemcpy(d_radii, radii_kpc, n * sizeof(double), cudaMemcpyHostToDevice));

    const int block_size = 256;
    int grid_size = (int)((n + block_size - 1) / block_size);
    halo_mass_kernel<<<grid_size, block_size>>>(
        d_radii, n, params->halo_density_Msun_per_kpc3, d_halo);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(halo_mass_Msun, d_halo, n * sizeof(double), cudaMemcpyDeviceToHost));

    if (elapsed_ms != nullptr) {
        CUDA_CHECK(cudaEventRecord(stop, 0));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(elapsed_ms, start, stop));
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    cudaFree(d_radii);
    cudaFree(d_halo);

    return 0;
}
