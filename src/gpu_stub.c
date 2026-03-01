#include "galaxy_model.h"

/* CPU-only stub implementation used when building without CUDA.
 * This satisfies the linker and allows the main program to detect
 * the absence of a GPU at runtime via a non-zero return code.
 */
int compute_halo_mass_gpu(const GalaxyParams *params,
                          const double *radii_kpc,
                          size_t n,
                          double *halo_mass_Msun,
                          float *elapsed_ms) {
    (void)params;
    (void)radii_kpc;
    (void)n;
    (void)halo_mass_Msun;
    if (elapsed_ms != NULL) {
        *elapsed_ms = 0.0f;
    }
    return -1;
}
