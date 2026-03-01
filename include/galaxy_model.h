#ifndef GALAXY_MODEL_H
#define GALAXY_MODEL_H

#include <stddef.h>

typedef struct {
    double radius_kpc;                    /* Outer radius of the galaxy (kpc) */
    double visible_mass_Msun;             /* Total visible (baryonic) mass (Msun) */
    double halo_density_Msun_per_kpc3;    /* Constant-density dark matter halo (Msun / kpc^3) */
} GalaxyParams;

typedef enum {
    MODEL_VISIBLE_ONLY = 0,
    MODEL_VISIBLE_PLUS_HALO = 1
} GalaxyModel;

/* CPU: visible (baryonic) mass only. */
void compute_visible_mass_cpu(const GalaxyParams *params,
                              const double *radii_kpc,
                              size_t n,
                              double *visible_mass_Msun);

/* CPU: halo mass only (for validation). */
void compute_halo_mass_cpu(const GalaxyParams *params,
                           const double *radii_kpc,
                           size_t n,
                           double *halo_mass_Msun);

/* CPU: combine visible + halo masses and compute circular velocity. */
void compute_velocity_from_masses(const double *radii_kpc,
                                  const double *visible_mass_Msun,
                                  const double *halo_mass_Msun,
                                  size_t n,
                                  double *velocities_kms);

/* GPU: halo mass only. Returns 0 on success, non-zero if no CUDA device. */
int compute_halo_mass_gpu(const GalaxyParams *params,
                          const double *radii_kpc,
                          size_t n,
                          double *halo_mass_Msun,
                          float *elapsed_ms);

/* Gravitational constant in convenient astrophysical units:
 * G ≈ 4.30091e-6 kpc (km/s)^2 / Msun
 * With radius in kpc and mass in Msun, velocities come out in km/s.
 */
#define G_KPC_KMS 4.30091e-6

#endif /* GALAXY_MODEL_H */

