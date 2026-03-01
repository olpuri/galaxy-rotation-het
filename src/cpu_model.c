#include <math.h>
#include "galaxy_model.h"

static double enclosed_mass_visible(const GalaxyParams *params, double r_kpc) {
    if (r_kpc >= params->radius_kpc) {
        return params->visible_mass_Msun;
    }
    if (r_kpc <= 0.0) {
        return 0.0;
    }
    double x = r_kpc / params->radius_kpc;
    return params->visible_mass_Msun * x * x * x;
}

static double enclosed_mass_halo(const GalaxyParams *params, double r_kpc) {
    if (r_kpc <= 0.0) {
        return 0.0;
    }
    const double four_thirds_pi = 4.1887902047863905; /* 4/3 * pi */
    return four_thirds_pi * params->halo_density_Msun_per_kpc3 * r_kpc * r_kpc * r_kpc;
}

void compute_visible_mass_cpu(const GalaxyParams *params,
                              const double *radii_kpc,
                              size_t n,
                              double *visible_mass_Msun) {
    for (size_t i = 0; i < n; ++i) {
        visible_mass_Msun[i] = enclosed_mass_visible(params, radii_kpc[i]);
    }
}

void compute_halo_mass_cpu(const GalaxyParams *params,
                          const double *radii_kpc,
                          size_t n,
                          double *halo_mass_Msun) {
    for (size_t i = 0; i < n; ++i) {
        halo_mass_Msun[i] = enclosed_mass_halo(params, radii_kpc[i]);
    }
}

void compute_velocity_from_masses(const double *radii_kpc,
                                  const double *visible_mass_Msun,
                                  const double *halo_mass_Msun,
                                  size_t n,
                                  double *velocities_kms) {
    for (size_t i = 0; i < n; ++i) {
        double r = radii_kpc[i];
        double m_total = visible_mass_Msun[i] + halo_mass_Msun[i];
        if (r <= 0.0 || m_total <= 0.0) {
            velocities_kms[i] = 0.0;
        } else {
            double v2 = G_KPC_KMS * m_total / r;
            velocities_kms[i] = v2 > 0.0 ? sqrt(v2) : 0.0;
        }
    }
}
