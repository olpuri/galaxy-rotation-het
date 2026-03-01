#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "galaxy_model.h"

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [num_samples] [radius_kpc] [visible_mass_Msun] [halo_density] [output.csv]\n"
            "Defaults: num_samples=200000, radius_kpc=30, visible_mass_Msun=5e10, halo_density=0.015\n"
            "If output.csv is given, writes r,velocity for plotting.\n",
            prog);
}

static double elapsed_ms(const struct timespec *start, const struct timespec *end) {
    double sec = (double)(end->tv_sec - start->tv_sec);
    double nsec = (double)(end->tv_nsec - start->tv_nsec);
    return sec * 1000.0 + nsec / 1.0e6;
}

static void fill_radii(double *radii_kpc, size_t n, double r_max_kpc) {
    if (n == 0) {
        return;
    }
    double dr = r_max_kpc / (double)n;
    for (size_t i = 0; i < n; ++i) {
        radii_kpc[i] = dr * (double)(i + 1);
    }
}

static void compare_halo_mass(const double *cpu,
                              const double *gpu,
                              size_t n,
                              double *out_max_abs,
                              double *out_max_rel) {
    double max_abs = 0.0;
    double max_rel = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double c = cpu[i];
        double g = gpu[i];
        double diff = fabs(c - g);
        if (diff > max_abs) {
            max_abs = diff;
        }
        double denom = fabs(c) > 1e-12 ? fabs(c) : 1e-12;
        double rel = diff / denom;
        if (rel > max_rel) {
            max_rel = rel;
        }
    }
    if (out_max_abs) {
        *out_max_abs = max_abs;
    }
    if (out_max_rel) {
        *out_max_rel = max_rel;
    }
}

int main(int argc, char **argv) {
    size_t num_samples = 200000;
    GalaxyParams params;
    params.radius_kpc = 30.0;
    params.visible_mass_Msun = 5.0e10;
    params.halo_density_Msun_per_kpc3 = 0.015;

    if (argc > 1 && (strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0)) {
        usage(argv[0]);
        return EXIT_SUCCESS;
    }

    if (argc > 1) {
        num_samples = (size_t)strtoull(argv[1], NULL, 10);
    }
    if (argc > 2) {
        params.radius_kpc = strtod(argv[2], NULL);
    }
    if (argc > 3) {
        params.visible_mass_Msun = strtod(argv[3], NULL);
    }
    if (argc > 4) {
        params.halo_density_Msun_per_kpc3 = strtod(argv[4], NULL);
    }
    const char *out_csv = (argc > 5) ? argv[5] : NULL;

    if (num_samples == 0 || params.radius_kpc <= 0.0 || params.visible_mass_Msun <= 0.0) {
        fprintf(stderr, "Invalid input parameters.\n");
        usage(argv[0]);
        return EXIT_FAILURE;
    }

    printf("Galaxy parameters:\n");
    printf("  samples                    : %zu\n", num_samples);
    printf("  radius (kpc)               : %.3f\n", params.radius_kpc);
    printf("  visible mass (Msun)        : %.3e\n", params.visible_mass_Msun);
    printf("  halo density (Msun/kpc^3)  : %.3e\n\n", params.halo_density_Msun_per_kpc3);

    double *radii = (double *)malloc(num_samples * sizeof(double));
    double *visible_mass = (double *)malloc(num_samples * sizeof(double));
    double *halo_mass = (double *)malloc(num_samples * sizeof(double));
    double *velocity = (double *)malloc(num_samples * sizeof(double));

    if (!radii || !visible_mass || !halo_mass || !velocity) {
        fprintf(stderr, "Failed to allocate host memory.\n");
        free(radii);
        free(visible_mass);
        free(halo_mass);
        free(velocity);
        return EXIT_FAILURE;
    }

    fill_radii(radii, num_samples, params.radius_kpc);

    struct timespec t0, t1;
    double cpu_visible_ms = 0.0;
    float gpu_halo_ms = 0.0f;
    double cpu_combine_ms = 0.0;

    /* Phase 1: CPU computes visible mass */
    clock_gettime(CLOCK_MONOTONIC, &t0);
    compute_visible_mass_cpu(&params, radii, num_samples, visible_mass);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    cpu_visible_ms = elapsed_ms(&t0, &t1);

    /* Phase 2: GPU computes halo mass */
    int err = compute_halo_mass_gpu(&params, radii, num_samples, halo_mass, &gpu_halo_ms);
    if (err != 0) {
        fprintf(stderr,
                "GPU computation failed or no CUDA device available.\n"
                "CPU visible-mass phase completed; build with 'make cpu' for a\n"
                "CUDA-free version that exits after the visible-mass phase.\n");
        free(radii);
        free(visible_mass);
        free(halo_mass);
        free(velocity);
        return EXIT_SUCCESS;
    }

    /* Phase 3: CPU combines masses and computes velocity */
    clock_gettime(CLOCK_MONOTONIC, &t0);
    compute_velocity_from_masses(radii, visible_mass, halo_mass, num_samples, velocity);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    cpu_combine_ms = elapsed_ms(&t0, &t1);

    double total_heterogeneous_ms = cpu_visible_ms + (double)gpu_halo_ms + cpu_combine_ms;

    printf("Heterogeneous timings:\n");
    printf("  CPU visible-mass phase     : %.3f ms\n", cpu_visible_ms);
    printf("  GPU halo-mass phase        : %.3f ms\n", gpu_halo_ms);
    printf("  CPU combine phase          : %.3f ms\n", cpu_combine_ms);
    printf("  Total heterogeneous runtime: %.3f ms\n\n", total_heterogeneous_ms);

    /* Correctness: compare GPU halo against CPU reference */
    double *halo_cpu_ref = (double *)malloc(num_samples * sizeof(double));
    if (halo_cpu_ref) {
        compute_halo_mass_cpu(&params, radii, num_samples, halo_cpu_ref);
        double max_abs = 0.0, max_rel = 0.0;
        compare_halo_mass(halo_cpu_ref, halo_mass, num_samples, &max_abs, &max_rel);
        printf("GPU halo vs CPU reference (max |GPU-CPU| over samples):\n");
        printf("  halo mass: max_abs = %.6e Msun, max_rel = %.6e\n\n",
               max_abs, max_rel);
        free(halo_cpu_ref);
    }

    if (out_csv) {
        FILE *f = fopen(out_csv, "w");
        if (f) {
            fprintf(f, "r_kpc,velocity_kms\n");
            for (size_t i = 0; i < num_samples; ++i) {
                fprintf(f, "%.6e,%.6e\n", radii[i], velocity[i]);
            }
            fclose(f);
            printf("Wrote %zu points to %s\n", num_samples, out_csv);
        } else {
            fprintf(stderr, "Could not open %s for writing.\n", out_csv);
        }
    }

    free(radii);
    free(visible_mass);
    free(halo_mass);
    free(velocity);

    return EXIT_SUCCESS;
}
