# Heterogeneous Galaxy Rotation Curve Simulation

C + CUDA application that computes galaxy rotation curves using explicit CPU–GPU task partitioning.

- **CPU**: visible (baryonic) mass
- **GPU**: dark matter halo mass
- **CPU**: combines masses and computes circular velocity

## Build

```bash
make          # GPU build (requires CUDA)
make cpu      # CPU-only (uses stub when no GPU)
```

## Run

```bash
./galaxy_sim [num_samples] [radius_kpc] [visible_mass_Msun] [halo_density]
```

Defaults: `200000 30 5e10 0.015`

Optional CSV output for plotting:
```bash
./galaxy_sim 200000 30 5e10 0.015 curve.csv
python3 plot_curve.py curve.csv
```

## Heterogeneous Task Partitioning

- **Visible mass on CPU**: control flow and parameter handling; avoids transfer overhead for a small workload.
- **Halo mass on GPU**: embarrassingly parallel over radii; offloaded for throughput at large N.
- **Data flow**: CPU → radii to GPU → halo masses back → CPU combines and computes velocity.

## Output

Reports per-phase timings (CPU visible, GPU halo, CPU combine), total runtime, and GPU vs CPU halo validation.

## Requirements

- C11 compiler (gcc/clang)
- CUDA Toolkit and NVIDIA GPU for full build
