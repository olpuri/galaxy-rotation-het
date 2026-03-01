CC := gcc
NVCC := nvcc

CFLAGS := -O2 -std=c11 -Wall -Wextra -pedantic -Iinclude
NVCCFLAGS := -O2 -std=c++14 -Xcompiler "-Wall -Wextra" -Iinclude

CPU_SRC := src/main.c src/cpu_model.c
CPU_STUB_SRC := src/gpu_stub.c
CPU_OBJ := $(CPU_SRC:.c=.o)
GPU_SRC := src/gpu_model.cu
GPU_OBJ := $(GPU_SRC:.cu=.o)

.PHONY: all cpu gpu clean

all: galaxy_sim

# CPU-only objects (main + physics) built with a standard C compiler.
$(CPU_OBJ): %.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

# GPU kernel translation unit compiled with NVCC.
$(GPU_OBJ): %.o: %.cu
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# Heterogeneous CPU+GPU binary: CPU visible mass, GPU halo mass, CPU combines.
galaxy_sim: $(CPU_OBJ) $(GPU_OBJ)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ -lm

# Convenience target to build a CPU-only binary without any CUDA dependency.
cpu:
	$(CC) $(CFLAGS) $(CPU_SRC) $(CPU_STUB_SRC) -o galaxy_cpu -lm

gpu: galaxy_sim

clean:
	rm -f $(CPU_OBJ) $(GPU_OBJ) galaxy_sim galaxy_cpu

