# Targets: cpu, cuda, test, check-libs, smoke, clean. ARCH overrides the GPU architecture.
CC      ?= gcc
NVCC    ?= nvcc
CFLAGS  ?= -O3 -march=native
ALL_CFLAGS := $(CFLAGS) -std=gnu11 -Wall -Wextra -Isrc/common
LDLIBS  := -lm
ARCH    ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d .)
ifeq ($(strip $(ARCH)),)
ARCH    := 75
endif
NVFLAGS := -O3 -std=c++17 -arch=sm_$(ARCH) -lineinfo -Isrc/common -Isrc/cuda -Xcompiler -Wall

BUILD   := build
COMMON  := $(patsubst src/common/%.c,$(BUILD)/common/%.o,$(wildcard src/common/*.c))
CPU     := $(patsubst src/cpu/%.c,$(BUILD)/cpu/%.o,$(wildcard src/cpu/*.c))
CPU_LIB := $(filter-out $(BUILD)/cpu/main_cpu.o,$(CPU))
CUDA    := $(patsubst src/cuda/%.cu,$(BUILD)/cuda/%.o,$(wildcard src/cuda/*.cu))
HEADERS := $(wildcard src/*/*.h src/*/*.cuh)

.PHONY: all cpu cuda test check-libs smoke clean
all: cpu

cpu: bin/vs_cpu
cuda: bin/vs_cuda

bin/vs_cpu: $(COMMON) $(CPU)
	@mkdir -p bin
	$(CC) $(ALL_CFLAGS) -o $@ $^ $(LDLIBS)

bin/vs_cuda: $(COMMON) $(CUDA)
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^ $(LDLIBS)

bin/test_common: tests/test_common.c $(COMMON) $(CPU_LIB)
	@mkdir -p bin
	$(CC) $(ALL_CFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/common/%.o: src/common/%.c $(HEADERS)
	@mkdir -p $(@D)
	$(CC) $(ALL_CFLAGS) -c -o $@ $<

$(BUILD)/cpu/%.o: src/cpu/%.c $(HEADERS)
	@mkdir -p $(@D)
	$(CC) $(ALL_CFLAGS) -c -o $@ $<

$(BUILD)/cuda/%.o: src/cuda/%.cu $(HEADERS)
	@mkdir -p $(@D)
	$(NVCC) $(NVFLAGS) -c -o $@ $<

test: bin/test_common bin/vs_cpu check-libs
	bin/test_common
	bin/vs_cpu --impl cpu_seq --n 20000 --d 96 --b 4 --k 16 --iters 1 --warmup 0 --verify-queries 4
	bin/vs_cpu --impl cpu_opt --n 20000 --d 96 --b 4 --k 16 --iters 1 --warmup 0 --verify-queries 4

check-libs:
	scripts/check_no_libs.sh

smoke: bin/vs_cuda
	scripts/smoke_cuda.sh

clean:
	rm -rf $(BUILD) bin
