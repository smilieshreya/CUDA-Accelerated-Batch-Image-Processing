NVCC ?= nvcc
NVCCFLAGS ?= -O2 -std=c++17
batch_image: main.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@
.PHONY: clean
clean:
	rm -f batch_image
