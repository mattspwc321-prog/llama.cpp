# Volta MoE MMQ dispatch fix — Qwen3.8-Flash-Next on 9x CMP 100-210

## Defect

`ggml_cuda_should_use_mmq()` (ggml/src/ggml-cuda/mmq.cu) collapses on Volta to
`ne11 < MMQ_DP4A_MAX_BATCH_SIZE` (=64, mmq.cuh:8), where for `MUL_MAT_ID` the
caller (ggml-cuda.cu:1933) passes `ne12` = tokens per ubatch.

Volta is the only NVIDIA architecture that reaches that line for MoE:
  - `turing_mma_available(700)` = false  (common.cuh:348, needs highest_compiled_arch >= 750)
      -> misses the early `return true`
  - `highest_compiled_arch(700)=700 >= GGML_CUDA_CC_DP4A(610)`
      -> skips the pre-DP4A branch that returns true for n_experts > 0
  - `fp16_mma_hardware_available(700)` = true  (common.cuh:317, cc >= GGML_CUDA_CC_VOLTA=700)
      -> falls through to the terminal predicate

With the default `-ub 512`, `512 < 64` is false, MMQ is declined, MMF also declines
(src0 quantized), and every MoE matmul lands on the fallback at ggml-cuda.cu:1945.
That path does `cudaMemcpyAsync` + `cudaStreamSynchronize`, sorts on the host over
n_experts * n_tokens, then calls `ggml_cuda_mul_mat` once per NON-EMPTY expert.
At 512 tokens x 10 used over 512 experts nearly every expert is non-empty:
~512 launches per MUL_MAT_ID x 3 matrices x 48 layers
  ~= 73,700 kernel launches and 288 stream syncs per ubatch.

The predicate is correct for dense mul_mat (declining MMQ there lands on fast cuBLAS
FP16, which Volta's tensor cores do win). It is wrong for MUL_MAT_ID, where the
alternative is sort-and-sync. The AMD branches immediately below already special-case
high expert counts for exactly this reason.

## Fix

Return true for `n_experts > 0` in the NVIDIA branch. Chosen over building with
`GGML_CUDA_FORCE_MMQ=ON`, which would also displace cuBLAS on the dense Q8_0 GEMMs
(attn_qkv, LM head) where Volta genuinely wins.

## Measurement

Hardware : 9x NVIDIA CMP 100-210 (GV100, sm_70, 16145 MiB each, 144 GiB total)
           all cards PCIe Gen1 x1 (gen.max=1, width.max=1)
Model    : Qwen3.8-Flash-Next UD-Q4_K_XL, arch qwen4exp, 4 shards, 103.7 GiB
Upstream : d7bd3bfcad3e29c7e49fd26f38c79ee3e9a3fd6b
Build    : CMAKE_BUILD_TYPE=Release, -O3 -DNDEBUG, CUDA 12.6,
           CMAKE_CUDA_ARCHITECTURES=70, GGML_CUDA_NCCL=ON,
           -DGGML_SCHED_MAX_COPIES=4
Server   : -c 8192 -ngl 999 --split-mode layer -fa on -np 1
Method   : identical prompts, identical config, temperature 0, cache_prompt off.
           Only ggml/src/ggml-cuda/mmq.cu differs. Full server restart between arms
           (model load ~9-10 min each).

| test              | STOCK  | PATCHED | delta   |
|-------------------|--------|---------|---------|
| PP512  (581 tok)  |  60.33 |   76.13 | +26.2%  |
| PP4K   (4085 tok) |  90.85 |  133.97 | +47.5%  |
| PP8K   (7685 tok) |  91.37 |  136.71 | +49.6%  |
| TG prose (300 gen)|  24.29 |   24.77 |  +2.0%  |
| TG code  (300 gen)|  24.84 |   24.83 |   0.0%  |
| TTFT @ 8K         | 84.11s |  56.21s | -33.2%  |

Prefill only, as expected: at decode ne2=1 the MMVQ path is already taken
(mmvq.cu:256-266 special-cases cc == GGML_CUDA_CC_VOLTA) and CUDA graphs stay armed
(`graphs reused = 922` observed in the stock server log).

Correctness spot-check on the patched build: coherent, correct output
("First five prime numbers: 2, 3, 5, 7, 11 ... Since 1 has only one positive divisor,
it is not prime."). Byte-identical output vs stock was NOT required.

## Rebuilding on the rig (no cmake; nvcc is at ~/cuda/bin/nvcc)

    cd ~/llama-next/build-nccl/ggml/src/ggml-cuda
    ~/cuda/bin/nvcc -forward-unknown-to-host-compiler \
      -DGGML_BACKEND_BUILD -DGGML_BACKEND_SHARED -DGGML_CUDA_PEER_MAX_BATCH_SIZE=128 \
      -DGGML_CUDA_USE_GRAPHS -DGGML_SCHED_MAX_COPIES=4 -DGGML_SHARED -DGGML_USE_NCCL \
      -D_GNU_SOURCE -D_XOPEN_SOURCE=600 -Dggml_cuda_EXPORTS \
      --options-file CMakeFiles/ggml-cuda.dir/includes_CUDA.rsp \
      -O3 -DNDEBUG -std=c++17 "--generate-code=arch=compute_70,code=[compute_70,sm_70]" \
      -Xcompiler=-fPIC -use_fast_math -extended-lambda \
      -c ~/llama-next/ggml/src/ggml-cuda/mmq.cu -o CMakeFiles/ggml-cuda.dir/mmq.cu.o

    /usr/bin/g++ -fPIC -shared -Wl,-soname,libggml-cuda.so.0 \
      -o ../../../bin/libggml-cuda.so.0.22.0 \
      @CMakeFiles/ggml-cuda.dir/objects1.rsp @CMakeFiles/ggml-cuda.dir/linkLibs.rsp \
      -L"$HOME/cuda/targets/x86_64-linux/lib/stubs" -L"$HOME/cuda/targets/x86_64-linux/lib" \
      -Wl,-rpath,$HOME/cuda/targets/x86_64-linux/lib -Wl,-rpath,'$ORIGIN'

The -Wl,-rpath flags are required: cmake's link.txt omits them and the stock .so
relies on LD_LIBRARY_PATH being set by the launcher.

## Rollback

Stock library preserved on the rig at /tmp/libggml-cuda.so.0.22.0.orig
Patched library preserved at            /tmp/libggml-cuda.PATCHED.so
Restore stock: cp /tmp/libggml-cuda.so.0.22.0.orig \
                  ~/llama-next/build-nccl/bin/libggml-cuda.so.0.22.0  and restart.

## Not fixed by this change

Decode remains 24.8 tok/s. Active weight traffic is 6.33 GB/token; at 40.6 ms/token
that is 156 GB/s = 17.9% of ONE card's ~870 GB/s roofline, so a perfect serial
layer-walk would already give ~137 tok/s. Decode looks launch-bound: ~4800 graph
nodes at 8.5 us/node is close to non-graph CUDA launch latency, while the memory
work per node is only ~1.5 us. Leading untested candidate: qwen4exp's
hyper-connection blocks (build_hc_mix / build_hc_combine in src/models/qwen4exp.cpp)
emit ~40 launches per layer = ~1920 per token for 688 MB, and the fused
GGML_OP_DSV4_HC_* ops exist in-tree but are used only by deepseek4 and kimi-k3.
