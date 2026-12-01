"""Habanero compatibility check: CUDA 12.9 user-space stack on the CUDA 12.4 driver.

    CUDA_VISIBLE_DEVICES=0 python scripts/gpu_check.py
"""
import time

import torch

print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize(); t = time.time()
for _ in range(20):
    y = x @ x
torch.cuda.synchronize()
print(f"bf16 matmul ok: {20 * 2 * 4096**3 / (time.time() - t) / 1e12:.0f} TFLOP/s")

import triton
import triton.language as tl


@triton.jit
def add(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    tl.store(out_ptr + i, tl.load(x_ptr + i, mask=m) + tl.load(y_ptr + i, mask=m), mask=m)


a = torch.randn(10000, device="cuda"); b = torch.randn(10000, device="cuda"); o = torch.empty_like(a)
add[(10,)](a, b, o, 10000, BLOCK=1024)
print("triton kernel ok:", torch.allclose(o, a + b))



def check_vllm():
    from vllm import LLM, SamplingParams


    llm = LLM("Qwen/Qwen2.5-0.5B", max_model_len=2048, gpu_memory_utilization=0.3, seed=0)
    t = time.time()
    out = llm.generate(["The capital of France is"] * 64, SamplingParams(max_tokens=128, temperature=1.0, top_k=40, top_p=0.95))
    toks = sum(len(o.outputs[0].token_ids) for o in out)
    print(f"vllm ok: {toks / (time.time() - t):.0f} tok/s | sample: {out[0].outputs[0].text[:80]!r}")


if __name__ == "__main__":  # vLLM spawns workers; the guard keeps them from re-running this file
    check_vllm()
