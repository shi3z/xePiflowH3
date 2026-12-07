import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'custom_nodes'))
import sys, time, torch
import comfy_kitchen.backends.eager.quantization as eq
from int8fast import int8_linear_fast
torch.manual_seed(0); dev = 'xpu'
M = 15488
def t(f, n=10):
    f(); torch.xpu.synchronize(); a = time.time()
    for _ in range(n): f()
    torch.xpu.synchronize(); return (time.time() - a) / n * 1e3
for (N, K) in [(21504, 5376), (5376, 7168), (28672, 5376), (5376, 14336)]:
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    w = torch.randint(-127, 127, (N, K), device=dev, dtype=torch.int8); ws = torch.rand(N, device=dev) * 1e-3 + 1e-4
    wb = (w.float() * ws[:, None]).bfloat16()
    fl = 2 * M * N * K / 1e9
    tb = t(lambda: torch.nn.functional.linear(x, wb))
    te = t(lambda: eq.int8_linear(x, w, ws, None, torch.bfloat16, True, 256))
    tf = t(lambda: int8_linear_fast(x, w, ws, None, torch.bfloat16, True, 256))
    a = eq.int8_linear(x, w, ws, None, torch.bfloat16, True, 256).float(); b = int8_linear_fast(x, w, ws, None, torch.bfloat16, True, 256).float()
    rel = ((a - b).norm() / a.norm()).item()
    print(f"N={N} K={K} bf16 {tb:.1f}ms ({fl/tb:.0f}TF) | eager-int8 {te:.1f}ms | fused {tf:.1f}ms ({fl/tf:.0f}TOPS) relerr vs eager {rel:.2e}")
