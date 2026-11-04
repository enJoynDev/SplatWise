# Results (RTX 4060)
jumpingjacks 40k: baseline PSNR 37.43, gated 37.49
bouncingballs 10k: baseline 35.02, gated 37.07 (gate: 30% closed, std 0.25)
VRAM comparison pending: rerunning baseline under identical logging

## Gate skipping sweep (bouncingballs, 40k, inference only)
baseline: 53.6 FPS, PSNR 41.63
gated no skip: 44.0 FPS, PSNR 41.99
skip<0.01: 43% skipped, 71.7 FPS, PSNR 41.94
skip<0.02: 58% skipped, 90.4 FPS, PSNR 41.65
skip<0.03: 64% skipped, 98.4 FPS, PSNR 41.06
skip<0.05: 69% skipped, 110.7 FPS, PSNR 39.19
Note: single run, FPS approx +/-10%

## Controlled memory test (bouncingballs, 16k iters, torch peak allocated)
baseline: 2320 MiB used (5238 reserved)
gated:    2458 MiB used (5210 reserved)
Conclusion: no VRAM saving; gate adds ~6%. nvidia-smi numbers reflect allocator caching, not model size.

## T-Rex (40k)
baseline PSNR 38.02 SSIM 0.9932 LPIPS 0.0102, 40.4 FPS
gated    PSNR 37.52 SSIM 0.9925 LPIPS 0.0107, 37.9 FPS
gated+skip(0.02): PSNR 37.51, 53.1 FPS (33% skipped)
gate: 41.2% closed, 53.6% open; baseline static check 44.4% (<5% of p95 motion)
