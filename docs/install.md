# Install

See [INSTALL.md](../INSTALL.md) for the short path.

MTPLX is Apple-Silicon-first:

- macOS 14.0 or newer
- for an install with pip: native arm64 Python 3.11 to 3.14. pip brings the MLX
  version MTPLX is built on; do not upgrade MLX by itself
- enough unified memory and disk for the selected model/profile, checked by `mtplx doctor`

The app and CLI use your Mac's chip and memory to suggest a model.
On M3, M4 and M5 Macs below 16 GB, the 4B recommendation is
[Qwen 3.5 4B Optimized Speed V2](https://huggingface.co/Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2)
when it fits comfortably. V2 includes vision. On 8 GB Macs, the original
4-bit pack remains the first choice.
An explicit model selection always wins. See the [model guide](../README.md)
for larger Macs.

Ternary Bonsai 2 27B and Flash-Next Optimized Quality need MTPLX 2.12.0 or
later. The app shows the Recommended badge when the Mac has at least 1.5
times a model's peak memory. Before a download, the app and `mtplx pull` ask
for the bytes still to download plus 5 GiB of free disk. Neither rule changes
engine memory limits, context windows or admission checks.

The quantized 27B and 9B flagships (the Qwen 3.8 trio, Optimized-Speed, Optimized-Quality, the legacy Optimized hybrid, and their FP16 siblings, plus the 9B Speed pair) launch on the Turbo profile by default — the same NAX verify-kernel + compiled-verify fast path the macOS app uses; every other model defaults to Sustained (`--profile sustained`). `stable` remains available as the conservative compatibility alias, and Burst is available explicitly as `--profile performance-cold --max` for short-context benchmark runs.

Do not install model weights into the source checkout. Use the MTPLX model cache or a Hugging Face cache.
