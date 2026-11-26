# Patches for Hyperflare 0.3 (split core + recipes)

v3 (`PROFILE=hyperflare-0.3-dflash2`, the default) pins:

- `NVIDIA/hyperflare-inference` at `1e78f080f975da127db998ee4bb428714b438243`
- `local-inference-lab/hyperflare-recipes` at `39c157a419af4fa187a9eecc29be8b9ebe78e519` (which pins FlashInfer `0d48af53`, fixing SM121 FP32 HyperConnection RMSNorm `#138` and adding BF16 TC-GEMV `split_k=5,10` `#136`, DFlash2 `#18`, and fused QSA `#21`)
- Target checkpoint `nvidia/Qwen3.8-Flash-Next-FP4-Local@b9ce18a6` (strictly lossless target verification)
- Drafter `incoai/Qwen3.8-Flash-Next-DFlash2@a22a1744`

| Patch | Applies to | Purpose |
|---|---|---|
| [`core-prefill-priority.patch`](core-prefill-priority.patch) | `hyperflare-inference` | Adds `FLARE_PREFILL_PRIORITY` (default `16` in `config.sh`), prioritizing new prompt turns ahead of decode steps (+10 tok/s / -13 s at 8 agents vs priority `1`). |
| [`core-cold-checkpoint-prior.patch`](core-cold-checkpoint-prior.patch) | `hyperflare-inference` | Opt-in `FLARE_COLD_CHECKPOINT_PRIOR=1` in `helios/src/scheduler/checkpoints.rs`: linearly estimates unmeasured prefill capacities and uses a 0.5 ms snapshot prior so freshly started engines capture shared system-prompt checkpoints immediately (0% -> 77% first-turn cache, 3x lower cold p90 TTFT). |
| [`core-spec-width-by-batch.patch`](core-spec-width-by-batch.patch) | `hyperflare-inference` | Opt-in `FLARE_SPEC_WIDTH_BY_BATCH` (default `1:7,2:6,4:5,8:5` = d6 at B=1, d5 at B=2, d4 at B=4..8) with a tight-batch guard in `helios/src/scheduler/rounds.rs` so one server config gets peak single-stream speed (68.7 tok/s) and peak 8-agent speed (97.8–99.1 tok/s) with zero adaptive warmup or padded calibration overhead. |
| [`recipes-topk-range.patch`](recipes-topk-range.patch) | `hyperflare-recipes` | Enables `top_k` in `[1, 20]` for Qwen3.8 so greedy decoding (`top_k=1`) works. |
