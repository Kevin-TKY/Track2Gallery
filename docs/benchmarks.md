# Performance measurements

These local measurements cover two different pipeline revisions. The device test used real models. The memory test used synthetic inputs and model substitutes. Neither measured identity accuracy.

## Device timing with real models (Task 06)

An Apple Silicon Mac running PyTorch 2.16.0 processed a 180-second clip with 902 frames, 12 Re-ID inputs and 480 exported crops across two inferred identities. The benchmark used float32, a Re-ID batch size of 32 and disabled caches. The timer excluded model loading and three warm-up iterations. Device order rotated across three rounds.

| YOLOv5 | Re-ID | Median elapsed time |
| --- | --- | --- |
| CPU | CPU | 124.07 s |
| MPS | CPU | 28.98 s |
| CPU | MPS | 122.19 s |
| MPS | MPS | 27.92 s |

Running both models on MPS was **4.44× faster** than CPU on this clip. Moving YOLOv5 alone accounted for most of the reduction. CPU and full MPS agreed on all 602 detection decisions and identity memberships. The largest box coordinate difference was 0.00027 pixels. All 480 exported images had identical decoded pixels.

These timings predate the second video pass introduced in Task 07. To measure the current pipeline on an MPS-capable Mac, [configure local models](models.md), choose a fresh output directory and run the [device benchmark](../scripts/benchmark_devices.py) from the repository root.

```bash
uv run --locked --group models python scripts/benchmark_devices.py \
  --source data/sample.mp4 --config configs/models.local.json \
  --output-root outputs/device-check --rounds 3 --warmup 3 --reid-batch-size 32
```

The script writes `benchmark.json` and `benchmark.csv` under the selected output directory. The original video and raw reports remain private.

## Peak memory with synthetic inputs (Task 07)

Two separate Linux processes ran the same synthetic 180-frame, 1280 × 720 video with a stub detector and encoder. Both used a batch size of 4, association threshold of 0.5 and disabled caches.

| Pipeline | Observed peak resident memory |
| --- | --- |
| Before the change (`dfc4144`) | ~564 MiB |
| Two-pass pipeline (Task 07) | ~104 MiB |

Each process called the detector 180 times and grouped seven tracklets into two identities. All 312 JPEGs and four metadata files were byte-identical across runs.

This was one observation per revision. The [two-pass design](architecture.md) trades extra decoding for lower frame storage. Memory use with loaded models and MPS timing after this change remain unmeasured here.
