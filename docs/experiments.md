# Compare filtering settings

Use one video and the same model files for all runs. Follow the [model setup](models.md) first. The commands below assume a local video at `data/sample.mp4` and run from the repository root.

## Reuse detector predictions

The optional first command caches decoded predictions before non-maximum suppression. The second runs each [preset](../configs/experiments/) in filename order. With an empty cache, `auto` can also populate it during the first run.

```bash
uv run --locked --group models track2gallery cache \
  --source data/sample.mp4 --config configs/models.local.json

uv run --locked --group models track2gallery benchmark \
  --source data/sample.mp4 --config configs/models.local.json \
  --configs configs/experiments --cache-mode auto
```

All three presets set the association threshold to 0.5. Other settings come from the shared configuration unless overridden.

| Preset | Change from baseline | Question |
| --- | --- | --- |
| `exp01_baseline` | None | Which crops and identities survive the shared filters? |
| `exp02_no_merge` | Disable auxiliary duplicate merging | Are duplicate boxes triggering overlap rejections? |
| `exp03_overlap_035` | Set mean coverage threshold to 0.35, keeping the asymmetric rule | Which additional crops pass the overlap filter? |

Open the printed `outputs/benchmarks/<batch_id>/summary.csv`. Compare `rejected_overlap` and `images`, then inspect the same frames in each gallery. More retained images alone cannot establish better identity accuracy.

Changes to post-processing can reuse detector predictions. A different video, detector weights, input size or detector backend changes the detector cache key. Re-ID has a separate cache, so newly selected endpoints may still require inference. Check `yolo_frames_inferred` and `reid_computed` before comparing elapsed times. Use `--cache-mode off` for uncached measurements.

## Replay one run

Each successful run writes its resolved `config.json`, execution details in `metadata.json`, counters in `metrics.json` and crops under `gallery/` in `outputs/<run_id>/`. Set `run_id` to a successful row from the summary.

```bash
run_id='replace-with-run-id'
uv run --locked --group models track2gallery run \
  --source data/sample.mp4 --config "outputs/$run_id/config.json" \
  --cache-mode readonly
```

Replay checks the recorded video and weight hashes and writes a new run directory. The original preset file is unnecessary. Use `readonly` to fail on missing or corrupt cache entries, or `auto` to allow new inference. Keep snapshots, embeddings, caches and footage local.
