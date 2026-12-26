# Legacy import report

This report records read-only inspection of the sibling legacy project and the
local copies placed under `weights/`. Private footage, visitor crops and
machine-specific absolute paths are omitted. Hash agreement only proves that
the local copy matches the inspected source file.

## Source selection

The legacy tree was found at the default sibling location named in
`START_HERE.md`. `data/legacy/` was empty. No `TRACK2GALLERY_LEGACY` override
was set. Legacy files were not executed or modified.

Ignored local directories were confirmed before copying:

- `data/legacy/`, `weights/` and `outputs/` match `.gitignore`
- `git ls-files -- data/legacy weights outputs` was empty

## Person detector

Login detection is the second call in `_2_0_person_detect.py` `step1()`:

- `_2_0_person_detect.py` lines 333-335: `trash/camera14/` with confidence
  `0.5` and NMS IoU `0.95`
- `_2_0_person_detect.py` lines 84 and 277: default weights `yolov5x.pt`
- `_2_0_person_detect.py` line 281: architecture file `models/yolov5x.yaml`
- `_2_0_person_detect.py` line 98: class filter `0` (person)
- `_2_0_person_detect.py` lines 82 and 118-123: image size 640, letterbox via
  `LoadImages`

The first `step1()` call uses confidence `0.65` and IoU `0.45` for other
cameras. Time-of-day OCR uses `number_1.pt` and `number_2.pt` in
`_1_2_time_detect.py` lines 253-258. Those OCR weights are not the person
detector. `yolov5s.pt` is present in the legacy root but is not the default
weight on the person-detection path.

Vendored YOLOv5 sources carry AGPL-3.0 headers and a v6.0-style `yolov5x.yaml`.
The exact vendored git revision is unverified.

### Detector provenance

| Field | Record |
| --- | --- |
| Acquisition | user-confirmed: original pretrained checkpoint downloaded and retained by the project developer |
| Upstream | [ultralytics/yolov5](https://github.com/ultralytics/yolov5) |
| Verified release | v7.0 asset `yolov5x.pt` |
| Release date | 2022-11-22 |
| SHA-256 match | local file equals the official v7.0 download |
| Upstream reference dataset | COCO, as documented for the standard YOLOv5x pretrained model |
| Current upstream license | AGPL-3.0 |
| Historical license at v7.0 | GPL-3.0; Ultralytics changed YOLOv5 to AGPL-3.0 on 2023-04-14 |
| Local use | authorized |
| Redistribution | pending verification before public release |

The official v7.0 file and the local `weights/detector/yolov5x.pt` are both
174114333 bytes with SHA-256
`9f27a794fa0308e2606f90565164571d6f0a0ba18a3ce2e5e5d323b71c157859`.

### Detector preprocessing observed in source

- Decode with OpenCV (`LoadImages`, BGR) then convert to RGB
  (`utils/dataloaders.py` lines 392-401)
- Letterbox resize with stride padding (`utils/augmentations.py` lines 121-151)
- Scale pixels by `1/255` (`_2_0_person_detect.py` lines 171-173)
- Map boxes back with `scale_boxes` (`_2_0_person_detect.py` line 214)

Legacy login crops also apply venue-specific rules that Track2Gallery does not
copy: 1920x1080 border rejection, area `< 35000`, aspect `< 1.2`, door masks,
and a 10-pixel crop pad (`_2_0_person_detect.py` lines 231-250). Saved login
filenames use `t_c14_x1_x2_y1_y2.jpg` (lines 266-267). The leading `t` is
`_now + plus`, where `_now` is the 1-based loader index and `plus` comes from
`trash/time_set_2.txt` (lines 77-80 and 153). That offset is not a raw
zero-based source frame index.

A second legacy quirk is that detection uses the OpenCV frame while the saved
crop is taken from a MoviePy frame sampled at a hard-coded 5 FPS
(`_2_0_person_detect.py` lines 156-157 and 253). The new pipeline will decode
each source frame once.

## Login Re-ID path

`_2_3_login.py` line 43 calls `reid.generate_result_test.step3()`.

- `reid/generate_result_test.py` line 553: `test('0', 'last', path, 'swin_p0.5_circle_w5_b16_lr0.01_DG')`
- Config file: `reid/model/swin_p0.5_circle_w5_b16_lr0.01_DG/opts.yaml`
- Selected checkpoint: `net_last.pth` because `which_epoch` is `'last'`
- `net_010.pth` is present in the same folder but is not selected by `step3()`

Cross-camera search uses `reid/generate_result.py` and is a separate path
(`_3_0_identity_recognition.py`). Login scoring must not reuse that ranking
code.

### Re-ID provenance

| Field | Record |
| --- | --- |
| Training provenance | user-confirmed, self-trained using Layumi's Person Re-ID framework |
| Upstream | [layumi/Person_reID_baseline_pytorch](https://github.com/layumi/Person_reID_baseline_pytorch) |
| Upstream license | MIT, Copyright (c) 2018 Zhedong Zheng |
| Recovered run name | `swin_p0.5_circle_w5_b16_lr0.01_DG` |
| Recovered config | `opts.yaml` |
| Recovered scripts | `train.py`, `model.py` in the same run folder |
| Recovered curve | `train.jpg`, 60 epochs |
| Training log file | unverified: no separate log was recovered |
| Local use | authorized |
| Redistribution | pending verification before public release |

Recovered `opts.yaml` values:

- `data_dir: ../Market/pytorch`
- `nclasses: 751`
- `DG: true`
- `use_swin: true`
- `circle: true`
- `batchsize: 16`
- `lr: 0.01`
- `weight_decay: 0.0005`
- `total_epoch: 60`
- `warm_epoch: 5`
- `droprate: 0.5`
- `erasing_p: 0.5`
- `linear_num: 512`
- `stride: 2`
- `fp16: false`
- `train_all: false`

`train.py` loads `ImageFolder` from `data_dir/train` and `data_dir/val`, then
sets `nclasses` from the train folder class count. Market-1501 uses 751
training identities, which matches the recovered `nclasses` value. `DG: true`
enables the extra DG-Market loader after the first 10 percent of epochs
(`train.py` lines 177-188 and 347-357). The Market and DG-Market image files
themselves were not recovered, so the dataset assignment is config-supported
rather than file-audited.

Initialization is recorded in `model.py` / `model_grp.py`: `ft_net_swin` builds
`timm.create_model('swin_base_patch4_window7_224', pretrained=True)`. The exact
timm weight revision used on the training machine is unverified.

Optimizer settings recovered from `train.py` lines 547-576: SGD with
Nesterov momentum `0.9`, backbone learning rate `0.1 * lr`, classifier learning
rate `lr`, and `StepLR` with step `total_epoch * 2 // 3` and gamma `0.1`.
Circle loss uses `m=0.25` and `gamma=32` (`train.py` lines 235-236).

### Re-ID preprocessing and score

From `reid/generate_result_test.py`:

- Swin input 224x224 (lines 144-145)
- Resize bicubic, `ToTensor`, ImageNet mean/std (lines 147-151)
- Horizontal flip features are added to the original view (lines 252-261)
- Features are L2-normalized (lines 270-272)
- Score is the dot product of gallery and query features (lines 427-428)
- After L2 normalization this is cosine similarity; higher is more similar
- `_2_3_login.py` line 74 keeps a match only when the score is strictly above
  `0.58`

`_2_2_grouping.py` lines 104-125 stores each tracklet head as query and tail as
gallery. Login therefore compares a new tracklet head with earlier tracklet
tails. After a successful match, `_2_3_login.py` lines 146-150 remove the used
tail from the candidate stock.

Task 02 uses that confirmed direction: higher scores are more similar, the
legacy reference threshold remains `0.58`, and a match requires a score
strictly above the threshold. The new greedy rule scores only the current tail
of each identity, rejects any shared frame, and breaks score ties with the
smaller identity ID. Those tie and ordering rules are specified for
Track2Gallery; they are not claimed as byte-identical to the legacy login
loop.

The loader in `generate_result_test.py` lines 201-203 reads
`./model/<name>/net_last.pth` and calls unrestricted `torch.load`. The files on
disk live under `reid/model/`. That path mismatch is a legacy runtime issue;
Track2Gallery will load from its own `weights/reid/` directory.

Inference constructs `ft_net_swin` without `circle=True`
(`generate_result_test.py` line 320), then replaces `classifier.classifier`
with an empty sequential module (line 352). The expected embedding size is
`linear_num` 512.

## Copied local assets

| Role | Local path | Bytes | SHA-256 | Evidence |
| --- | --- | ---: | --- | --- |
| Person detector original | `weights/detector/yolov5x.pt` | 174114333 | `9f27a794fa0308e2606f90565164571d6f0a0ba18a3ce2e5e5d323b71c157859` | matches official YOLOv5 v7.0 `yolov5x.pt` |
| Person detector converted | `weights/detector/yolov5x.safetensors` | 347425236 | `42d93bb6628b5aa40d06d336197e98478caaffe73cb59c0d579d854dda7c8337` | authorized one-time conversion |
| Detector config | `weights/detector/yolov5x.yaml` | 1469 | `80ccdd8f233f4966047259f2a568428fcc0a83b5013210f0e8e6490d5ad124e8` | `--data` default |
| Re-ID encoder | `weights/reid/net_last.pth` | 350757299 | `9b84cf50d7b7e2ace6e49a6ce3970c0b76f0a519a88e574636e08c84c651f03b` | `step3()` `which_epoch='last'` |
| Re-ID config | `weights/reid/opts.yaml` | 641 | `51b36fe8fc99e95f43a706390c9307bde8af8669f1e8dedc24590af380049ee5` | loaded by `test()` |

Shareable settings are in `configs/models.local.example.json`. Local hash logs
are under ignored `outputs/legacy-audit/`.

Not copied: `yolov5s.pt`, `number_1.pt`, `number_2.pt`, `net_010.pth`, the
vendored YOLOv5 tree, Re-ID training scripts, datasets and visitor images.

## Verification levels

| Level | Status | Notes |
| --- | --- | --- |
| File copy | verified | Size and SHA-256 match the legacy sources |
| Official detector release | verified | Local `yolov5x.pt` matches Ultralytics YOLOv5 v7.0 |
| Model load | verified | Re-ID loads with `weights_only=True`. Converted YOLOv5 safetensors load without pickle. Original `yolov5x.pt` remains refused by the production loader |
| Detector numerical parity | verified | Reconstructed YOLOv5x output matched the unpickled legacy model with max abs diff `0.0` on a 640x640 CPU tensor |
| Synthetic integration | verified | Injected detector and encoder produced 13 CSV rows, 3 tracklets, 2 identities and 8 JPEGs |
| Real video | verified | Authorized local test video: 3743 detections, 1746 rejected, 48 tracklets, 6 identities, 1997 JPEGs. Crops, timestamps and relative paths checked. Processed locally only |
| Legacy decision parity | pending | No legacy reference gallery was recovered for the same video |

## Reproduction notes

1. Place the detector and Re-ID files at the relative paths above.
2. Confirm SHA-256 values before loading.
3. Keep the original `yolov5x.pt` unchanged. Production loading uses
   `weights/detector/yolov5x.safetensors` and does not import the legacy project.
4. The authorized conversion loaded the verified local checkpoint once with
   `torch.load(..., weights_only=False)`, imported legacy YOLOv5 classes only
   for that conversion, selected `ckpt["model"]` because `ema` was absent,
   saved the unfused FP32 `state_dict()` as safetensors, and left the original
   file hash unchanged.
5. Confirm the converted SHA-256
   `42d93bb6628b5aa40d06d336197e98478caaffe73cb59c0d579d854dda7c8337`.
6. Task 03 must run without the legacy project path.

## Intentional differences from the legacy tracker

Track2Gallery Task 01 follows the new specification rather than every legacy
side effect:

- Duplicate order is confidence, then detection ID
- Overlap uses half-open boxes and a single pairwise pass
- Distance `60` does not match; the comparison is strict
- The last valid frame is always processed
- Tracklets shorter than 2 boxes are reported as `too_short`
- Venue masks, 35000-pixel detection area and folder-order dependence are out
  of scope for this task
