# Phase 1 — Data pipeline and auto-labelling

## Outputs (relative to `paths.data_root`)

| Path | Content |
|---|---|
| `splits.json` | seed, ratios, per-split class counts, `splits.{train,val,test}` id lists, `videos.<id>.{split,label,source}` |
| `frames/<split>/<label>/<video_id>/frame_XX.jpg` | N=16 uniformly sampled full frames (long side ≤ `max_frame_side`) |
| `frames/manifest.json` | per video: fps, total frames, sampled indices, timestamps, frame paths |
| `faces/<split>/<label>/<video_id>/frame_XX.jpg` | 224×224 aligned face crops (30 % margin, zero padded, eye-levelled when landmarks exist) |
| `faces/manifest.json` | per video: crop paths, per-frame boxes, box source, score, roll angle, detection rate; global stats |
| `detection_yolo/images/<split>/`, `labels/<split>/`, `data.yaml` | YOLO: `class cx cy w h` (normalised), classes `0 Real_Face`, `1 Fake_Face` |
| `detection_coco/images/<split>/`, `annotations/instances_<split>.json` | COCO: `bbox=[x,y,w,h]` pixels, `category_id = class + 1` |

Detection images are hard links to the frames (no extra disk space on NTFS); set
`face_detection.link_mode: copy` if the data folder is on a filesystem without hard links.

## Sampling

Frame `k` of `N` is taken at `floor((k + 0.5) · T / N)`, the centre of the k-th of N
equal segments, so the clip is covered evenly and the first/last frames (often
fades or cuts) are avoided. Containers with broken frame counts are handled by
counting frames during decoding and reading sequentially.

## Box labels

The class of each box is the label of its video (a face in a fake video is
`Fake_Face`). Each box records how it was obtained:

* `detected` — found by the face detector in that frame;
* `interpolated` — detector missed it; linearly interpolated between neighbouring detections;
* `fallback` — no detection anywhere in the video; centred prior box.

`face_detection.export_interpolated_boxes` / `export_fallback_boxes` decide which
sources go into the YOLO/COCO datasets. Frames whose box is not exported are left
out of the detection datasets entirely (an unlabelled face would otherwise be taught
as background). Face crops are always produced for all N frames.

Caveat for real datasets: some "fake" videos contain additional unmanipulated people.
Only the primary (most consistent, largest) face is labelled.

## Face detector backends

`yunet` (OpenCV zoo ONNX, landmarks) → `ssd` (ResNet-10 Caffe) → `haar` (bundled).
`python -m src.data.face_detector --list` shows which are available;
`--download` fetches YuNet + SSD into `models/weights/face_detector/`.

## Public datasets: Celeb-DF v2 and DFDC

`src/data/prepare_dataset.py` links a balanced, seeded sample of a public dataset into `raw/real` and `raw/fake`
(symlinks, hardlinks or copies) and names each file `<group>__<stem>`:

| Dataset | Real / fake folders | Group (kept in one split) |
|---|---|---|
| Celeb-DF v2 | `Celeb-real/`, `YouTube-real/` / `Celeb-synthesis/` | target identity (`id0_0000`, `id0_id16_0000` -> `id0`) |
| DFDC | labels from every `metadata.json` | the original real video of each fake |
| folders | `<src>/real`, `<src>/fake` | each video on its own |

```powershell
python -m src.data.prepare_dataset --dataset celebdf --src D:\datasets\Celeb-DF-v2 --max-per-class 300 --mode copy
```

With `data.split.group_regex: "^(.+?)__"` the split in `extract_frames.py` is made per group, so no identity or
source video appears in two splits. `raw/prepare_manifest.json` records the source of every linked video.
