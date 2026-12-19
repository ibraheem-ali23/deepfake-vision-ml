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

With `data.split.group_regex: "^(.+?)__"` the split in `extract_frames.py` is made per group: every video of a
Celeb-DF target identity (its real clips and the fakes made from them), or a DFDC original and its fakes, stays
in one split. `raw/prepare_manifest.json` records the source of every linked video.

**What the group split does not cover.** A fake also contains a second person: the face that was swapped in
(`id16` in `id0_id16_0000`). That person can belong to a different group, so the same face can appear in a
training fake and in a test video. In the Kaggle Celeb-DF run, 40 of the 59 identities occur in more than one
split, and 64 of the 89 test videos involve an identity that also occurs in training. The split is therefore
leakage-free per video and per target identity, not per face. A split per face would have to keep connected
identities (target and swapped-in) together, but in this sample the 59 identities form only 8 connected
groups and the largest holds 307 of the 496 Celeb-DF videos, so a 70/15/15 split per face is not possible.
