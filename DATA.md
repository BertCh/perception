# Data

## Argoverse 2 Sensor

The demo replays one log of the [Argoverse 2 Sensor dataset](https://www.argoverse.org/av2.html):
`02678d04-cc9f-3148-9f95-1ba66347dff9` from the validation split, recorded in Pittsburgh.

> Wilson et al., "Argoverse 2: Next Generation Datasets for Self-Driving Perception and
> Forecasting", NeurIPS Datasets and Benchmarks 2021.

Argoverse 2 is licensed **CC BY-NC-SA 4.0**. That means non-commercial use, attribution, and the
same licence on anything derived from the data. Nothing from the dataset is in this repository:
`public/data` is gitignored. Do not commit the mirror or publish a build that contains it outside
those terms. The GitHub Pages deployment (below) is a non-commercial demo and shows the dataset's
attribution and licence in the app.

### Fetching the mirror

```sh
npm run fetch-data
```

This copies a slice of the log from the dataset's public S3 bucket into `public/data/av2/<log>/`.
The default is the first 8 seconds: 81 LiDAR sweeps at 10 Hz and, for each sweep, the nearest frame
of each of the seven ring cameras, about 330 MB. Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--log <uuid>` | the log above | Log to mirror |
| `--split <name>` | `val` | Dataset split the log is in |
| `--start <seconds>` | `0` | Start of the slice |
| `--seconds <seconds>` | `8` | Length of the slice |
| `--stereo` | off | Also mirror the two front stereo cameras |
| `--out <directory>` | `public/data/av2` | Destination |

A different log is opened with `?log=<uuid>` in the page URL once it has been mirrored.

### What the demo reads

| File | Used for |
| --- | --- |
| `sensors/lidar/*.feather` | LiDAR sweeps, in the ego frame |
| `sensors/cameras/ring_*/*.jpg` | Ring camera frames |
| `calibration/intrinsics.feather`, `egovehicle_SE3_sensor.feather` | Camera models and mounting |
| `city_SE3_egovehicle.feather` | Ego poses: motion compensation, and the reference for odometry and routes |
| `annotations.feather` | 3D boxes and track ids: the reference for obstacles and objects |
| `map/log_map_archive_*.json` | Lane boundaries, crosswalks and drivable areas |

The feather files are LZ4-compressed Arrow IPC. Decompressing LZ4 in JavaScript costs about 90 ms
per LiDAR sweep on the browser's main thread, so `fetch-data` also writes an uncompressed Arrow IPC
copy (`.arrow`, about 15% larger) beside each table and sets `tableExtension` in the manifest; the
log reader then parses the copies with `apache-arrow` in under a millisecond. For a mirror fetched
before this step, run `npm run convert-data`. Without the copies the reader falls back to the
feather files through the loaders.gl `ArrowLoader`.

## Hosted spatiotemporal tiles

The "Whole-log LiDAR map" layer is read from the spatiotemporal tile bundle of the same log at
`https://tiles.poopdeck.gl/data/argoverse-02678d04/` with `@poopdeck.gl/core`. It is derived from
the same Argoverse 2 log and carries the same licence. Set `VITE_STT_BASE_URL` to read bundles
from another root. The demo runs without it: if the bundle cannot be reached the layer is absent.

The tiles are in longitude and latitude with each return's height above its own sweep's ego
origin. The demo converts them back to the city frame (UTM) and anchors heights with the ego pose
at the return's time. The tile build dropped pitch and roll, so distant returns can sit a few
decimetres off.

## Model weights

The two learned sources read converted weights from `public/data/models/` (gitignored, like the
log). Only small, permissively licensed checkpoints are used. If a folder is missing, its source
is disabled in the app and its tests are skipped.

| Folder | Model | Licence | Checkpoint |
| --- | --- | --- | --- |
| `moge-2-vits/` | MoGe-2 ViT-S with the normal head (Microsoft), run through the toolkit's `GPUImageGeometryEstimate` | MIT | [Ruicheng/moge-2-vits-normal](https://huggingface.co/Ruicheng/moge-2-vits-normal) `model.pt`, SHA-256 `79a16621…e1dc` |
| `promptda-vits/` | Prompt Depth Anything ViT-S | Apache-2.0 | [depth-anything/prompt-depth-anything-vits](https://huggingface.co/depth-anything/prompt-depth-anything-vits) `model.ckpt`, SHA-256 `51b99fef…af99` |

Download each checkpoint into `public/data/models/raw/`, then pack it into float32 shards with a
layout file. Both converters check the checkpoint's hash first, and the app checks every shard's
hash when it loads them:

```sh
# MoGe-2, with the toolkit's extractor (standard library only)
python3 -I ../luma-contributors/modules/analysis/test/gpu-raster/image-geometry/extract-moge-weights.py \
  public/data/models/raw/moge-2-vits-normal.pt public/data/models/moge-2-vits
# Prompt Depth Anything (needs torch)
python3 scripts/convert-promptda.py
```

Model weights carry their own licences, separate from the data's. Do not commit them or publish
them in a build without their licence and attribution.

## GitHub Pages

`.github/workflows/pages.yml` builds and deploys the demo, with its data, on every push to `main`.
Nothing from the dataset or the weights goes into git:

- It downloads the toolkit build, `pages-toolkit.tgz`, from the `pages-toolkit-v1` release of this
  repository and unpacks it where the `file:` dependency points. To deploy against a newer
  toolkit, run `npm pack` in `../luma-contributors/modules/analysis` after building, publish the
  tarball (renamed `pages-toolkit.tgz`) as a new release, and change `PAGES_TOOLKIT`.
- It runs `npm run fetch-data`, which mirrors the log slice from the Argoverse S3 bucket, and
  caches the mirror between runs.
- It downloads `pages-models.tar` from the `pages-models-v1` release of this repository: the
  converted `moge-2-vits/` and `promptda-vits/` shards with a `NOTICE.md` giving each model's
  source and licence. To update the weights, pack a new archive from `public/data/models`
  (`tar -cf pages-models.tar NOTICE.md moge-2-vits promptda-vits`), publish it as a new release,
  and change `PAGES_MODELS`.
- It builds with `PAGES_BASE=/<repo>/`, then `scripts/prepare-pages.mjs` drops the files the app
  never reads (raw checkpoints, unused models, Feather tables that have Arrow copies) and fails
  the build if a file is over 100 MB or the site is over 1 GB. The site is about 570 MB.
