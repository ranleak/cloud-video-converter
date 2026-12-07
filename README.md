# cloud-video-converter

An ultra-fast video conversion API on [Modal](https://modal.com), built for
**high-bitrate sources** and running on **L40S GPUs** — NVDEC decode, CUDA-side
filtering, and NVENC encode, all without a frame ever reaching system memory.
You get a **user-selectable AV1 or H.264 MP4** back, converted at many times
realtime.

The thing it is designed for: a 4K Dolby Vision remux with TrueHD Atmos, a
300 Mbps camera master, or a VP9 webm that a phone refused to play — in, and a
portable MP4 that plays anywhere, out.

```
              ┌────────────── Modal ───────────────┐
 client ─HTTP▶│ FastAPI (CPU, ~$0 idle)            │
              │   POST /v1/convert ─────────────┐  │
              │   GET  /v1/jobs/{id}            │  │
              │   GET  /v1/jobs/{id}/file ◀─────┘  │
              └───────────┬────────────▲───────────┘
                          │ spawn      │ state
                  ┌───────▼────┐  ┌────┴───────────┐
                  │ L40S pool  │  │ modal.Dict     │
                  │ NVDEC→CUDA │  │ job records    │
                  │ →NVENC     │  └────────────────┘
                  └───────┬────┘
                          │ MP4
                  ┌───────▼────────┐
                  │ modal.Volume   │  /io/in/*, /io/out/*
                  └────────────────┘
```

## Why it is fast

| Stage | What runs | Why it matters |
|---|---|---|
| Decode | `-hwaccel cuda -hwaccel_output_format cuda` | HEVC/H.264/AV1 decoded on NVDEC, frames stay in VRAM |
| Scale | `scale_cuda` | 4K→1080p on the GPU, not 8 slow CPU threads |
| Deinterlace | `bwdif_cuda` | 1080i broadcast sources output progressive, on-device |
| HDR→SDR | `hwupload,libplacebo=…bt.2390` | tonemapping on the GPU via Vulkan, ~10× faster than `zscale` |
| Encode | `av1_nvenc` / `h264_nvenc` | the L40S has **3 NVENC engines**; AV1 jobs use `-split_encode_mode forced` so one session drives all three |
| Parallelism | segment-per-GPU + concat | multi-GPU containers split the timeline and join losslessly |

An L40S has three NVENC engines and three NVDEC engines and no session limit,
so a single container saturates the card. On the CPU-only fallback path
(`libsvtav1` / `libx264`) the same pipeline still produces correct output — just
~10× slower — which is why the API never fails a job for lack of a GPU.

## What it accepts

* **HEVC** — HDR10 (PQ), HLG, 8/10/12-bit, interlaced, 4K/8K
* **Dolby Vision** — profile 5, 7, 8.x (profile 7/8 keep their HDR10 base layer)
* **H.264** — including 100+ Mbps camera/Blu-ray masters and 1080i
* **VP9 / AV1 / MPEG-2 / VC-1 / ProRes / …** — anything your FFmpeg build decodes
* **Audio** — AAC, AC-3, E-AC-3, TrueHD/Atmos, DTS-HD, DTS:X, FLAC, Opus,
  MP3, 5.1/7.1, spatial/Atmos tracks
* **Subtitles** — converted to `mov_text` and carried into the MP4

## What it outputs

* a **standards-compliant MP4** with `+faststart` (moov atom first, so it starts
  playing before it finishes downloading)
* **AV1** (`av1_nvenc`, Profile Main 10-bit capable) or **H.264**
  (`h264_nvenc`, High profile)
* audio re-muxed to MP4-legal codecs (TrueHD/DTS fold to E-AC-3 with the
  channel layout preserved where MP4 allows it)
* correct colour metadata, so players do not wash the picture out

### HDR policy (default `hdr=auto`)

| Source | AV1 output | H.264 output |
|---|---|---|
| HDR10 (PQ), non-DV | passthrough, 10-bit, BT.2020/PQ tags | **tonemapped to SDR** (H.264 is the "plays everywhere" choice) |
| Dolby Vision P7/P8 (HDR10 base) | passthrough | tonemapped to SDR |
| Dolby Vision P5, HLG | tonemapped (GPU libplacebo, CPU `zscale` fallback) | tonemapped |

`hdr=passthrough` and `hdr=tone_map` are always honoured literally. Explicit
HDR passthrough to H.264 switches to **High 10** and warns, because plenty of
hardware decoders (phones, TVs, browsers) cannot play High 10 — use `auto` or
`tone_map` when the file has to play everywhere.

## Quick start

```bash
git clone https://github.com/ranleak/cloud-video-converter
cd cloud-video-converter
uv sync                      # installs the package + dev tools into .venv
uv run modal deploy modal_app.py
```

`modal deploy` prints the app's URL. Open it for the landing document, `/docs`
for the OpenAPI UI, and `/v1/health` to confirm the GPU pool is warm and NVENC
is available:

```bash
curl -s "$URL/v1/health" | python -m json.tool
```

```json
{
  "status": "ok",
  "version": "0.1.0",
  "gpu": "NVIDIA L40S",
  "engine": "nvenc",
  "av1_tier": "gpu",
  "h264_tier": "gpu",
  "ffmpeg": "n8.1.3",
  "max_input_bytes": 21474836480,
  "multi_gpu_enabled": true
}
```

> The first request to a cold pool boots a container (~30–60 s, mostly pulling
> the FFmpeg image layer). Subsequent jobs land on a warm L40S.

## Convert something

Three ways, all hitting the same engine.

### 1. HTTP API (a URL the service can fetch)

```bash
JOB=$(curl -s -X POST "$URL/v1/convert" \
  -H 'content-type: application/json' \
  -d '{"source_url":"https://example.com/movie.mkv","codec":"av1"}' \
  | python -c 'import json,sys; print(json.load(sys.stdin)["job_id"])')

curl -s "$URL/v1/jobs/$JOB" | python -m json.tool        # poll
curl -sL "$URL/v1/jobs/$JOB/file" -o movie.mp4            # download
```

### 2. HTTP API (a file already on the volume)

Upload with the Modal CLI, then reference it by key — no re-download through
the web tier:

```bash
uv run modal volume put vidconv-io ./movie.mkv in/movie.mkv
curl -s -X POST "$URL/v1/convert" -H 'content-type: application/json' \
  -d '{"source_key":"in/movie.mkv","codec":"h264","height":1080}'
```

### 3. One-off from the command line

```bash
uv run modal run modal_app.py --url https://example.com/movie.mkv --codec av1 -o movie.mp4
uv run modal run modal_app.py --key in/movie.mkv --codec av1 --quality 20 -o movie.mp4
```

For a blocking call, `POST /v1/convert/sync?wait_seconds=600` returns the
finished `JobStatus` (or `504` plus an `X-Job-Id` header if the budget runs out —
keep polling `/v1/jobs/{id}`).

## Request reference

| Field | Values | Default | Notes |
|---|---|---|---|
| `codec` | `av1`, `h264` | `av1` | output codec |
| `speed` | `fast`, `balanced`, `quality` | `balanced` | NVENC `p3/hq`, `p5/uhq`, `p7/uhq`; SVT-AV1 `10/8/4`; x264 `veryfast/medium/slow` |
| `quality` | 1–51 | 24 | CRF/CQ. Lower = better. Use 18–20 for archival masters, 26–30 to shrink aggressively |
| `max_bitrate_kbps` | int | none | cap (VBR with a 2-second VBV window) |
| `height` | even int | source | downscale target, e.g. `1080`, `720` |
| `fps` | float | source (≤60) | 120 fps sources are capped to 60 unless asked otherwise |
| `hdr` | `auto`, `passthrough`, `tone_map` | `auto` | see the policy table |
| `deinterlace` | `auto`, `off` | `auto` | `bwdif_cuda` on GPU, `bwdif` on CPU |
| `rotation` | `auto`, `ignore` | `auto` | applies the display matrix (portrait phone videos) |
| `audio` | `copy`, `eac3`, `aac`, `opus` | `copy` | `copy` keeps compatible codecs and folds the rest |
| `audio_bitrate_kbps` | int | 256 | for transcoded audio |
| `channels` | `pass`, `stereo`, `5.1` | `pass` | downmix |
| `max_audio_streams` | int | 4 | keep the first N tracks (multi-language remuxes) |
| `strip_subtitles` | bool | `false` | drop instead of carrying `mov_text` |
| `faststart` | bool | `true` | moov atom first |
| `multi_gpu` | bool | `false` | allow >2 GPUs (longer provisioning, more parallelism) |
| `callback_url` | URL | none | webhook POSTed once with the outcome |

Two example jobs:

```jsonc
// archive a 4K Dolby Vision remux: full 10-bit HDR, near-transparent AV1
{"source_url": "https://example.com/dv.mkv", "codec": "av1",
 "quality": 19, "speed": "quality", "audio": "copy"}

// make a phone-friendly 1080p SDR file from the same source
{"source_key": "in/dv.mkv", "codec": "h264", "height": 1080,
 "hdr": "tone_map", "quality": 26, "audio": "aac", "channels": "stereo"}
```

## Job lifecycle

```
POST /v1/convert ──▶ 202 {job_id}          queued
                        │ probe ─ plan ─ encode ─ join ─ publish
GET  /v1/jobs/{id}   ──▶ running (elapsed)
                     ──▶ succeeded {result: {encoder, bytes, speedup, stages, warnings}}
                     ──▶ failed {error: "ffmpeg said ..."}
GET  /v1/jobs/{id}/source ▶ what was probed (codec, HDR, DV, audio layout …)
GET  /v1/jobs/{id}/file   ▶ the MP4 (409 while running, 410 if expired)
```

The result is self-describing, which makes it usable for benchmarking:

```json
{
  "status": "succeeded",
  "result": {
    "encoder": "av1_nvenc",
    "codec": "av1",
    "output_bytes": 384120442,
    "duration_seconds": 4020.5,
    "speedup": 11.4,
    "wall_seconds": 352.6,
    "engine": "gpu/cuda",
    "stages": [{"name": "probe", "seconds": 0.4}, {"name": "encode", "seconds": 348.1}],
    "warnings": ["source is dense: 0.402 bits/pixel at 3840x2160@24 (80 Mbps); quality<24 preserves more of it"]
  }
}
```

## Deploying and tuning

```bash
uv run modal deploy modal_app.py     # build + deploy
uv run modal serve  modal_app.py     # hot-reload while developing
uv run modal logs   cloud-video-converter
```

Configuration is environment-driven, so a deployment does not need code edits:

| Variable | Default | Purpose |
|---|---|---|
| `VIDCONV_APP_NAME` | `cloud-video-converter` | Modal app name |
| `VIDCONV_GPU` | `L40S` | any NVENC-capable Modal GPU (`L40S`, `A10`, `RTX-PRO-6000`) |
| `VIDCONV_MAX_GPUS` | `2` | GPUs per worker container |
| `VIDCONV_MAX_CONTAINERS` | `32` | worker concurrency ceiling |
| `VIDCONV_JOB_TIMEOUT` | `21600` | per-job wall clock (s) |
| `VIDCONV_MAX_INPUT_BYTES` | `21474836480` | request/download size cap (20 GiB) |
| `VIDCONV_SCALEDOWN` | `900` | idle seconds before a warm L40S is released |
| `VIDCONV_API_KEY` | unset | when set, `Authorization: Bearer …` or `X-API-Key` is required |

Limits enforced by the engine: inputs up to **6 hours** and **20 GiB**, outputs
up to **8 GiB**, 32 concurrent containers by default.

**Cost:** the web tier is CPU-only and scales to zero; GPU time is billed only
while a worker runs. `scaledown_window` is the dial for cost versus latency —
900 s keeps a warm L40S for the next job in a batch.

## Development

Everything is [uv](https://docs.astral.sh/uv/):

```bash
uv sync --all-groups
uv run ruff format .            # format
uv run ruff check . --fix       # lint
uv run mypy                     # strict typing (vidconvert + tests + modal_app)
uv run pytest -q                # unit tests
uv run pytest -q -m integration # + real-ffmpeg runs (needs ffmpeg on PATH)
```

The test suite is built to run anywhere:

* **unit tests** (227) cover probing, capability detection, planning (every
  HDR/DV/audio/geometry branch), argv construction, the HTTP contract, the job
  store, and engine orchestration with a fake process runner — no ffmpeg or GPU
  needed
* **integration tests** (7) run the real engine end-to-end on generated clips
  (H.264, AV1, VP9, downscale, audio transcode, two-segment concat) and
  `skip` when ffmpeg is not installed
* **NVENC and Vulkan** paths are argv-validated against a real FFmpeg build and
  exercised on GPU hardware at deploy time; a container logs its capability
  probe on startup and publishes it to `/v1/health`

Modules are deliberately free of Modal imports where they can be, so the whole
decision surface is testable without a cloud:

```
vidconvert/
  models.py      pydantic request/response/domain models
  probe.py       ffprobe JSON → SourceInfo (HDR, DV, rotation, audio, subs)
  catalog.py     encoder specs + speed/quality ladder per tier
  gpu.py         capability detection (nvidia-smi, encoders, filters, smoke test)
  plan.py        the planner: tier, decode path, filters, HDR, audio, segmentation
  ffmpeg_cmd.py  argv construction (pure, auditable, fully unit tested)
  engine.py      orchestration: probe → plan → encode → join → publish
  storage.py     job store over modal.Dict (memory-dict compatible)
  api.py         FastAPI app + dispatcher
modal_app.py     Modal app: images, volume, Dict, web tier, L40S pool, CLI entry
```

## Notes and caveats

* **Run `uv run pytest` in CI without ffmpeg** to get the fast suite; the
  integration tests skip cleanly.
* **The FFmpeg build is pinned** (BtbN `autobuild-2026-12-06-12-40`, sha256
  checked at image build time) and requires host driver ≥ 610.0. `master-latest`
  tags are rebuilt daily and can move the NVENC SDK beyond what a stale host
  driver supports — the image build refuses to leave a broken binary behind.
* **L40S is the right GPU.** H100/A100/B200 have NVDEC but **no NVENC**, so
  they fall back to CPU encoding. The pool logs, and `/v1/health` reports,
  exactly which path a deployment is on.
* **NVENC level is left to the driver** for now; if two deployments of the same
  job produce wildly different file sizes, pin `-level` explicitly.
* `-split_encode_mode forced` is AV1-only (H.264/HEVC cannot be split across
  NVENC engines); H.264 on multi-GPU containers uses timeline segmentation
  instead.

## License

MIT — see [LICENSE](LICENSE).
