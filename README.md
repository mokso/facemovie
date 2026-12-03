# facemovie

Picasa-style face movies from an [Immich](https://immich.app) photo library: every photo of one person,
aligned so the eyes stay in the same spot, in chronological order, with cross-fade or face-morph transitions.

- Uses Immich's own face recognition to find the person's photos
- Aligns on 5 landmarks (YuNet) and straightens head tilt; skips profiles
- Picks the best N photos per month (sharpness, pose, face size, favorites), from distinct moments
- Local browser review page that saves the selection to an Immich album
- Optional face morphing (MediaPipe face mesh) and a blurred background fill
- Optional vision-LLM filtering through an OpenAI-compatible endpoint (e.g. LiteLLM)

## Demo
Harry Potter through the eight films, with face morphing

https://github.com/user-attachments/assets/a303df01-17d7-4147-a7bd-cb2e75045762


## Setup

Requires Python 3.13 and `ffmpeg` on PATH.

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Create `.env`:

```
IMMICH_BASE_URL=https://immich.example.com
IMMICH_API_KEY=...
# only for --llm
LITELLM_ADDRESS=https://litellm.example.com
LITELLM_API_KEY=...
LITELLM_MODEL=gpt-5.4-mini
```

## Usage

```
# 1. Pick the 5 best photos per month and review them in the browser -> saved as an Immich album
python facemovie.py "Name" --per-month 5 --album "FM Name" --review

# (optional) review the album again to prune it further
python facemovie.py "Name" --album "FM Name" --review

# 2. Render the video from the album
python facemovie.py "Name" --album "FM Name" --morph -o name.mp4
```

Useful options (`--help` lists all): `--after/--before` date range, `--size 1920x1080`, `--hold`, `--fade`,
`--face` face size, `--min-gap` hours between sampled photos, `--no-blur`, `--no-date`, `--llm`.

Downloaded previews, face data and LLM scores are cached in `cache/`, so reruns are fast.

## Tests

```
python test_facemovie.py
```

## License

[MIT](LICENSE). The bundled models in `models/` keep their own licenses:
[YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (MIT)
and the [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) (Apache 2.0).
