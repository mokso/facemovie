"""Face movie from Immich photos.

  python facemovie.py "Name" --per-month 4 --album "FM Name" --review   # 1. review in browser -> album
  python facemovie.py "Name" --album "FM Name" --review               #    (again: prune the album further)
  python facemovie.py "Name" --album "FM Name"                        # 2. render video from the album
  python facemovie.py "Name"                                          # or straight from all photos
"""
import argparse, base64, json, os, subprocess, sys
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading, webbrowser
from pathlib import Path

import cv2
import numpy as np
import requests
from dotenv import load_dotenv
from urllib3.util import Retry

HERE = Path(__file__).parent
CACHE = HERE / "cache"
PROMPT = ("Rate each of these {n} face crops 0-10 for use in a face timelapse video: "
          "frontal face, eyes open, sharp, not occluded, not a photo of a photo/screen. "
          'Reply JSON only: {{"scores": [int, ...]}} in the same order.')


# One shared session: connections are reused, otherwise thousands of calls exhaust Windows' ephemeral ports
SESSION = requests.Session()
SESSION.mount("https://", requests.adapters.HTTPAdapter(
    pool_maxsize=16, max_retries=Retry(total=5, backoff_factor=1, status_forcelist=[502, 503, 504])))
SESSION.mount("http://", SESSION.adapters["https://"])


def api(method, path, **kw):
    r = SESSION.request(method, os.environ["IMMICH_BASE_URL"].rstrip("/") + path,
                        headers={"x-api-key": os.environ["IMMICH_API_KEY"]}, timeout=60, **kw)
    r.raise_for_status()
    return r


def cached(name, fetch):
    p = CACHE / name
    if not p.exists():
        p.write_bytes(fetch())
    return p.read_bytes()


def find_person(name):
    people = api("GET", "/api/search/person", params={"name": name}).json()
    exact = [p for p in people if p["name"].lower() == name.lower()]
    if not (exact or people):
        sys.exit(f"Person not found: {name}")
    return (exact or people)[0]["id"]


def person_assets(pid, after=None, before=None):
    q = {"personIds": [pid], "type": "IMAGE", "withExif": True, "size": 250}
    q |= {k: v for k, v in (("takenAfter", after), ("takenBefore", before)) if v}
    page = 1
    while page:
        a = api("POST", "/api/search/metadata", json=q | {"page": page}).json()["assets"]
        yield from a["items"]
        page = int(a["nextPage"]) if a["nextPage"] else None


def face_of(asset_id, pid):
    faces = json.loads(cached(f"{asset_id}.faces.json",
                              lambda: api("GET", "/api/faces", params={"id": asset_id}).content))
    return next((f for f in faces if (f.get("person") or {}).get("id") == pid), None)


def load_image(asset_id):
    data = cached(f"{asset_id}.jpg", lambda: api(
        "GET", f"/api/assets/{asset_id}/thumbnail", params={"size": "preview"}).content)
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def box_px(face, img):
    """Immich's face box scaled to the loaded image's pixels."""
    sx, sy = img.shape[1] / face["imageWidth"], img.shape[0] / face["imageHeight"]
    return (face["boundingBoxX1"] * sx, face["boundingBoxY1"] * sy,
            face["boundingBoxX2"] * sx, face["boundingBoxY2"] * sy)


_yunet = None
# Mean 5-point face template in eye-distance units (calibrated on real photos):
# left eye, right eye, nose tip, left mouth corner, right mouth corner (image left/right)
TEMPLATE = np.float32([(-.5, 0), (.5, 0), (0, .62), (-.43, 1.07), (.43, 1.07)])
WEIGHTS = np.float32([2, 2, 1, 1, 1])  # eyes weigh most, since they are what should stay fixed


def find_landmarks(img, box):
    """5 face landmarks (TEMPLATE order) found with YuNet around Immich's box, plus confidence; or None."""
    global _yunet
    if _yunet is None:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)  # OpenCV 5's harmless setPreferableTarget warning
        _yunet = cv2.FaceDetectorYN.create(str(HERE / "models" / "face_detection_yunet_2023mar.onnx"), "", (320, 320))
    x1, y1, x2, y2 = box
    pad = 0.5 * (x2 - x1)
    ox, oy = int(max(0, x1 - pad)), int(max(0, y1 - pad))
    crop = img[oy:int(y2 + pad), ox:int(x2 + pad)]
    k = min(1.0, 640 / max(crop.shape[:2]))  # downscale large crops for speed
    crop = cv2.resize(crop, None, fx=k, fy=k) if k < 1 else crop
    _yunet.setInputSize((crop.shape[1], crop.shape[0]))
    dets = _yunet.detect(crop)[1]
    if dets is None:
        return None
    cx, cy = ((x1 + x2) / 2 - ox) * k, ((y1 + y2) / 2 - oy) * k
    d = min(dets, key=lambda d: (d[0] + d[2] / 2 - cx) ** 2 + (d[1] + d[3] / 2 - cy) ** 2)  # Immich's person
    p = np.float32(d[4:14]).reshape(5, 2) / k + (ox, oy)
    return np.vstack([p[:2][np.argsort(p[:2, 0])], p[2:3], p[3:][np.argsort(p[3:, 0])]]), float(d[14])


def pick_diverse(ranked, n, gap_hours):
    """ranked: [(id, iso time)] best first. The N best that are at least gap_hours apart;
    if there aren't enough distinct moments, fill with the best remaining."""
    t = {aid: datetime.fromisoformat(iso) for aid, iso in ranked}
    chosen = []
    for aid, _ in ranked:
        if len(chosen) < n and all(abs((t[aid] - t[c]).total_seconds()) >= gap_hours * 3600 for c in chosen):
            chosen.append(aid)
    chosen += [aid for aid, _ in ranked if aid not in chosen][:n - len(chosen)]
    return chosen


def face_stats(img, box):
    """(landmarks, YuNet confidence, sharpness) or None. Sharpness = Laplacian variance of the face at a fixed size."""
    r = find_landmarks(img, box)
    if r is None:
        return None
    x1, y1, x2, y2 = (int(v) for v in box)
    gray = cv2.cvtColor(cv2.resize(img[max(0, y1):y2, max(0, x1):x2], (128, 128)), cv2.COLOR_BGR2GRAY)
    return *r, cv2.Laplacian(gray, cv2.CV_64F).var()


def turn(lm):
    """Sideways nose offset in eye-distance units: ~0 = frontal, large = profile."""
    v = lm[1] - lm[0]
    return abs(np.dot(lm[2] - (lm[0] + lm[1]) / 2, v)) / np.dot(v, v)


def landmark_matrix(lm, w, h, face_frac):
    """Weighted least-squares similarity transform from the landmarks to the frame template."""
    dst = TEMPLATE * (0.4 * face_frac * h) + (w / 2, h * 0.4)
    a = np.zeros((10, 4))
    a[0::2] = np.c_[lm[:, 0], -lm[:, 1], np.ones(5), np.zeros(5)]  # x' = a*x - b*y + tx
    a[1::2] = np.c_[lm[:, 1], lm[:, 0], np.zeros(5), np.ones(5)]   # y' = b*x + a*y + ty
    sw = np.repeat(np.sqrt(WEIGHTS), 2)
    ca, cb, tx, ty = np.linalg.lstsq(a * sw[:, None], dst.reshape(-1) * sw, rcond=None)[0]
    return np.float32([[ca, -cb, tx], [cb, ca, ty]])


def blur_background(img, w, h):
    """The image scaled to cover the frame, heavily blurred and darkened. Computed at 1/16 size."""
    s = max(w / img.shape[1], h / img.shape[0]) / 16
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    sw, sh = max(1, w // 16), max(1, h // 16)
    y0, x0 = max(0, (small.shape[0] - sh) // 2), max(0, (small.shape[1] - sw) // 2)
    small = cv2.GaussianBlur(small[y0:y0 + sh, x0:x0 + sw], (0, 0), 2)
    return (cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR) * 0.6).astype(np.uint8)


def align(img, box, w, h, face_frac, lm=None, blur=False):
    if lm is not None:  # eyes always in the same spot, head tilt straightened
        m = landmark_matrix(lm, w, h, face_frac)
        s = np.hypot(m[0, 0], m[1, 0])
    else:  # fallback: scale + translate by Immich's box
        x1, y1, x2, y2 = box
        s = face_frac * h / (y2 - y1)
        m = np.float32([[s, 0, w / 2 - s * (x1 + x2) / 2], [0, s, h * 0.45 - s * (y1 + y2) / 2]])
    fg = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    if not blur:
        return fg
    mask = cv2.warpAffine(np.full(img.shape[:2], 255, np.uint8), m, (w, h))
    mask = cv2.GaussianBlur(cv2.erode(mask, np.ones((7, 7), np.uint8)), (0, 0), 2)[..., None] / 255.0  # soft edge
    return (fg * mask + blur_background(img, w, h) * (1 - mask)).astype(np.uint8)


def draw_date(frame, iso):
    # shortcut: numeric "6/2014"; localized month names would need Pillow (OpenCV's Hershey font is ASCII-only)
    text = f"{int(iso[5:7])}/{iso[:4]}"
    s = frame.shape[0] / 1080
    org = (int(40 * s), frame.shape[0] - int(40 * s))
    for color, th in (((0, 0, 0), 8), ((255, 255, 255), 3)):
        cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 2 * s, color, max(1, int(th * s)), cv2.LINE_AA)
    return frame


def face_crop_jpg(img, box):
    x1, y1, x2, y2 = box
    pad = 0.3 * (x2 - x1)
    c = img[max(0, int(y1 - pad)):int(y2 + pad), max(0, int(x1 - pad)):int(x2 + pad)]
    return cv2.imencode(".jpg", cv2.resize(c, (256, 256)), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def llm_scores(crops):
    """crops: [(asset_id, jpg)] -> {asset_id: score}. Results are cached so credits aren't spent twice."""
    cache_file = CACHE / "llm_scores.json"
    scores = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    todo = [c for c in crops if c[0] not in scores]
    url = os.environ["LITELLM_ADDRESS"].rstrip("/") + "/chat/completions"
    for i in range(0, len(todo), 10):
        batch = todo[i:i + 10]
        content = [{"type": "text", "text": PROMPT.format(n=len(batch))}] + [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(j).decode(),
                                                "detail": "low"}} for _, j in batch]
        r = requests.post(url, headers={"Authorization": f"Bearer {os.environ['LITELLM_API_KEY']}"}, timeout=180,
                          json={"model": os.environ["LITELLM_MODEL"], "response_format": {"type": "json_object"},
                                "messages": [{"role": "user", "content": content}]})
        r.raise_for_status()
        got = json.loads(r.json()["choices"][0]["message"]["content"])["scores"]
        if len(got) != len(batch):
            print(f"  LLM returned {len(got)} scores for {len(batch)} images, skipping batch", file=sys.stderr)
            continue
        scores.update({aid: int(s) for (aid, _), s in zip(batch, got)})
        cache_file.write_text(json.dumps(scores))
        print(f"  LLM: {min(i + 10, len(todo))}/{len(todo)}")
    return scores


# Outline points of the MediaPipe face mesh (FACEMESH_FACE_OVAL)
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
             152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
_landmarker = None


def dense_landmarks(frame):
    """468 MediaPipe landmarks from an aligned frame (the centermost face), or None."""
    global _landmarker
    import mediapipe as mp  # only needed for --morph
    from mediapipe.tasks.python import BaseOptions, vision
    if _landmarker is None:
        _landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(HERE / "models" / "face_landmarker.task")), num_faces=3))
    h, w = frame.shape[:2]
    res = _landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame[:, :, ::-1])))
    faces = [np.float32([(p.x * w, p.y * h) for p in f[:468]]) for f in res.face_landmarks]
    return min(faces, key=lambda f: np.hypot(*(f[1] - (w / 2, h * 0.45))), default=None)  # [1] = nose tip


def morph_points(lm, w, h):
    """Face landmarks + halo (outline pushed 1.25x outward, stops edge stretching) + frame border points."""
    oval = lm[FACE_OVAL]
    c = oval.mean(0)
    e = np.linspace(0, 1, 5)
    border = [(x, y) for x in e for y in (0, 1)] + [(x, y) for x in (0, 1) for y in e[1:-1]]
    pts = np.vstack([lm, c + (oval - c) * 1.25, np.float32(border) * (w - 1, h - 1)])
    return np.clip(pts, 0, (w - 1, h - 1)).astype(np.float32)


def triangulate(pts, w, h):
    """Delaunay triangles as point indices (n, 3)."""
    sub = cv2.Subdiv2D((0, 0, w, h))
    sub.insert([(float(x), float(y)) for x, y in pts])
    tris = sub.getTriangleList().reshape(-1, 3, 2)
    tris = tris[((tris >= 0) & (tris <= (w, h))).all(axis=(1, 2))]  # drop Subdiv2D's outer helper vertices
    return ((tris[:, :, None] - pts[None, None]) ** 2).sum(-1).argmin(-1)


def morph_frame(img1, p1, img2, p2, tris, t):
    """Both images are warped to the intermediate shape (piecewise affine, one remap each) and cross-dissolved."""
    h, w = img1.shape[:2]
    pt = (1 - t) * p1 + t * p2
    ids = np.full((h, w), len(tris), np.int32)  # last index = identity for uncovered pixels
    for i, tri in enumerate(np.rint(pt[tris]).astype(np.int32)):
        cv2.fillConvexPoly(ids, tri, i)
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    dst = np.concatenate([pt[tris], np.ones((len(tris), 3, 1), np.float32)], 2)
    out = []
    for img, src in ((img1, p1), (img2, p2)):
        a = np.linalg.pinv(dst) @ src[tris]  # [x y 1] @ a = source point, (n, 3, 2)
        a = np.concatenate([a, [[[1, 0], [0, 1], [0, 0]]]]).astype(np.float32)[ids]
        mx = x * a[..., 0, 0] + y * a[..., 1, 0] + a[..., 2, 0]
        my = x * a[..., 0, 1] + y * a[..., 1, 1] + a[..., 2, 1]
        out.append(cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101))
    return cv2.addWeighted(out[0], 1 - t, out[1], t, 0)


def render(items, out, w, h, fps, hold, fade, date):
    """items: (frame, morph points or None, iso time). Transitions morph if both have points, otherwise cross-fade."""
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)], stdin=subprocess.PIPE)
    put = lambda f, iso: ff.stdin.write((draw_date(f.copy(), iso) if date else f).tobytes())
    prev = None
    for cur in items:
        if prev is not None:
            (f1, p1, d1), (f2, p2, d2) = prev, cur
            tris = triangulate((p1 + p2) / 2, w, h) if p1 is not None and p2 is not None else None
            for k in range(1, fade + 1):
                t = k / (fade + 1)
                t = t * t * (3 - 2 * t)  # ease in and out
                f = morph_frame(f1, p1, f2, p2, tris, t) if tris is not None else cv2.addWeighted(f1, 1 - t, f2, t, 0)
                put(f, d1 if t < 0.5 else d2)
        held = draw_date(cur[0].copy(), cur[2]) if date else cur[0]
        for _ in range(hold):
            ff.stdin.write(held.tobytes())
        prev = cur
    ff.stdin.close()
    if ff.wait():
        sys.exit("ffmpeg failed")


REVIEW_HTML = """<!doctype html><meta charset=utf-8><title>Facemovie review</title>
<style>body{font:15px sans-serif;background:#111;color:#eee;margin:0 16px}h2{margin:16px 0 6px;font-size:15px}
.g{display:flex;flex-wrap:wrap;gap:4px}img{height:160px;cursor:pointer;border:3px solid transparent}
img.rej{opacity:.2;border-color:#c33}#bar{position:sticky;top:0;background:#111;padding:10px 0;z-index:1}
button{font-size:16px;padding:6px 16px}</style>
<div id=bar>Click the photos to reject. <span id=n></span> <button onclick=save()>Save to album</button></div>
<div id=c></div><script>
const items=%ITEMS%, c=document.getElementById('c'); let g, m;
for (const it of items) {
  if (it.month !== m) { m = it.month; c.insertAdjacentHTML('beforeend', `<h2>${m}</h2>`);
    g = document.createElement('div'); g.className = 'g'; c.append(g); }
  const im = new Image(); im.src = 'img/' + it.id + '.jpg'; im.dataset.id = it.id; im.title = it.score;
  im.onclick = () => { im.classList.toggle('rej'); count(); }; g.append(im);
}
function count() { document.getElementById('n').textContent =
  document.querySelectorAll('.rej').length + ' rejected / ' + items.length; }
count();
async function save() {
  const rej = [...document.querySelectorAll('.rej')].map(e => e.dataset.id);
  const r = await fetch('save', {method: 'POST', body: JSON.stringify(rej)});
  document.body.innerHTML = '<h2>' + await r.text() + '</h2>';
}
</script>"""


def review(items, thumbs, on_save):
    """Local browser view. items: [{id, month, score}], on_save(rejected_ids) -> message. Returns after saving."""
    ids = {it["id"] for it in items}
    page = REVIEW_HTML.replace("%ITEMS%", json.dumps(items)).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, body, ctype="text/html; charset=utf-8", code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            aid = self.path.removeprefix("/img/").removesuffix(".jpg")
            if self.path == "/":
                self.reply(page)
            elif aid in ids:  # known ids only, no paths
                self.reply((thumbs / f"{aid}.jpg").read_bytes(), "image/jpeg")
            else:
                self.reply(b"", code=404)

        def do_POST(self):
            rejected = [x for x in json.loads(self.rfile.read(int(self.headers["Content-Length"]))) if x in ids]
            self.reply(on_save(rejected).encode(), "text/plain; charset=utf-8")
            threading.Thread(target=server.shutdown).start()

    server = HTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Review page: {url}  (Ctrl+C aborts without saving)")
    webbrowser.open(url)
    server.serve_forever()


def main():
    ap = argparse.ArgumentParser(description="Face movie from Immich photos")
    ap.add_argument("person", help="person's name in Immich")
    ap.add_argument("-o", "--out", default="facemovie.mp4")
    ap.add_argument("--size", default="1920x1080", help="WIDTHxHEIGHT")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--hold", type=float, default=2.5, help="seconds per photo")
    ap.add_argument("--fade", type=float, default=1.25, help="transition length in seconds")
    ap.add_argument("--face", type=float, default=0.4, help="face height as a fraction of the frame")
    ap.add_argument("--min-face", type=float, default=0.1, help="reject faces smaller than this fraction of the photo")
    ap.add_argument("--llm", action="store_true", help="filter out bad photos with a vision model")
    ap.add_argument("--llm-min", type=int, default=6, help="minimum LLM score (0-10)")
    ap.add_argument("--after", help="e.g. 2015-01-01")
    ap.add_argument("--before", help="e.g. 2020-01-01")
    ap.add_argument("--per-month", type=int, help="take at most the N best photos per month")
    ap.add_argument("--min-gap", type=float, default=12,
                    help="minimum hours between sampled photos, so they don't all come from one moment")
    ap.add_argument("--max-turn", type=float, default=0.3,
                    help="reject profiles: sideways nose offset as a fraction of eye distance (large = no filter)")
    ap.add_argument("--blur", action=argparse.BooleanOptionalAction, default=True,
                    help="fill borders with a blurred copy of the photo instead of black")
    ap.add_argument("--morph", action="store_true", help="morph faces into each other instead of a plain cross-fade")
    ap.add_argument("--date", action=argparse.BooleanOptionalAction, default=True, help="show month/year on the photo")
    ap.add_argument("--album", help="preselection album: created if missing, otherwise the video uses its photos")
    ap.add_argument("--review", action="store_true", help="review photos in the browser and save to album (needs --album)")
    a = ap.parse_args()
    if a.review and not a.album:
        ap.error("--review requires --album")
    load_dotenv(HERE / ".env")
    CACHE.mkdir(exist_ok=True)
    w, h = map(int, a.size.lower().split("x"))

    pid = find_person(a.person)
    taken = lambda x: (x.get("exifInfo") or {}).get("dateTimeOriginal") or x["localDateTime"]
    assets = sorted(person_assets(pid, a.after, a.before), key=taken)
    album = a.album and next((x for x in api("GET", "/api/albums").json() if x["albumName"] == a.album), None)
    if album:  # the user's album decides: no size limit, sampling or LLM
        keep = {x["id"] for x in api("GET", f"/api/albums/{album['id']}").json()["assets"]}
        assets = [x for x in assets if x["id"] in keep]
        print(f"Album '{a.album}' has {len(keep)} photos, {len(assets)} of them of this person")
    print(f"{len(assets)} photos, fetching face data...")
    with ThreadPoolExecutor(8) as ex:
        faces = list(ex.map(lambda x: face_of(x["id"], pid), assets))
    rel = lambda f: (f["boundingBoxY2"] - f["boundingBoxY1"]) / f["imageHeight"]
    min_face = 0 if album else a.min_face
    picks = [(x["id"], f, taken(x)[:7]) for x, f in zip(assets, faces) if f and rel(f) >= min_face]
    print(f"{len(picks)} photos with a large enough face")
    dates = {x["id"]: taken(x) for x in assets}
    favs = {x["id"]: x.get("isFavorite", False) for x in assets}
    scores = {}

    def score(p):
        img = load_image(p[0])
        st = face_stats(img, box_px(p[1], img))
        if st is None or turn(st[0]) > a.max_turn:
            return None
        lm, conf, sharp = st
        # shortcut: weights are eyeballed; tune if the ranking doesn't match your photos
        return round(conf + min(sharp / 800, 1) + 0.5 * (1 - turn(lm) / a.max_turn) + 2 * rel(p[1]) + favs[p[0]], 2)

    if not album:
        if a.per_month:
            # shortcut: only the month's 4*N largest faces are scored, so the whole library isn't downloaded
            months = {}
            for p in picks:
                months.setdefault(p[2], []).append(p)
            cands = [p for ps in months.values() for p in sorted(ps, key=lambda p: -rel(p[1]))[:4 * a.per_month]]
        else:
            cands = picks
        print(f"Scoring {len(cands)} photos...")
        with ThreadPoolExecutor(8) as ex:  # parallel downloads; YuNet runs below in a single thread
            list(ex.map(lambda p: load_image(p[0]).shape, cands))
        scores = {p[0]: s for p in cands if (s := score(p)) is not None}
        best = set(scores)
        if a.per_month:
            best = {aid for ps in months.values() for aid in pick_diverse(
                [(p[0], dates[p[0]]) for p in sorted((p for p in ps if p[0] in scores), key=lambda p: -scores[p[0]])],
                a.per_month, a.min_gap)}
        picks = [p for p in picks if p[0] in best]
        print(f"{len(picks)} photos after pose, quality and sampling filters")
    picks = [(aid, f) for aid, f, _ in picks]

    if a.llm and not album:
        crops = []
        for aid, f in picks:
            img = load_image(aid)
            crops.append((aid, face_crop_jpg(img, box_px(f, img))))
        scores = llm_scores(crops)
        picks = [(aid, f) for aid, f in picks if scores.get(aid, 0) >= a.llm_min]
        print(f"{len(picks)} photos after LLM filtering")
    if not picks:
        sys.exit("No photos")
    if a.review:
        thumbs = CACHE / "review"
        thumbs.mkdir(exist_ok=True)
        for aid, f in picks:
            img = load_image(aid)
            box = box_px(f, img)
            r = find_landmarks(img, box)
            cv2.imwrite(str(thumbs / f"{aid}.jpg"),
                        align(img, box, 240 * w // h, 240, a.face, r[0] if r else None, a.blur))  # video's aspect

        def on_save(rejected):
            if album:
                if rejected:
                    api("DELETE", f"/api/albums/{album['id']}/assets", json={"ids": rejected})
                return f"Removed {len(rejected)} photos from album '{a.album}'. You can close this page."
            keep = [aid for aid, _ in picks if aid not in set(rejected)]
            api("POST", "/api/albums", json={"albumName": a.album, "assetIds": keep})
            return f"Created album '{a.album}' ({len(keep)} photos). You can close this page."

        review([{"id": aid, "month": dates[aid][:7], "score": scores.get(aid)} for aid, _ in picks], thumbs, on_save)
        print(f"Saved. Render the video: python facemovie.py \"{a.person}\" --album \"{a.album}\"")
        return
    if a.album and not album:
        api("POST", "/api/albums", json={"albumName": a.album, "assetIds": [aid for aid, _ in picks]})
        print(f"Created album '{a.album}' ({len(picks)} photos). Remove bad ones in Immich and run the same command again.")
        return

    no_eyes, no_mesh = [], []

    def frames():
        for i, (aid, f) in enumerate(picks, 1):
            img = load_image(aid)
            box = box_px(f, img)
            r = find_landmarks(img, box)
            lm = r[0] if r else None
            if lm is None:
                no_eyes.append(aid)
            print(f"\r  {i}/{len(picks)}", end="", flush=True)
            frame = align(img, box, w, h, a.face, lm, a.blur)
            mesh = dense_landmarks(frame) if a.morph else None
            if a.morph and mesh is None:
                no_mesh.append(aid)
            yield frame, None if mesh is None else morph_points(mesh, w, h), dates[aid]
        print()

    render(frames(), a.out, w, h, a.fps, max(1, round(a.hold * a.fps)), round(a.fade * a.fps), a.date)
    if no_eyes:
        print(f"{len(no_eyes)} photos without detected eyes, aligned by face box")
    if no_mesh:
        print(f"{len(no_mesh)} photos without a face mesh, their transitions cross-faded")
    print(f"Done: {a.out}")


if __name__ == "__main__":
    main()
