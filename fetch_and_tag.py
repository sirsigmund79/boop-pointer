#!/usr/bin/env python3
"""
BoopPointer ingestion pipeline.

Sources dog photos from Unsplash and/or Pexels, finds every dog nose with a
zero-shot object detector (OWLv2 via Hugging Face transformers), keeps photos
whose noses sit away from the dead centre, balances coverage over a 5x5 grid,
writes WebP images plus horizontally flipped copies, and maintains noses.json.

Subcommands
-----------
  fetch    Download + detect + tag until every grid cell is covered (default).
  report   Print grid coverage for the current noses.json.
  prune    Delete images/ files no longer referenced by noses.json.
  demo     Generate a synthetic cartoon dataset in demo/ (Pillow only).

API keys are read from the environment or a local .env file:
  UNSPLASH_ACCESS_KEY=...
  PEXELS_API_KEY=...
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parent
IMAGES_DIR = ROOT / "images"
MANIFEST = ROOT / "noses.json"
STATE_FILE = ROOT / ".pipeline_state.json"
DEMO_DIR = ROOT / "demo"

GRID = 5
CENTER_LO, CENTER_HI = 0.35, 0.65
MAX_WIDTH = 1600
WEBP_QUALITY = 80

QUERIES = [
    "group of dogs",
    "pack of dogs",
    "dogs playing",
    "dog peeking",
    "wide angle dog",
    "dog looking at camera",
    "two dogs",
    "puppies pile",
]

DOG_LABELS = ["a photo of a dog"]
NOSE_LABELS = ["a dog's nose", "the black wet nose of a dog"]

USER_AGENT = "BoopPointer-ingest/1.0"


# =============================================================================
# Small utilities
# =============================================================================
def log(msg: str) -> None:
    print(msg, flush=True)


def load_dotenv(path: Path) -> None:
    """Minimal .env loader (KEY=VALUE lines) so python-dotenv isn't needed."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def read_json(path: Path, default):
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log(f"warning: could not read {path.name}: {exc}")
        return default


def write_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def cell_of(x: float, y: float) -> int:
    col = min(int(x * GRID), GRID - 1)
    row = min(int(y * GRID), GRID - 1)
    return row * GRID + col


def is_center(x: float, y: float) -> bool:
    return CENTER_LO < x < CENTER_HI and CENTER_LO < y < CENTER_HI


def grid_counts(entries: list[dict]) -> list[int]:
    counts = [0] * (GRID * GRID)
    for e in entries:
        counts[cell_of(e["x"], e["y"])] += 1
    return counts


def format_grid(counts: list[int], target: int | None = None) -> str:
    lines = []
    for row in range(GRID):
        cells = []
        for col in range(GRID):
            n = counts[row * GRID + col]
            mark = "!" if target is not None and n < target else " "
            cells.append(f"{n:4d}{mark}")
        lines.append("  " + " ".join(cells))
    return "\n".join(lines)


def prepare_image(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img).convert("RGB")
    if img.width > MAX_WIDTH:
        h = round(img.height * MAX_WIDTH / img.width)
        img = img.resize((MAX_WIDTH, h), Image.LANCZOS)
    return img


def save_pair(img: Image.Image, out_dir: Path, base: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    img.save(out_dir / f"{base}.webp", "WEBP", quality=WEBP_QUALITY, method=6)
    ImageOps.mirror(img).save(out_dir / f"{base}_flip.webp", "WEBP", quality=WEBP_QUALITY, method=6)


def make_entries(
    base: str,
    file_prefix: str,
    noses: list[tuple[float, float]],
    size: tuple[int, int],
    meta: dict,
) -> list[dict]:
    """One entry per nose for the original, plus a mirrored entry for _flip."""
    w, h = size
    out = []
    for i, (x, y) in enumerate(noses):
        x, y = round(x, 4), round(y, 4)
        common = {"w": w, "h": h, **meta}
        out.append({"id": f"{base}_{i}", "file": f"{file_prefix}{base}.webp", "x": x, "y": y, **common})
        out.append(
            {
                "id": f"{base}_{i}_flip",
                "file": f"{file_prefix}{base}_flip.webp",
                "x": round(1.0 - x, 4),
                "y": y,
                **common,
            }
        )
    return out


# =============================================================================
# Photo sources
# =============================================================================
class RateLimited(Exception):
    pass


@dataclass
class Photo:
    source: str  # "unsplash" | "pexels"
    pid: str
    download_url: str
    credit: str
    credit_url: str
    source_url: str
    track_url: str | None = None  # Unsplash requires pinging download_location
    license: str = ""  # e.g. "CC BY 2.0" (Openverse)
    via: str = ""  # display name of the original host, if different from the source

    @property
    def key(self) -> str:
        return f"{self.source}:{self.pid}"

    @property
    def base(self) -> str:
        safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in self.pid)
        return f"{self.source}_{safe}"


class Source:
    name = "source"
    label = "Source"
    max_wait = 60.0  # longest Retry-After we sit out before giving up (--max-wait)

    def __init__(self, session):
        self.session = session
        self.exhausted = False

    def _get(self, url: str, **kwargs):
        # Short 429s (shared IPs, burst limits) are retried after the delay the
        # server asks for; long ones mean the quota is spent for now.
        for attempt in range(6):
            resp = self.session.get(url, timeout=30, **kwargs)
            if resp.status_code != 429:
                break
            try:
                wait = float(resp.headers.get("Retry-After", 5))
            except ValueError:
                wait = 5.0
            if wait > self.max_wait:
                break
            if wait > 60:
                log(f"    ({self.label} asks us to wait {wait:.0f}s; waiting)")
                time.sleep(wait + 5)
            else:
                time.sleep(max(wait, 2.0) * (attempt + 1))
        if resp.status_code in (403, 429):
            raise RateLimited(f"{self.label}: HTTP {resp.status_code} (rate limit or bad key)")
        resp.raise_for_status()
        return resp

    def search(self, query: str, page: int) -> list[Photo]:
        raise NotImplementedError

    def download(self, photo: Photo) -> bytes:
        return self._get(photo.download_url).content


class Unsplash(Source):
    name = "unsplash"
    label = "Unsplash"
    API = "https://api.unsplash.com"

    def __init__(self, session, key: str, app_name: str):
        super().__init__(session)
        self.headers = {"Authorization": f"Client-ID {key}", "Accept-Version": "v1"}
        self.utm = f"utm_source={app_name}&utm_medium=referral"

    def search(self, query: str, page: int) -> list[Photo]:
        resp = self._get(
            f"{self.API}/search/photos",
            params={"query": query, "page": page, "per_page": 30, "content_filter": "high"},
            headers=self.headers,
        )
        out = []
        for p in resp.json().get("results", []):
            user = p.get("user") or {}
            raw = (p.get("urls") or {}).get("raw")
            if not raw:
                continue
            sep = "&" if "?" in raw else "?"
            out.append(
                Photo(
                    source=self.name,
                    pid=p["id"],
                    download_url=f"{raw}{sep}w={MAX_WIDTH}&fm=jpg&q=85",
                    credit=user.get("name") or user.get("username") or "Unknown",
                    credit_url=f"{(user.get('links') or {}).get('html', 'https://unsplash.com')}?{self.utm}",
                    source_url=f"{(p.get('links') or {}).get('html', 'https://unsplash.com')}?{self.utm}",
                    track_url=(p.get("links") or {}).get("download_location"),
                )
            )
        return out

    def download(self, photo: Photo) -> bytes:
        # API guidelines: trigger the download endpoint when a photo is used.
        if photo.track_url:
            try:
                self._get(photo.track_url, headers=self.headers)
            except RateLimited:
                raise
            except Exception as exc:  # tracking failure shouldn't kill the run
                log(f"    (download tracking failed: {exc})")
        return self._get(photo.download_url).content


class Openverse(Source):
    """Creative Commons images (Flickr, Wikimedia Commons) via openverse.org.

    No API key needed for light use. Only licences that allow modification
    are requested, since the pipeline resizes, crops and flips.
    """

    name = "openverse"
    label = "Openverse"
    API = "https://api.openverse.org/v1"
    PROVIDERS = {"flickr": "Flickr", "wikimedia": "Wikimedia Commons"}

    def search(self, query: str, page: int) -> list[Photo]:
        resp = self._get(
            f"{self.API}/images/",
            params={
                "q": query,
                "page": page,
                "page_size": 20,  # anonymous maximum
                "license_type": "modification",
                "source": ",".join(self.PROVIDERS),
                "mature": "false",
            },
        )
        out = []
        for p in resp.json().get("results", []):
            if not p.get("url"):
                continue
            lic = (p.get("license") or "").upper()
            lic = lic if lic in ("CC0", "PDM") else f"CC {lic}"
            if p.get("license_version") and lic not in ("CC0",):
                lic = f"{lic} {p['license_version']}"
            out.append(
                Photo(
                    source=self.name,
                    pid=p["id"].split("-")[0] + p["id"].split("-")[-1][:4],
                    download_url=p["url"],
                    credit=p.get("creator") or "Unknown",
                    credit_url=p.get("creator_url") or p.get("foreign_landing_url") or "https://openverse.org",
                    source_url=p.get("foreign_landing_url") or "https://openverse.org",
                    license=lic,
                    via=self.PROVIDERS.get(p.get("source", ""), p.get("source", "")),
                )
            )
        return out


class WikimediaCommons(Source):
    """Freely licensed photos straight from Wikimedia Commons. No API key.

    Commons only accepts free licences (no "no-derivatives"), so every result
    may be resized, cropped and flipped. Attribution and licence come from the
    file's extmetadata.
    """

    name = "commons"
    label = "Wikimedia Commons"
    API = "https://commons.wikimedia.org/w/api.php"

    @staticmethod
    def _plain(html: str) -> str:
        import html as _html
        import re

        return _html.unescape(re.sub(r"<[^>]+>", "", html or "")).strip()

    def search(self, query: str, page: int) -> list[Photo]:
        per = 20
        resp = self._get(
            self.API,
            params={
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrsearch": f"{query} filemime:image/jpeg -painting -drawing -illustration -statue",
                "gsrnamespace": 6,
                "gsrlimit": per,
                "gsroffset": (page - 1) * per,
                "prop": "imageinfo",
                "iiprop": "url|size|extmetadata",
                "iiurlwidth": MAX_WIDTH,
                "iiextmetadatafilter": "Artist|LicenseShortName|Credit",
            },
        )
        pages = (resp.json().get("query") or {}).get("pages") or {}
        out = []
        for p in sorted(pages.values(), key=lambda p: p.get("index", 0)):
            info = (p.get("imageinfo") or [{}])[0]
            url = info.get("thumburl") or info.get("url")
            if not url:
                continue
            meta = info.get("extmetadata") or {}
            artist = self._plain((meta.get("Artist") or {}).get("value", "")) or "Unknown"
            out.append(
                Photo(
                    source=self.name,
                    pid=str(p["pageid"]),
                    download_url=url,
                    credit=artist[:80],
                    credit_url=info.get("descriptionurl") or "https://commons.wikimedia.org",
                    source_url=info.get("descriptionurl") or "https://commons.wikimedia.org",
                    license=self._plain((meta.get("LicenseShortName") or {}).get("value", "")),
                    via=self.label,
                )
            )
        return out


class Pexels(Source):
    name = "pexels"
    label = "Pexels"
    API = "https://api.pexels.com/v1"

    def __init__(self, session, key: str):
        super().__init__(session)
        self.headers = {"Authorization": key}

    def search(self, query: str, page: int) -> list[Photo]:
        resp = self._get(
            f"{self.API}/search",
            params={"query": query, "page": page, "per_page": 40},
            headers=self.headers,
        )
        out = []
        for p in resp.json().get("photos", []):
            src = (p.get("src") or {}).get("original")
            if not src:
                continue
            out.append(
                Photo(
                    source=self.name,
                    pid=str(p["id"]),
                    download_url=f"{src}?auto=compress&cs=tinysrgb&w={MAX_WIDTH}",
                    credit=p.get("photographer") or "Unknown",
                    credit_url=p.get("photographer_url") or "https://www.pexels.com",
                    source_url=p.get("url") or "https://www.pexels.com",
                )
            )
        return out


# =============================================================================
# Nose detection
# =============================================================================
@dataclass
class Nose:
    x: float  # normalized centre
    y: float
    score: float


def _iou(a: dict, b: dict) -> float:
    ix = max(0.0, min(a["xmax"], b["xmax"]) - max(a["xmin"], b["xmin"]))
    iy = max(0.0, min(a["ymax"], b["ymax"]) - max(a["ymin"], b["ymin"]))
    inter = ix * iy
    area = lambda r: (r["xmax"] - r["xmin"]) * (r["ymax"] - r["ymin"])  # noqa: E731
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def _nms(dets: list[dict], iou: float) -> list[dict]:
    kept: list[dict] = []
    for d in sorted(dets, key=lambda d: d["score"], reverse=True):
        if all(_iou(d["box"], k["box"]) < iou for k in kept):
            kept.append(d)
    return kept


class NoseDetector:
    """Two-stage zero-shot detection: find dogs, then the nose inside each dog.

    Looking for a nose inside a cropped dog is far more reliable than asking
    the model for tiny noses in a wide shot.
    """

    def __init__(self, model: str, device: str, dog_threshold: float, nose_threshold: float):
        try:
            import torch
            from transformers import pipeline
        except ImportError:
            sys.exit("transformers + torch are required for `fetch`: pip install -r requirements.txt")

        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        log(f"Loading detector {model} on {device} (first run downloads weights)...")
        self.pipe = pipeline("zero-shot-object-detection", model=model, device=device)
        self.dog_t = dog_threshold
        self.nose_t = nose_threshold

    def _detect(self, img: Image.Image, labels: list[str], threshold: float) -> list[dict]:
        return self.pipe(img, candidate_labels=labels, threshold=threshold)

    def detect(self, img: Image.Image) -> list[Nose]:
        W, H = img.size
        dogs = _nms(self._detect(img, DOG_LABELS, self.dog_t), 0.5)
        dogs = [d for d in dogs if (d["box"]["xmax"] - d["box"]["xmin"]) * (d["box"]["ymax"] - d["box"]["ymin"]) > 0.004 * W * H]

        noses: list[Nose] = []
        for d in dogs[:12]:
            b = d["box"]
            bw, bh = b["xmax"] - b["xmin"], b["ymax"] - b["ymin"]
            pad_x, pad_y = bw * 0.08, bh * 0.08
            x0, y0 = max(0, int(b["xmin"] - pad_x)), max(0, int(b["ymin"] - pad_y))
            x1, y1 = min(W, int(b["xmax"] + pad_x)), min(H, int(b["ymax"] + pad_y))
            if x1 - x0 < 24 or y1 - y0 < 24:
                continue
            crop = img.crop((x0, y0, x1, y1))
            cw, ch = crop.size
            best = None
            for n in self._detect(crop, NOSE_LABELS, self.nose_t):
                nb = n["box"]
                nw, nh = nb["xmax"] - nb["xmin"], nb["ymax"] - nb["ymin"]
                rel_area = (nw * nh) / (cw * ch)
                aspect = nw / nh if nh else 99
                # A nose is a small, roughly round-ish blob inside the dog.
                if not (0.0004 < rel_area < 0.15 and 0.4 < aspect < 3.0):
                    continue
                cx = x0 + (nb["xmin"] + nb["xmax"]) / 2
                cy = y0 + (nb["ymin"] + nb["ymax"]) / 2
                if not (b["xmin"] <= cx <= b["xmax"] and b["ymin"] <= cy <= b["ymax"]):
                    continue
                if best is None or n["score"] > best.score:
                    best = Nose(cx / W, cy / H, float(n["score"]))
            if best:
                noses.append(best)

        if not dogs:
            # Tight close-ups sometimes don't register as "a dog": try directly.
            for n in _nms(self._detect(img, NOSE_LABELS, self.nose_t * 1.5), 0.3)[:6]:
                nb = n["box"]
                if (nb["xmax"] - nb["xmin"]) * (nb["ymax"] - nb["ymin"]) > 0.2 * W * H:
                    continue
                noses.append(
                    Nose((nb["xmin"] + nb["xmax"]) / 2 / W, (nb["ymin"] + nb["ymax"]) / 2 / H, float(n["score"]))
                )

        # Overlapping dog boxes can find the same nose twice.
        deduped: list[Nose] = []
        for n in sorted(noses, key=lambda n: n.score, reverse=True):
            if all(math.hypot(n.x - k.x, n.y - k.y) > 0.03 for k in deduped):
                deduped.append(n)
        return deduped


# =============================================================================
# fetch
# =============================================================================
# The frontend crops every photo on the fly (zoom + shift) so the nose lands
# under the click, the way PointerPointer zooms way into its photos. So what
# matters for coverage isn't where a nose sits in the original photo, but which
# spots on screen it can be moved to at a comfortable zoom. These helpers
# mirror layoutFor() in app.js.
REF_VIEWPORTS = [(1600, 900), (390, 844)]  # desktop landscape, phone portrait


def zoom_needed(x: float, y: float, w: int, h: int, vw: int, vh: int, tx: float, ty: float) -> float:
    """Zoom (relative to cover scale) needed to put nose (x, y) at viewport point (tx, ty)."""
    cover = max(vw / w, vh / h)
    nx, ny, cx, cy = x * w, y * h, tx * vw, ty * vh
    s = cover
    if nx > 0:
        s = max(s, cx / nx)
    if w - nx > 0:
        s = max(s, (vw - cx) / (w - nx))
    if ny > 0:
        s = max(s, cy / ny)
    if h - ny > 0:
        s = max(s, (vh - cy) / (h - ny))
    return s / cover


def reach_cells(x: float, y: float, w: int, h: int, comfort_zoom: float) -> set[int]:
    """Grid cells whose centre this nose can be placed on, on every reference viewport."""
    cells = set()
    for row in range(GRID):
        for col in range(GRID):
            tx, ty = (col + 0.5) / GRID, (row + 0.5) / GRID
            if all(zoom_needed(x, y, w, h, vw, vh, tx, ty) <= comfort_zoom for vw, vh in REF_VIEWPORTS):
                cells.add(row * GRID + col)
    return cells


def reach_counts(entries: list[dict], comfort_zoom: float) -> list[int]:
    counts = [0] * (GRID * GRID)
    for e in entries:
        w, h = e.get("w") or 1600, e.get("h") or 1067
        for c in reach_cells(e["x"], e["y"], w, h, comfort_zoom):
            counts[c] += 1
    return counts


@dataclass
class Balancer:
    """Counts, per grid cell, how many entries can reach it comfortably.

    A nose is wanted if it (or its mirror) reaches a cell that is still short.
    Otherwise it's wanted only if it isn't dead-centre and its own cell isn't
    already crowded (cell_cap), which keeps variety without bloating the set.
    """

    per_cell: int
    cell_cap: int
    comfort_zoom: float
    counts: list[int] = field(default_factory=lambda: [0] * (GRID * GRID))
    raw: list[int] = field(default_factory=lambda: [0] * (GRID * GRID))

    def _both(self, x: float, y: float, w: int, h: int) -> list[set[int]]:
        return [reach_cells(x, y, w, h, self.comfort_zoom), reach_cells(1.0 - x, y, w, h, self.comfort_zoom)]

    def add(self, x: float, y: float, w: int, h: int) -> None:
        # Every accepted nose also produces a mirrored entry.
        for cells in self._both(x, y, w, h):
            for c in cells:
                self.counts[c] += 1
        self.raw[cell_of(x, y)] += 1
        self.raw[cell_of(1.0 - x, y)] += 1

    def wants(self, x: float, y: float, w: int, h: int) -> bool:
        if any(self.counts[c] < self.per_cell for cells in self._both(x, y, w, h) for c in cells):
            return True
        if is_center(x, y):
            return False
        return min(self.raw[cell_of(x, y)], self.raw[cell_of(1.0 - x, y)]) < self.cell_cap

    def done(self) -> bool:
        return min(self.counts) >= self.per_cell

    def deficient(self) -> int:
        return sum(1 for c in self.counts if c < self.per_cell)


def cmd_fetch(args) -> None:
    load_dotenv(ROOT / ".env")
    try:
        import requests
    except ImportError:
        sys.exit("requests is required: pip install -r requirements.txt")

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    wanted = [s.strip().lower() for s in args.sources.split(",") if s.strip()]
    sources: list[Source] = []
    if "unsplash" in wanted:
        key = os.environ.get("UNSPLASH_ACCESS_KEY")
        if key:
            sources.append(Unsplash(session, key, os.environ.get("UNSPLASH_APP_NAME", "booppointer")))
        else:
            log("skip Unsplash: UNSPLASH_ACCESS_KEY not set")
    if "pexels" in wanted:
        key = os.environ.get("PEXELS_API_KEY")
        if key:
            sources.append(Pexels(session, key))
        else:
            log("skip Pexels: PEXELS_API_KEY not set")
    if "openverse" in wanted:
        sources.append(Openverse(session))
    if "commons" in wanted:
        sources.append(WikimediaCommons(session))
    for src in sources:
        src.max_wait = args.max_wait
    if not sources:
        sys.exit("No usable sources. Set UNSPLASH_ACCESS_KEY and/or PEXELS_API_KEY (env or .env), or use --sources openverse,commons.")

    entries: list[dict] = read_json(MANIFEST, [])
    state = read_json(STATE_FILE, {"seen": []})
    seen: set[str] = set(state.get("seen", []))

    balancer = Balancer(per_cell=args.per_cell, cell_cap=args.cell_cap, comfort_zoom=args.comfort_zoom)
    for e in entries:
        if not e["id"].endswith("_flip"):
            balancer.add(e["x"], e["y"], e.get("w") or 1600, e.get("h") or 1067)
    accepted_images = len({e["file"] for e in entries if not e["file"].endswith("_flip.webp")})

    log(f"Starting with {len(entries)} entries from {accepted_images} images.")
    log("Reachable coverage per cell:")
    log(format_grid(balancer.counts, args.per_cell))
    if balancer.done():
        log("Grid already satisfied. Raise --per-cell to keep going.")
        return

    detector = NoseDetector(args.model, args.device, args.dog_threshold, args.nose_threshold)
    queries = QUERIES + [q.strip() for q in (args.query or []) if q.strip()]

    def persist():
        write_json(MANIFEST, entries)
        write_json(STATE_FILE, {"seen": sorted(seen)})

    # Round-robin over (source, query) pairs, one page at a time, so no single
    # query or API dominates the dataset.
    page_of = {(s.name, q): 1 for s in sources for q in queries}
    try:
        while not balancer.done() and accepted_images < args.max_images:
            active = [(s, q) for s in sources for q in queries if not s.exhausted and page_of[(s.name, q)] <= args.max_pages]
            if not active:
                log("All sources/queries exhausted.")
                break
            for src, query in active:
                if balancer.done() or accepted_images >= args.max_images or src.exhausted:
                    break
                page = page_of[(src.name, query)]
                page_of[(src.name, query)] += 1
                try:
                    photos = src.search(query, page)
                except RateLimited as exc:
                    log(f"! {exc}; disabling {src.label} for this run.")
                    src.exhausted = True
                    continue
                except Exception as exc:
                    log(f"! search failed ({src.label}, {query!r}, p{page}): {exc}")
                    continue
                if not photos:
                    page_of[(src.name, query)] = args.max_pages + 1
                    continue
                log(f"\n[{src.label}] {query!r} page {page}: {len(photos)} results")

                for photo in photos:
                    if balancer.done() or accepted_images >= args.max_images:
                        break
                    if photo.key in seen:
                        continue
                    seen.add(photo.key)
                    try:
                        img = prepare_image(src.download(photo))
                    except RateLimited as exc:
                        seen.discard(photo.key)  # not judged yet; try again next run
                        log(f"! {exc}; disabling {src.label} for this run.")
                        src.exhausted = True
                        break
                    except Exception as exc:
                        log(f"  - {photo.key}: download failed ({exc})")
                        continue
                    if max(img.size) < args.min_width:
                        log(f"  - {photo.key}: too small ({img.width}x{img.height})")
                        continue

                    noses = detector.detect(img)
                    noses = [n for n in noses if n.score >= args.nose_threshold][: args.max_noses]
                    if not noses:
                        log(f"  - {photo.key}: no nose found")
                        continue

                    keep = [n for n in noses if balancer.wants(n.x, n.y, *img.size)]
                    if not keep:
                        where = "dead-centre" if all(is_center(n.x, n.y) for n in noses) else "well-covered cells"
                        log(f"  - {photo.key}: {len(noses)} nose(s), all in {where}")
                        continue

                    save_pair(img, IMAGES_DIR, photo.base)
                    meta = {
                        "credit": photo.credit,
                        "credit_url": photo.credit_url,
                        "source": photo.via or src.label,
                        "source_url": photo.source_url,
                    }
                    if photo.license:
                        meta["license"] = photo.license
                    # Replace any stale entries for this image (e.g. re-run after a crash).
                    own = {f"images/{photo.base}.webp", f"images/{photo.base}_flip.webp"}
                    entries[:] = [e for e in entries if e["file"] not in own]
                    entries.extend(
                        make_entries(photo.base, "images/", [(n.x, n.y) for n in keep], img.size, meta)
                    )
                    for n in keep:
                        balancer.add(n.x, n.y, *img.size)
                    accepted_images += 1
                    persist()
                    pts = ", ".join(f"({n.x:.2f},{n.y:.2f})" for n in keep)
                    log(
                        f"  + {photo.key}: {len(keep)}/{len(noses)} nose(s) {pts}  "
                        f"[{accepted_images} imgs, {balancer.deficient()} cells short]"
                    )
                    if args.delay:
                        time.sleep(args.delay)
                persist()
    except KeyboardInterrupt:
        log("\nInterrupted; progress saved.")
    finally:
        persist()

    log(f"\nDone: {len(entries)} entries from {accepted_images} images.")
    log(f"Reachable coverage per cell (zoom <= {args.comfort_zoom}):")
    log(format_grid(reach_counts(entries, args.comfort_zoom), args.per_cell))
    if not balancer.done():
        log(
            f"{balancer.deficient()} cell(s) still under {args.per_cell} (marked !). "
            "Run again later (API quotas reset hourly) or add --query terms. The "
            "frontend zooms slightly to cover small gaps."
        )


# =============================================================================
# report / prune
# =============================================================================
def cmd_report(args) -> None:
    path = Path(args.manifest)
    entries = read_json(path, [])
    files = {e["file"] for e in entries}
    log(f"{path}: {len(entries)} entries, {len(files)} image files")
    log("Where noses sit in the photos (rows = top->bottom):")
    log(format_grid(grid_counts(entries)))
    log(f"\nEntries that can reach each cell at zoom <= {args.comfort_zoom} (! = under {args.per_cell}):")
    log(format_grid(reach_counts(entries, args.comfort_zoom), args.per_cell))
    missing = [f for f in sorted(files) if not (path.parent / f).is_file()]
    if missing:
        log(f"\n{len(missing)} referenced file(s) missing, e.g. {missing[:3]}")


def cmd_prune(args) -> None:
    entries = read_json(MANIFEST, [])
    referenced = {(ROOT / e["file"]).resolve() for e in entries}
    orphans = [p for p in sorted(IMAGES_DIR.glob("*.webp")) if p.resolve() not in referenced]
    if not orphans:
        log("No orphaned images.")
        return
    for p in orphans:
        log(("would delete " if args.dry_run else "delete ") + str(p.relative_to(ROOT)))
        if not args.dry_run:
            p.unlink()
    log(f"{len(orphans)} orphan(s){' (dry run)' if args.dry_run else ' removed'}.")


# =============================================================================
# demo: synthetic cartoon dogs (no API keys, no ML)
# =============================================================================
FUR = [(196, 140, 84), (232, 205, 160), (120, 82, 52), (60, 52, 48), (245, 240, 230), (210, 120, 60), (150, 150, 155)]
BACKGROUNDS = [(186, 220, 200), (240, 214, 170), (178, 200, 230), (232, 190, 196), (210, 230, 170), (200, 190, 230)]


def draw_dog(d: ImageDraw.ImageDraw, nx: float, ny: float, r: float, fur, rng: random.Random) -> None:
    """Draw a cartoon dog head whose nose centre is exactly (nx, ny)."""
    tilt = rng.uniform(-0.25, 0.25)
    hx, hy = nx - math.sin(tilt) * r * 0.55, ny - math.cos(tilt) * r * 0.55  # head centre above the nose
    dark = tuple(max(0, int(c * 0.7)) for c in fur)
    light = tuple(min(255, int(c * 1.15 + 30)) for c in fur)
    # body hint + ears
    d.ellipse([hx - r * 1.1, hy + r * 0.6, hx + r * 1.1, hy + r * 2.8], fill=dark)
    floppy = rng.random() < 0.6
    for side in (-1, 1):
        if floppy:
            ex = hx + side * r * 0.85
            d.ellipse([ex - r * 0.35, hy - r * 0.6, ex + r * 0.35, hy + r * 0.55], fill=dark)
        else:
            ex = hx + side * r * 0.6
            d.polygon([(ex - r * 0.35, hy - r * 0.5), (ex + r * 0.35, hy - r * 0.5), (ex + side * r * 0.25, hy - r * 1.35)], fill=dark)
    # head
    d.ellipse([hx - r, hy - r * 0.95, hx + r, hy + r * 0.95], fill=fur)
    # eyes
    for side in (-1, 1):
        ex, ey = hx + side * r * 0.38, hy - r * 0.22
        d.ellipse([ex - r * 0.11, ey - r * 0.13, ex + r * 0.11, ey + r * 0.13], fill=(25, 20, 18))
        d.ellipse([ex - r * 0.03, ey - r * 0.09, ex + r * 0.04, ey - r * 0.02], fill=(255, 255, 255))
    # muzzle + nose
    d.ellipse([nx - r * 0.5, ny - r * 0.35, nx + r * 0.5, ny + r * 0.42], fill=light)
    d.ellipse([nx - r * 0.2, ny - r * 0.14, nx + r * 0.2, ny + r * 0.14], fill=(22, 18, 18))
    d.ellipse([nx - r * 0.1, ny - r * 0.1, nx - r * 0.02, ny - r * 0.05], fill=(120, 120, 120))
    # mouth
    d.arc([nx - r * 0.22, ny + r * 0.05, nx, ny + r * 0.3], 20, 160, fill=(40, 30, 30), width=max(2, int(r * 0.04)))
    d.arc([nx, ny + r * 0.05, nx + r * 0.22, ny + r * 0.3], 20, 160, fill=(40, 30, 30), width=max(2, int(r * 0.04)))


def cmd_demo(args) -> None:
    rng = random.Random(args.seed)
    out_images = DEMO_DIR / "images"
    out_images.mkdir(parents=True, exist_ok=True)
    for old in out_images.glob("*.webp"):
        old.unlink()

    # One nose per grid cell (jittered), shuffled, dealt into images of 1-3 dogs.
    targets = []
    for row in range(GRID):
        for col in range(GRID):
            targets.append(((col + rng.uniform(0.2, 0.8)) / GRID, (row + rng.uniform(0.2, 0.8)) / GRID))
    rng.shuffle(targets)

    groups: list[list[tuple[float, float]]] = []
    while targets:
        k = min(len(targets), rng.choice([1, 2, 2, 3]))
        group = []
        for t in list(targets):
            if all(math.hypot(t[0] - g[0], t[1] - g[1]) > 0.28 for g in group):
                group.append(t)
                targets.remove(t)
            if len(group) == k:
                break
        groups.append(group)

    entries = []
    for i, group in enumerate(groups):
        W, H = rng.choice([(1600, 1067), (1600, 1067), (1200, 1600), (1600, 900)])
        bg = rng.choice(BACKGROUNDS)
        img = Image.new("RGB", (W, H), bg)
        d = ImageDraw.Draw(img)
        # simple ground + soft blobs for texture
        d.rectangle([0, int(H * rng.uniform(0.6, 0.8)), W, H], fill=tuple(int(c * 0.88) for c in bg))
        for _ in range(8):
            cx, cy, rr = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(40, 160)
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=tuple(min(255, c + 12) for c in bg))
        img = img.filter(ImageFilter.GaussianBlur(6))
        d = ImageDraw.Draw(img)
        # draw far-to-near (top to bottom) so lower dogs overlap correctly
        r = min(W, H) * rng.uniform(0.11, 0.16)
        for nx, ny in sorted(group, key=lambda p: p[1]):
            draw_dog(d, nx * W, ny * H, r, rng.choice(FUR), rng)
        d.text((14, H - 26), "BoopPointer demo", fill=tuple(int(c * 0.6) for c in bg))
        base = f"demo_{i:02d}"
        save_pair(img, out_images, base)
        entries.extend(
            make_entries(
                base,
                "images/",
                group,
                (W, H),
                {"credit": "BoopPointer demo set", "credit_url": "", "source": "", "source_url": ""},
            )
        )

    write_json(DEMO_DIR / "noses.json", entries)
    log(f"Wrote {len(groups)} demo images (+ flips) and {len(entries)} entries to {DEMO_DIR.relative_to(ROOT)}/")
    log(format_grid(grid_counts(entries)))


# =============================================================================
# CLI
# =============================================================================
def main(argv: list[str] | None = None) -> None:
    global MAX_WIDTH
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")

    f = sub.add_parser("fetch", help="download, detect and tag images (default)")
    f.add_argument("--sources", default="unsplash,pexels,openverse,commons",
                   help="comma list: unsplash,pexels,openverse,commons (the last two need no key)")
    f.add_argument("--per-cell", type=int, default=6,
                   help="min entries (flips included) able to reach each 5x5 grid cell")
    f.add_argument("--comfort-zoom", type=float, default=1.6,
                   help="zoom past cover that still counts as reaching a cell")
    f.add_argument("--max-width", type=int, default=MAX_WIDTH,
                   help="saved image width; larger keeps zoomed crops sharper")
    f.add_argument("--cell-cap", type=int, default=16, help="stop adding noses to a cell past this many")
    f.add_argument("--max-images", type=int, default=400, help="hard cap on accepted source photos")
    f.add_argument("--max-pages", type=int, default=10, help="max result pages per query per source")
    f.add_argument("--max-noses", type=int, default=8, help="max noses kept per photo")
    f.add_argument("--min-width", type=int, default=900, help="skip photos whose longer side is below this")
    f.add_argument("--query", action="append", help="extra search term (repeatable)")
    f.add_argument("--model", default="google/owlv2-base-patch16-ensemble",
                   help="HF zero-shot detector (e.g. google/owlvit-base-patch32 for speed)")
    f.add_argument("--device", default="auto", help="auto|cpu|cuda|mps")
    f.add_argument("--dog-threshold", type=float, default=0.2)
    f.add_argument("--nose-threshold", type=float, default=0.12)
    f.add_argument("--max-wait", type=float, default=60,
                   help="sit out HTTP 429 Retry-After delays up to this many seconds (raise on shared/throttled IPs)")
    f.add_argument("--delay", type=float, default=0.0, help="seconds to sleep after each accepted photo")
    f.set_defaults(func=cmd_fetch)

    r = sub.add_parser("report", help="print grid coverage")
    r.add_argument("--manifest", default=str(MANIFEST))
    r.add_argument("--per-cell", type=int, default=6)
    r.add_argument("--comfort-zoom", type=float, default=1.6)
    r.set_defaults(func=cmd_report)

    p = sub.add_parser("prune", help="delete images not referenced by noses.json")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_prune)

    d = sub.add_parser("demo", help="generate a synthetic demo dataset in demo/")
    d.add_argument("--seed", type=int, default=7)
    d.set_defaults(func=cmd_demo)

    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        argv = ["fetch", *argv]
    args = ap.parse_args(argv)
    MAX_WIDTH = getattr(args, "max_width", MAX_WIDTH)
    args.func(args)


if __name__ == "__main__":
    main()
