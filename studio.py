#!/usr/bin/env python3
"""BoopPointer Studio: add your own photos and tap the noses. No AI involved.

    python studio.py                 # http://localhost:8000/tagger.html
    python studio.py --lan           # also reachable from your phone on the same Wi-Fi

It serves the site plus a tiny local API that the tagger uses to:
  * take uploaded photos, fix their rotation, shrink them to --max-width and
    save images/{id}.webp plus a mirrored images/{id}_flip.webp
  * write noses.json every time you add, move or delete a nose
  * delete a photo (and its flip) when you remove it

Only needs Pillow. Install pillow-heif as well to accept iPhone HEIC photos.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import socket
import sys
import tempfile
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

try:
    from PIL import Image, ImageOps
except ImportError:
    sys.exit("Pillow is required:  pip install Pillow")

try:  # optional: iPhone HEIC/HEIF photos
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIF = True
except ImportError:
    HEIF = False

ROOT = Path(__file__).resolve().parent
IMAGES = ROOT / "images"
MANIFEST = ROOT / "noses.json"
MAX_UPLOAD = 60 * 1024 * 1024
WEBP_QUALITY = 80
MAX_WIDTH = 1600
FLIP_RE = re.compile(r"_flip\.webp$")


def slugify(name: str) -> str:
    stem = Path(name).stem.lower()
    stem = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")
    return stem[:40] or "photo"


def size_of(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def save_upload(data: bytes, filename: str) -> dict:
    """Normalise one uploaded photo and save it plus its mirror image."""
    digest = hashlib.sha1(data).hexdigest()[:8]
    # Same bytes uploaded twice -> same photo, whatever the file was called.
    for existing in IMAGES.glob(f"*_{digest}.webp"):
        w, h = size_of(existing)
        return {"file": f"images/{existing.name}", "w": w, "h": h, "duplicate": True}

    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception as exc:  # noqa: BLE001 - report any decode failure to the UI
        hint = " (install pillow-heif for HEIC photos)" if not HEIF else ""
        raise ValueError(f"could not read {filename}: {exc}{hint}") from exc

    if img.width > MAX_WIDTH:
        img = img.resize((MAX_WIDTH, round(img.height * MAX_WIDTH / img.width)), Image.LANCZOS)

    base = f"{slugify(filename)}_{digest}"
    IMAGES.mkdir(exist_ok=True)
    img.save(IMAGES / f"{base}.webp", "WEBP", quality=WEBP_QUALITY, method=6)
    ImageOps.mirror(img).save(IMAGES / f"{base}_flip.webp", "WEBP", quality=WEBP_QUALITY, method=6)
    return {"file": f"images/{base}.webp", "w": img.width, "h": img.height, "duplicate": False}


def list_images() -> list[dict]:
    """Every original photo in images/ (flips are implied), oldest first."""
    if not IMAGES.is_dir():
        return []
    out = []
    for p in sorted(IMAGES.glob("*.webp"), key=lambda p: (p.stat().st_mtime, p.name)):
        if FLIP_RE.search(p.name):
            continue
        try:
            w, h = size_of(p)
        except OSError:
            continue
        flip = p.with_name(p.stem + "_flip.webp")
        out.append({
            "file": f"images/{p.name}",
            "flip": f"images/{flip.name}" if flip.exists() else None,
            "w": w,
            "h": h,
        })
    return out


def clean_entries(entries: object) -> list[dict]:
    """Validate a manifest sent by the tagger before it touches disk."""
    if not isinstance(entries, list):
        raise ValueError("manifest must be a JSON list")
    out = []
    for e in entries:
        if not isinstance(e, dict):
            raise ValueError("every entry must be an object")
        file = e.get("file")
        if not isinstance(file, str) or ".." in file or file.startswith("/"):
            raise ValueError(f"bad file path: {file!r}")
        for k in ("x", "y"):
            v = e.get(k)
            if not isinstance(v, (int, float)) or not 0 <= v <= 1:
                raise ValueError(f"{file}: {k} must be between 0 and 1")
        out.append(e)
    return out


def write_manifest(entries: list[dict]) -> None:
    # Write to a temp file then rename, so a crash never leaves half a file.
    fd, tmp = tempfile.mkstemp(dir=ROOT, prefix=".noses.", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, MANIFEST)


def delete_image(file: str) -> list[str]:
    name = Path(file).name
    if not file.startswith("images/") or Path(file).parent != Path("images") or not name.endswith(".webp"):
        raise ValueError(f"can only delete files in images/: {file!r}")
    removed = []
    for p in (IMAGES / name, IMAGES / name.replace(".webp", "_flip.webp")):
        if p.exists():
            p.unlink()
            removed.append(f"images/{p.name}")
    return removed


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        # Always serve fresh files so new uploads and edits show up at once.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt: str, *args) -> None:  # quieter: only log the API
        if "/api/" in (self.path or ""):
            super().log_message(fmt, *args)

    def send_json(self, obj: object, status: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_UPLOAD:
            raise ValueError("file too large")
        return self.rfile.read(n)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/status":
            return self.send_json({"studio": True, "heif": HEIF, "max_width": MAX_WIDTH})
        if path == "/api/images":
            return self.send_json(list_images())
        return super().do_GET()

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            if path == "/api/upload":
                name = unquote(self.headers.get("X-Filename") or "photo")
                return self.send_json(save_upload(self.read_body(), name))
            if path == "/api/save":
                entries = clean_entries(json.loads(self.read_body() or b"null"))
                write_manifest(entries)
                return self.send_json({"saved": len(entries)})
            if path == "/api/delete":
                body = json.loads(self.read_body() or b"{}")
                return self.send_json({"removed": delete_image(str(body.get("file", "")))})
        except (ValueError, json.JSONDecodeError) as exc:
            return self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)


def lan_ip() -> str | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return None


def main() -> None:
    global MAX_WIDTH
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--lan", action="store_true", help="listen on all interfaces so a phone on your Wi-Fi can connect")
    ap.add_argument("--max-width", type=int, default=MAX_WIDTH, help="width uploads are shrunk to (default 1600)")
    args = ap.parse_args()
    MAX_WIDTH = args.max_width

    if not MANIFEST.exists():
        write_manifest([])
    host = "0.0.0.0" if args.lan else "127.0.0.1"
    server = ThreadingHTTPServer((host, args.port), partial(Handler, directory=str(ROOT)))
    print(f"Tagger:  http://localhost:{args.port}/tagger.html")
    print(f"Site:    http://localhost:{args.port}/")
    if args.lan and (ip := lan_ip()):
        print(f"Phone:   http://{ip}:{args.port}/tagger.html  (same Wi-Fi)")
    if not HEIF:
        print("Tip: pip install pillow-heif to accept iPhone HEIC photos.")
    print("Ctrl-C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
