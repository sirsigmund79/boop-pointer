# BoopPointer

Click anywhere and a dog's nose appears right under your finger.

A tiny web toy inspired by PointerPointer. The frontend is plain HTML, CSS and JavaScript with no frameworks, no bundler and no build step. You build the photo set yourself in a local "studio": drop in photos and tap each nose. There's also an optional automatic pipeline.

```
index.html  style.css  app.js     <- the whole site
noses.json                        <- manifest of nose coordinates (built by the script)
images/                           <- WebP photos + horizontally flipped copies
demo/                             <- synthetic cartoon dataset, used when noses.json is empty
studio.py                         <- local server: upload photos, tap noses, autosave (no AI)
tagger.html                       <- the tapping interface studio.py serves
fetch_and_tag.py                  <- optional: automatic photo search + AI nose detection
```

## Run it locally

Any static file server works. The page loads `noses.json` with `fetch`, so opening `index.html` straight from disk won't work.

```bash
python3 -m http.server 8000
# open http://localhost:8000
```

While `noses.json` is empty (`[]`), the app falls back to the bundled `demo/` set of cartoon dogs. That way you can try the interaction before you fetch real photos.

## Add your own photos (no AI)

```bash
pip install Pillow            # pillow-heif too, if you want to drop in iPhone HEIC files
python studio.py              # open http://localhost:8000/tagger.html
```

1. Click **Add photos…** or drag image files onto the page. Each photo is turned upright using its EXIF rotation, shrunk to 1600 px wide and saved as `images/<name>_<hash>.webp`, plus a mirrored `_flip` copy. Uploading the same file twice is ignored.
2. Click each dog's nose. Drag a dot to adjust it; right-click or double-click a dot to remove it. **Next untagged** (or `N`) jumps to the next photo with no noses.
3. Type the photographer in **Credit** (and optionally a **Link**). New uploads start with the last credit you typed.
4. Every change saves to `noses.json` straight away, flipped entries included. **Remove image** deletes the photo files too.
5. Open http://localhost:8000/ in another tab to play with your photos.

Photos with no noses stay in `images/` but never appear in the game. To tag from your phone, run `python studio.py --lan` and open the "Phone" URL it prints. Anyone on that Wi-Fi can reach it while it runs, so stop it when you're done.

When you're happy, commit and push `images/` and `noses.json` (see Deploy).

Aim for noses all over the frame, not just the middle. The coverage grid under the photo shows which areas are thin. Live cropping can stretch any photo a long way, but a nose near the left edge is what lets a click at the far left look natural.

## Build the dataset automatically (optional)

### 1. Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`torch` is a large download. With a GPU, install the CUDA build from pytorch.org first. On Apple Silicon, the script uses `mps` automatically.

### 2. Add API keys

Get a free key from one or both of these:

- Unsplash: https://unsplash.com/developers. Create an app and copy its **Access Key**.
- Pexels: https://www.pexels.com/api/

```bash
cp .env.example .env
# then fill in UNSPLASH_ACCESS_KEY and/or PEXELS_API_KEY
```

The script also reads the keys from ordinary environment variables. `.env` is git-ignored.

### 3. Run the pipeline

```bash
python fetch_and_tag.py            # same as: python fetch_and_tag.py fetch
```

What it does:

1. **Search.** It rotates through queries that tend to produce off-centre and multi-dog shots: "group of dogs", "pack of dogs", "dogs playing", "dog peeking", "wide angle dog", "dog looking at camera", "two dogs" and "puppies pile". Add more with `--query "dog in grass" --query "..."`.
2. **Detect noses.** It uses OWLv2, a zero-shot object detector, in two stages. First it finds each dog. Then it searches for "a dog's nose" inside each dog crop. Searching small crops is much more reliable than looking for tiny noses in a wide shot. Each nose becomes a normalized `(x, y)` centre.
3. **Balance by reach, not raw position.** The app crops each photo on the fly, so one nose can be moved to many spots on screen (see "How the alignment works"). For each nose, the script works out which cells of a 5×5 screen grid it can reach at no more than `--comfort-zoom` (default 1.6×). It checks this on both a desktop landscape and a phone portrait screen. Fetching continues until every cell can be reached by at least `--per-cell` entries (default 6, flips included).
4. **Prefer uncentred noses.** A nose in the dead-centre box (`0.35 < x, y < 0.65`) is kept only if it helps a cell that is still short. This applies to single-dog and multi-dog photos alike. Other noses are skipped once their own cell holds `--cell-cap` noses (default 16). A multi-dog photo produces one entry per dog, so the dog on the far left and the one in the bottom corner each get their own entry.
5. **Augment.** Each accepted photo is saved as `images/{id}.webp` (max 1600 px wide, quality 80) together with a mirrored `images/{id}_flip.webp`. Every nose also gets a mirrored entry with `x' = 1 − x`.

Progress is saved after every accepted photo, and photos it has already looked at are recorded in `.pipeline_state.json`. You can stop with Ctrl-C at any time and rerun to continue. Free API tiers are rate-limited: Unsplash demo apps allow 50 requests per hour, and Pexels allows 200 per hour. When a source hits its limit, the script disables that source for the rest of the run. Run it again later.

Useful flags:

| flag | default | meaning |
| --- | --- | --- |
| `--sources` | `unsplash,pexels,openverse,commons` | which APIs to use |
| `--per-cell` | `6` | stop once every cell can be reached by this many entries |
| `--comfort-zoom` | `1.6` | how much zoom past "cover" still counts as reaching a cell |
| `--cell-cap` | `16` | skip non-centre noses whose own cell already has this many |
| `--max-width` | `1600` | saved image width; 2048+ keeps deep zooms sharper, at the cost of file size |
| `--max-images` | `400` | hard cap on accepted photos |
| `--max-pages` | `10` | result pages per query per source |
| `--model` | `google/owlv2-base-patch16-ensemble` | any HF zero-shot detector; `google/owlvit-base-patch32` is faster but less accurate |
| `--device` | `auto` | `cpu`, `cuda` or `mps` |
| `--dog-threshold` / `--nose-threshold` | `0.2` / `0.12` | detector confidence cut-offs |

Other commands:

```bash
python fetch_and_tag.py report     # where noses sit, and how many entries can reach each cell (! = short)
python fetch_and_tag.py prune      # delete images/ files no longer in noses.json (--dry-run to preview)
python fetch_and_tag.py demo       # regenerate the synthetic demo/ set (needs Pillow only)
```

### 4. Review (optional but recommended)

Automatic detection is good but not perfect. Run `python studio.py` and open http://localhost:8000/tagger.html to fix noses (it saves as you go). With a plain static server instead, the tagger works in memory:

- Click on the photo to add a nose. Drag a dot to move it. Right-click or double-click a dot to delete it.
- Use ← / → to step through the photos. **Remove image** drops a bad photo.
- With **Keep `_flip` entries mirrored** checked, the flipped entries are rebuilt from your edits.
- The coverage grid underneath shows weak cells in red.
- Without the studio, click **Download noses.json** and replace the file in the project root. Then run `python fetch_and_tag.py prune` to delete image files you removed.

`tagger.html?manifest=demo/noses.json` opens a different manifest.

## Manifest format

```json
[
  {
    "id": "unsplash_abc123_0",
    "file": "images/unsplash_abc123.webp",
    "x": 0.142,
    "y": 0.815,
    "credit": "Photographer Name",
    "credit_url": "https://unsplash.com/@name?utm_source=booppointer&utm_medium=referral",
    "source": "Unsplash",
    "source_url": "https://unsplash.com/photos/abc123?utm_source=booppointer&utm_medium=referral",
    "w": 1600,
    "h": 1067
  }
]
```

`id`, `file`, `x`, `y` and `credit` are the core fields. The frontend uses `w` and `h` (pixel size) to choose and align photos before they load. Without them it falls back to plain nearest-distance matching. `file` paths are resolved relative to the manifest.

## How the alignment works

PointerPointer doesn't show its photos at their original framing. It zooms and crops them hard, so one photo of a finger can point at many different spots. BoopPointer does the same thing, computed fresh for every click instead of pre-cut into separate files. Any fixed crop is just a zoom level plus an offset, so computing it live can do everything a catalog of crops could. It also uses no extra storage and adapts to the exact screen shape.

`app.js` does its own "cover" layout instead of relying on `object-fit`:

1. Scale the photo to cover the viewport.
2. Raise the scale, if needed, so the photo extends at least as far left, right, up and down of the nose as the click point is from each viewport edge. The zoom is capped at 3.2× cover and at 3 CSS pixels per source pixel, so low-res photos don't turn to mush.
3. Offset the photo so the nose pixel sits exactly at the click, clamped so no background ever shows.

Every candidate is scored by its leftover alignment error plus small penalties for zooming and for upscaling past 1.5×. Any exact match beats a near miss, but among exact matches the app prefers the one that shows more of the photo, more sharply. In testing, even a 3-photo dataset landed the nose exactly on random clicks on both phone and desktop. That means the choice adapts to the actual window shape: phone portrait, ultrawide and everything between. A few near-equal winners are picked at random for variety. The previous photo, including its flipped twin, is never shown twice in a row. Hovering prefetches the likely winners, so photos usually appear instantly.

Feedback on each boop:

- an expanding ripple at the click point
- a synthesized Web Audio "boop": a sine sweep from 320 Hz to 140 Hz over 90 ms, no audio files
- a 120 ms opacity and scale pop centred on the nose, so the nose itself never moves

The footer shows a boop counter (saved in `localStorage`), a mute toggle (also remembered) and a credit link for the current photo. Space or Enter boops a random spot.

## Deploy

The repository root is the site. Push it to GitHub Pages, Cloudflare Pages, Netlify or a Render static site with no build command and the publish directory set to `/`.

```bash
git add images noses.json && git commit -m "Add photos" && git push
```

On GitHub Pages: Settings → Pages → Deploy from a branch → your branch, `/ (root)`. Your site appears at `https://<user>.github.io/<repo>/` a minute after each push.

The deployed tagger has no studio server behind it, so it can't save. That's harmless: tagging only happens on your machine. `studio.py`, `fetch_and_tag.py`, `tagger.html` and `demo/` can be deployed or excluded as you like.

## Photo licensing

Only use photos you took or have permission to use, and put the photographer's name in Credit.

Photos from Unsplash and Pexels are free to use under their licences. Both ask for photographer credit, which the footer link provides. Unsplash's API guidelines also require hotlink-style attribution links with UTM parameters and a ping to the download endpoint for each photo used. The script handles both. Set `UNSPLASH_APP_NAME` in `.env` to your app's name.
