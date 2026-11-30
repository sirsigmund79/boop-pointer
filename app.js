/* BoopPointer: click anywhere, a dog's nose appears under your finger.
 * Vanilla ES2020, no dependencies, no build step. */
(() => {
  'use strict';

  // ---------------------------------------------------------------------------
  // Config
  // ---------------------------------------------------------------------------
  // The real dataset lives in noses.json. If it's missing or empty, fall back
  // to the bundled synthetic demo set so the toy still works out of the box.
  const MANIFEST_URLS = ['noses.json', 'demo/noses.json'];

  // Every boop is a fresh crop: the photo is zoomed and shifted so the nose
  // lands under the cursor. Like PointerPointer, we'd rather zoom into a photo
  // (a little soft) than miss the target, so any photo can serve many spots.
  // MAX_ZOOM: how far past plain "cover" scale we may go.
  // MAX_UPSCALE: hard cap on CSS px per source px, so tiny/low-res photos
  // don't turn into mush (never applied below cover scale).
  const MAX_ZOOM = 3.2;
  const MAX_UPSCALE = 3;
  // Score = alignment error (fraction of the viewport diagonal)
  //       + ZOOM_PENALTY per unit of zoom past cover
  //       + BLUR_PENALTY per unit of upscaling past SOFT_UPSCALE.
  // An exact match always beats a near miss, but between exact matches we
  // prefer the one showing more of the photo at better sharpness.
  const ZOOM_PENALTY = 0.03;
  const SOFT_UPSCALE = 1.5;
  const BLUR_PENALTY = 0.03;
  // Candidates scoring within this much of the best one are picked at random,
  // so repeated clicks on the same spot show some variety.
  const TIE_WINDOW = 0.012;
  const TIE_MAX = 5;
  // Recently shown photos get a soft penalty; the very last one is excluded.
  const RECENT_SIZE = 6;
  const RECENT_PENALTY = 0.02;

  const STORAGE_COUNT = 'booppointer.count';
  const STORAGE_MUTED = 'booppointer.muted';

  // ---------------------------------------------------------------------------
  // DOM
  // ---------------------------------------------------------------------------
  const stage = document.getElementById('stage');
  const intro = document.getElementById('intro');
  const hud = document.getElementById('hud');
  const countEl = document.getElementById('count');
  const muteBtn = document.getElementById('mute');
  const creditEl = document.getElementById('credit');

  // ---------------------------------------------------------------------------
  // State
  // ---------------------------------------------------------------------------
  const state = {
    entries: [],
    recent: [], // base image keys, most recent last
    current: null, // { entry, nx, ny } where nx/ny = click as fraction of viewport
    currentImg: null,
    token: 0,
    count: readNumber(STORAGE_COUNT, 0),
    muted: readString(STORAGE_MUTED, '0') === '1',
    audio: null,
    prefetched: new Map(), // file -> HTMLImageElement
    dims: new Map(), // file -> {w, h} learned at load time for entries lacking w/h
  };

  // ---------------------------------------------------------------------------
  // Storage helpers (storage may be unavailable in private modes)
  // ---------------------------------------------------------------------------
  function readString(key, fallback) {
    try {
      const v = localStorage.getItem(key);
      return v === null ? fallback : v;
    } catch {
      return fallback;
    }
  }
  function readNumber(key, fallback) {
    const n = parseInt(readString(key, ''), 10);
    return Number.isFinite(n) ? n : fallback;
  }
  function write(key, value) {
    try {
      localStorage.setItem(key, String(value));
    } catch {
      /* ignore */
    }
  }

  // ---------------------------------------------------------------------------
  // Manifest loading
  // ---------------------------------------------------------------------------
  async function loadManifest() {
    for (const url of MANIFEST_URLS) {
      try {
        const res = await fetch(url, { cache: 'no-cache' });
        if (!res.ok) continue;
        const data = await res.json();
        const entries = normalizeEntries(data, url);
        if (entries.length) return entries;
      } catch {
        /* try next */
      }
    }
    return [];
  }

  function normalizeEntries(data, manifestUrl) {
    if (!Array.isArray(data)) return [];
    // Resolve file paths relative to the manifest that listed them.
    const base = new URL(manifestUrl, location.href);
    return data
      .filter(
        (e) =>
          e &&
          typeof e.file === 'string' &&
          Number.isFinite(e.x) &&
          Number.isFinite(e.y) &&
          e.x >= 0 &&
          e.x <= 1 &&
          e.y >= 0 &&
          e.y <= 1
      )
      .map((e) => ({
        ...e,
        src: new URL(e.file, base).href,
        key: baseKey(e.file),
        w: Number(e.w) > 0 ? Number(e.w) : 0,
        h: Number(e.h) > 0 ? Number(e.h) : 0,
      }));
  }

  // "images/foo_flip.webp" and "images/foo.webp" count as the same photo for
  // the "don't repeat" rule; a mirrored copy right after the original is lame.
  function baseKey(file) {
    return file.replace(/_flip(\.[a-z0-9]+)$/i, '$1');
  }

  // ---------------------------------------------------------------------------
  // Alignment math
  // ---------------------------------------------------------------------------
  // Lays the image out like object-fit: cover, then shifts (and if necessary
  // zooms a little) so the nose pixel lands exactly on (cx, cy) without ever
  // exposing the background at the edges.
  function layoutFor(entry, vw, vh, cx, cy) {
    const dims = entry.w ? entry : state.dims.get(entry.src);
    if (!dims || !dims.w) return null;
    const w = dims.w;
    const h = dims.h;
    const nx = entry.x * w; // nose position in natural pixels
    const ny = entry.y * h;

    const cover = Math.max(vw / w, vh / h);
    let s = cover;
    // The image must extend at least cx left of the nose, vw - cx right of it,
    // and likewise vertically. Each constraint gives a minimum scale.
    if (nx > 0) s = Math.max(s, cx / nx);
    if (w - nx > 0) s = Math.max(s, (vw - cx) / (w - nx));
    if (ny > 0) s = Math.max(s, cy / ny);
    if (h - ny > 0) s = Math.max(s, (vh - cy) / (h - ny));
    s = Math.min(s, Math.max(cover, Math.min(cover * MAX_ZOOM, MAX_UPSCALE)));

    const W = w * s;
    const H = h * s;
    // Ideal offset puts the nose under the cursor; clamp so no gaps show.
    const left = clamp(cx - nx * s, vw - W, 0);
    const top = clamp(cy - ny * s, vh - H, 0);
    const err = Math.hypot(left + nx * s - cx, top + ny * s - cy);
    return { W, H, left, top, err, zoom: s / cover, upscale: s };
  }

  function clamp(v, lo, hi) {
    return Math.min(hi, Math.max(lo, v));
  }

  function score(entry, vw, vh, cx, cy, diag) {
    const lay = layoutFor(entry, vw, vh, cx, cy);
    let s;
    if (lay) {
      s =
        lay.err / diag +
        ZOOM_PENALTY * (lay.zoom - 1) +
        BLUR_PENALTY * Math.max(0, lay.upscale - SOFT_UPSCALE);
    } else {
      // Unknown dimensions: fall back to plain normalized distance.
      s = Math.hypot(entry.x - cx / vw, entry.y - cy / vh) * 1.5;
    }
    const r = state.recent.indexOf(entry.key);
    if (r !== -1) s += RECENT_PENALTY * ((r + 1) / state.recent.length);
    return s;
  }

  function rank(cx, cy) {
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const diag = Math.hypot(vw, vh);
    const last = state.recent[state.recent.length - 1];
    const ranked = [];
    for (const e of state.entries) {
      if (e.key === last && state.entries.length > 1) continue;
      ranked.push({ e, s: score(e, vw, vh, cx, cy, diag) });
    }
    ranked.sort((a, b) => a.s - b.s);
    return ranked;
  }

  function pick(cx, cy) {
    const ranked = rank(cx, cy);
    if (!ranked.length) return null;
    const best = ranked[0].s;
    const pool = [];
    for (const r of ranked) {
      if (r.s > best + TIE_WINDOW || pool.length >= TIE_MAX) break;
      pool.push(r.e);
    }
    return pool[(Math.random() * pool.length) | 0];
  }

  // ---------------------------------------------------------------------------
  // Image loading
  // ---------------------------------------------------------------------------
  function loadImage(src) {
    let img = state.prefetched.get(src);
    if (!img) {
      img = new Image();
      img.decoding = 'async';
      img.src = src;
      remember(src, img);
    }
    return img
      .decode()
      .catch(() =>
        // decode() can reject for reasons other than a broken file (e.g. the
        // element was reused); fall back to the load event.
        img.complete && img.naturalWidth
          ? undefined
          : new Promise((resolve, reject) => {
              img.addEventListener('load', resolve, { once: true });
              img.addEventListener('error', reject, { once: true });
            })
      )
      .then(() => img);
  }

  function remember(src, img) {
    state.prefetched.set(src, img);
    if (state.prefetched.size > 40) {
      const oldest = state.prefetched.keys().next().value;
      state.prefetched.delete(oldest);
    }
  }

  // Warm the cache with the likely winners for wherever the pointer hovers.
  let prefetchTimer = 0;
  function schedulePrefetch(cx, cy) {
    if (prefetchTimer || !state.entries.length) return;
    prefetchTimer = window.setTimeout(() => {
      prefetchTimer = 0;
      const ranked = rank(cx, cy);
      for (let i = 0; i < Math.min(3, ranked.length); i++) {
        const src = ranked[i].e.src;
        if (!state.prefetched.has(src)) {
          const img = new Image();
          img.decoding = 'async';
          img.src = src;
          remember(src, img);
        }
      }
    }, 120);
  }

  // ---------------------------------------------------------------------------
  // Rendering
  // ---------------------------------------------------------------------------
  function place(img, entry, cx, cy) {
    const lay = layoutFor(entry, window.innerWidth, window.innerHeight, cx, cy);
    if (!lay) return;
    img.style.width = `${lay.W}px`;
    img.style.height = `${lay.H}px`;
    img.style.left = `${lay.left}px`;
    img.style.top = `${lay.top}px`;
    // Pop animation scales around the nose, so the nose itself never moves.
    img.style.transformOrigin = `${cx - lay.left}px ${cy - lay.top}px`;
  }

  async function show(entry, cx, cy) {
    const token = ++state.token;
    let img;
    try {
      img = await loadImage(entry.src);
    } catch {
      // Broken file: drop it from the pool and try the next best.
      state.entries = state.entries.filter((e) => e.src !== entry.src);
      state.prefetched.delete(entry.src);
      if (token === state.token) {
        const next = pick(cx, cy);
        if (next) show(next, cx, cy);
      }
      return;
    }
    if (token !== state.token) return; // a newer boop superseded this one

    if (!entry.w) state.dims.set(entry.src, { w: img.naturalWidth, h: img.naturalHeight });

    // Use the already-decoded element directly (no flash), and drop it from
    // the cache so a later boop on the same photo gets its own element and
    // the pop animation restarts.
    state.prefetched.delete(entry.src);
    const el = img;
    el.className = 'photo';
    el.alt = entry.credit ? `A dog, photo by ${entry.credit}` : 'A dog';
    el.draggable = false;
    place(el, entry, cx, cy);
    stage.appendChild(el);

    const prev = state.currentImg;
    state.currentImg = el;
    state.current = { entry, nx: cx / window.innerWidth, ny: cy / window.innerHeight };
    if (prev) window.setTimeout(() => prev.remove(), 140);

    updateCredit(entry);
  }

  function updateCredit(entry) {
    if (!entry.credit) {
      creditEl.hidden = true;
      return;
    }
    const via = entry.source ? ` / ${entry.source}` : '';
    const lic = entry.license ? ` (${entry.license})` : '';
    creditEl.textContent = `Photo: ${entry.credit}${via}${lic}`;
    const url = entry.credit_url || entry.source_url;
    if (url) creditEl.href = url;
    else creditEl.removeAttribute('href');
    creditEl.hidden = false;
  }

  function ripple(cx, cy) {
    const r = document.createElement('div');
    r.className = 'ripple';
    r.style.left = `${cx}px`;
    r.style.top = `${cy}px`;
    r.addEventListener('animationend', () => r.remove(), { once: true });
    stage.appendChild(r);
  }

  // ---------------------------------------------------------------------------
  // Sound: a soft synthesized "boop" (sine sweep 320Hz -> 140Hz over 90ms)
  // ---------------------------------------------------------------------------
  function boopSound() {
    if (state.muted) return;
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;
    try {
      if (!state.audio) state.audio = new AC();
      const ctx = state.audio;
      if (ctx.state === 'suspended') ctx.resume();
      const t = ctx.currentTime;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(320, t);
      osc.frequency.exponentialRampToValueAtTime(140, t + 0.09);
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.exponentialRampToValueAtTime(0.35, t + 0.006);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.13);
      osc.connect(gain).connect(ctx.destination);
      osc.start(t);
      osc.stop(t + 0.14);
    } catch {
      /* audio is a nice-to-have */
    }
  }

  // ---------------------------------------------------------------------------
  // HUD
  // ---------------------------------------------------------------------------
  function renderCount() {
    countEl.textContent = state.count.toLocaleString();
  }

  function renderMute() {
    muteBtn.textContent = state.muted ? 'Unmute' : 'Mute';
    muteBtn.setAttribute('aria-pressed', String(state.muted));
  }

  muteBtn.addEventListener('click', () => {
    state.muted = !state.muted;
    write(STORAGE_MUTED, state.muted ? '1' : '0');
    renderMute();
  });

  // Keep HUD interactions from booping.
  hud.addEventListener('pointerdown', (ev) => ev.stopPropagation());

  // ---------------------------------------------------------------------------
  // Interaction
  // ---------------------------------------------------------------------------
  function boop(cx, cy) {
    ripple(cx, cy);
    boopSound();
    if (!state.entries.length) return;

    const entry = pick(cx, cy);
    if (!entry) return;

    intro.classList.add('is-hidden');
    state.recent.push(entry.key);
    if (state.recent.length > RECENT_SIZE) state.recent.shift();
    state.count += 1;
    write(STORAGE_COUNT, state.count);
    renderCount();
    show(entry, cx, cy);
  }

  stage.addEventListener('pointerdown', (ev) => {
    if (ev.button !== 0) return;
    stage.classList.add('is-poking');
    boop(ev.clientX, ev.clientY);
  });

  const stopPoke = () => stage.classList.remove('is-poking');
  window.addEventListener('pointerup', stopPoke);
  window.addEventListener('pointercancel', stopPoke);
  window.addEventListener('blur', stopPoke);

  stage.addEventListener('pointermove', (ev) => {
    if (ev.pointerType === 'mouse') schedulePrefetch(ev.clientX, ev.clientY);
  });

  // Keyboard: Space / Enter boops at a random spot.
  window.addEventListener('keydown', (ev) => {
    if (ev.target !== document.body) return;
    if (ev.key !== ' ' && ev.key !== 'Enter') return;
    ev.preventDefault();
    const pad = 40;
    boop(
      pad + Math.random() * Math.max(1, window.innerWidth - 2 * pad),
      pad + Math.random() * Math.max(1, window.innerHeight - 2 * pad)
    );
  });

  // Prevent the long-press context menu on touch devices.
  stage.addEventListener('contextmenu', (ev) => ev.preventDefault());

  // Re-align the current photo when the window changes shape.
  let resizeRaf = 0;
  window.addEventListener('resize', () => {
    if (resizeRaf) return;
    resizeRaf = requestAnimationFrame(() => {
      resizeRaf = 0;
      if (!state.current || !state.currentImg) return;
      const { entry, nx, ny } = state.current;
      place(state.currentImg, entry, nx * window.innerWidth, ny * window.innerHeight);
    });
  });

  // ---------------------------------------------------------------------------
  // Boot
  // ---------------------------------------------------------------------------
  renderCount();
  renderMute();
  loadManifest().then((entries) => {
    state.entries = entries;
    if (!entries.length) {
      intro.textContent = 'No snoots found yet. Run fetch_and_tag.py to build noses.json (see README).';
    }
  });
})();
