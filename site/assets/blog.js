// The animated figures of the posts: a canvas with a play button and a slider, and the
// utterance the posts use as their example. A figure is <canvas id="X"> with
// <button id="X-play">, <input id="X-frame"> and <span id="X-label">.
const VwBlog = (function () {
  const FONT = "Montserrat, Helvetica, Arial, sans-serif";
  const VI = document.documentElement.lang === "vi";
  const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // o: { id, w, h, frames, ms, still, draw(ctx, frame, font), label(frame) }: draws frame
  // after frame while the figure is on screen; `still` is the frame without motion.
  function animate(o) {
    const el = (suffix) => document.getElementById(o.id + suffix);
    const canvas = el(""), play = el("-play"), slider = el("-frame"), label = el("-label");
    const ctx = canvas.getContext("2d"), dpr = window.devicePixelRatio || 1;
    const font = (size, style) => { ctx.font = (style || "") + " " + size + "px " + FONT; };
    canvas.width = o.w * dpr; canvas.height = o.h * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    slider.max = o.frames - 1;
    let frame = still ? o.still : 0, playing = !still, visible = true, last = 0;
    const show = () => {
      ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, o.w, o.h);
      o.draw(ctx, frame, font);
      slider.value = frame; label.textContent = o.label(frame); play.textContent = playing ? (VI ? "Tạm dừng" : "Pause") : (VI ? "Phát" : "Play");
    };
    play.addEventListener("click", () => { playing = !playing; show(); });
    slider.addEventListener("input", () => { frame = +slider.value; playing = false; show(); });
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; }).observe(canvas);
    (function tick(now) {
      if (playing && visible && now - last >= o.ms) { last = now; frame = (frame + 1) % o.frames; show(); }
      requestAnimationFrame(tick);
    })(0);
    show();
  }

  // the example: { n, sr, T, mels, frame, hop, band_hz, wave (Int8Array), fbank, lut, image (T x mels canvas) }
  let audio = null;
  function example() {
    const bytes = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
    audio = audio || Promise.all([
      fetch((document.body.dataset.root || "") + "assets/blog-example.json").then((r) => r.json()),
      document.fonts ? document.fonts.load("15px Montserrat", VI ? "aắđ" : "a").catch(() => {}) : null,
    ]).then(([d]) => {
      d.wave = new Int8Array(bytes(d.wave).buffer); d.fbank = bytes(d.fbank); d.lut = bytes(d.lut);
      d.image = document.createElement("canvas"); d.image.width = d.T; d.image.height = d.mels;
      const c = d.image.getContext("2d"), px = c.createImageData(d.T, d.mels);
      for (let t = 0; t < d.T; ++t) for (let b = 0; b < d.mels; ++b) {
        const v = 3 * d.fbank[t * d.mels + b];
        px.data.set([d.lut[v], d.lut[v + 1], d.lut[v + 2], 255], ((d.mels - 1 - b) * d.T + t) * 4);  // low bands at the bottom
      }
      c.putImageData(px, 0, 0);
      return d;
    });
    return audio;
  }

  // samples [s0, s0 + span) between x0 and x1, as a min-max line per pixel
  function wave(ctx, d, s0, span, x0, x1, mid, amp) {
    ctx.beginPath();
    for (let x = x0; x <= x1; ++x) {
      const a = Math.floor(s0 + (x - x0) / (x1 - x0) * span), b = Math.floor(s0 + (x + 1 - x0) / (x1 - x0) * span);
      let lo = 0, hi = 0;
      for (let s = Math.max(a, 0); s <= Math.min(b, d.n - 1); ++s) { lo = Math.min(lo, d.wave[s] / 127); hi = Math.max(hi, d.wave[s] / 127); }
      ctx.moveTo(x + 0.5, mid - hi * amp); ctx.lineTo(x + 0.5, mid - lo * amp + 0.5);
    }
    ctx.stroke();
  }
  return { VI, animate, example, wave, INK: "#141414", MUTED: "#6b6b6b", RED: "#c8102e", BLUE: "#1f5fa8", GRID: "#e4e0d8", YELLOW: "rgba(245,196,0,0.28)" };
})();
