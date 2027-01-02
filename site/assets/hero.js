// The hero of the home page: a field of small marks that gathers into the vwedjat eye. The eye
// blinks, and each blink sends a ripple through the field.
(function () {
  const canvas = document.getElementById("eye"), ctx = canvas.getContext("2d");
  const pause = document.querySelector("[data-pause]"), still = matchMedia("(prefers-reduced-motion: reduce)");
  // the field is 560 high, in cells of 8 x 16, with x = 0 in its middle
  const H = 560, IRIS_X = 132, IRIS_Y = 190, LID = 250, GATHER = 1.6, BLINK = 5;   // seconds
  const ease = (v) => { v = Math.max(0, Math.min(1, v)); return v * v * (3 - 2 * v); };
  const rnd = (a, b) => { const v = Math.sin(a * 127.1 + b * 311.7) * 43758.5453; return v - Math.floor(v); };
  const ink = {};     // column: [top, bottom, top, bottom, ...] of the logo there
  let clock = 0, last = 0, frame = 0, playing = !still.matches, visible = true;

  function draw() {
    const dpr = Math.min(devicePixelRatio || 1, 2), scale = canvas.clientHeight / H, half = canvas.clientWidth / scale / 2;
    canvas.width = canvas.clientWidth * dpr; canvas.height = canvas.clientHeight * dpr;
    ctx.setTransform(dpr * scale, 0, 0, dpr * scale, half * dpr * scale, 0);
    const grey = new Path2D(), red = new Path2D();
    const mark = (path, x, y0, y1) => { path.moveTo(x, y0); path.lineTo(x, y1); };

    const since = (clock + BLINK - 3) % BLINK, open = Math.min(1, Math.abs(since - 0.16) / 0.16) * 0.94 + 0.06;
    for (let c = Math.floor(-half / 8); c * 8 < half; ++c) {
      const x = c * 8 + 4, runs = ink[c] || [];
      for (let k = 0; k < runs.length; k += 2) {
        // in a blink, what is under the brow and above the lower lid comes down on it
        const lid = (y) => c >= -15 && k > 0 && y < LID ? LID - (LID - y) * open : y;
        for (let y = runs[k]; y < runs[k + 1];) {
          const cut = (Math.floor(y / 16) + 1) * 16, end = cut >= runs[k + 1] - 3;
          const gap = 2.2 + 1.5 * Math.sin(c * 0.26 - clock * 4.5 + rnd(c, cut) * 1.4);
          const off = (1 - ease(clock / GATHER * 1.7 - rnd(c, cut) * 0.7)) * (rnd(cut, c) - 0.5) * H;
          mark(red, x, lid(y) + off, lid(Math.max(y, end ? runs[k + 1] : cut - gap)) + off);
          y = end ? runs[k + 1] : cut;
        }
      }
      for (let y = 8; y < H; y += 16) {
        const d = Math.hypot(x - IRIS_X, y - IRIS_Y), ripple = clock > 3 ? Math.exp(-(((d - since * 420) / 70) ** 2)) : 0;
        const h = 0.8 + rnd(c, y) * 4.2 * (1 - ripple) + 5.8 * ripple;
        if (!runs.some((top, k) => k % 2 === 0 && y + h > top - 4 && y - h < runs[k + 1] + 4)) mark(grey, x, y - h, y + h);
      }
    }
    ctx.strokeStyle = "#8c8c8c"; ctx.lineWidth = Math.max(1.6, 0.9 / scale); ctx.stroke(grey);
    ctx.strokeStyle = "#c8102e"; ctx.lineWidth = 5.4; ctx.stroke(red);
  }

  function tick(now) {
    frame = requestAnimationFrame(tick);
    if (now - last < 30) return;
    clock += Math.min((now - last) / 1000, 0.1); last = now;
    draw();
  }
  function run() {
    cancelAnimationFrame(frame);
    pause.textContent = playing ? pause.dataset.pause : pause.dataset.play;
    if (!playing) clock = 2;      // paused or without motion: the whole eye, open
    draw();
    if (playing && visible) frame = requestAnimationFrame(tick);
  }
  pause.addEventListener("click", () => { playing = !playing; run(); });
  still.addEventListener("change", () => { playing = !still.matches; run(); });

  const logo = new Image();
  logo.onload = () => {
    const c = document.createElement("canvas"), g = c.getContext("2d", { willReadFrequently: true });
    c.width = 720; c.height = H;
    g.drawImage(logo, 8, -67, 715, 715);
    for (let x = 4; x < 720; x += 8) {
      const a = g.getImageData(x, 0, 1, H).data, runs = ink[(x - 364) / 8] = [];
      for (let y = 0; y < H; ++y) if ((a[y * 4 + 3] > 127) !== (runs.length % 2 === 1)) runs.push(y);
    }
    new ResizeObserver(draw).observe(canvas);
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; run(); }).observe(canvas);
  };
  logo.src = canvas.dataset.logo;
})();
