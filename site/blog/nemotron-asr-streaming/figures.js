// The animated figure of the post; the player and the example are in assets/blog.js.
// Text events of the example as recorded from the server with 256 sessions open:
// [seconds after the first audio, text]. The audio is committed at 6.625 s.
document.addEventListener("DOMContentLoaded", () => VwBlog.example().then((audio) => {
  const { VI, animate, wave, INK, MUTED, RED, BLUE, YELLOW } = VwBlog;
  const TEXT = [[0.910, "After"], [1.314, " ear"], [1.608, "ly"], [1.910, " nightfall"], [2.209, ", the"], [2.511, " yellow"],
    [2.905, " lamps"], [3.210, " would"], [3.510, " light up"], [3.809, " here"], [4.112, " and there"], [4.810, ", the"],
    [5.110, " squali"], [5.408, "d quar"], [5.710, "ter of the"], [6.106, " bro"], [6.407, "ffles"]];
  const END = 6.625, FINAL = 6.630, FIRST = 0.256, STEP = 0.32, CONTEXT = 4.48;
  const x0 = 92, x1 = 744, sx = (s) => x0 + s / END * (x1 - x0);
  const edge = (k) => k < 0 ? 0 : Math.min(FIRST + k * STEP, END);  // audio at which chunk k is complete
  const received = (now) => Math.min(Math.floor(now / 0.1 + 1e-6) * 0.1 + (now >= END ? 0.1 : 0), END);
  const chunks = (s) => s + 1e-6 >= END ? 21 : Math.max(0, Math.floor((s - FIRST) / STEP + 1e-6) + 1);
  const at = (frame) => frame * 0.05;

  animate({ id: "stream-anim", w: 760, h: 316, frames: 150, ms: 50, still: 100,
    label: (frame) => Math.min(at(frame), END).toFixed(2) + (VI ? " s audio" : " s of audio"),
    draw(ctx, frame, font) {
      const now = at(frame), got = received(now), done = chunks(got);
      const row = (name, y) => { font(12); ctx.fillStyle = MUTED; ctx.textAlign = "right"; ctx.fillText(name, x0 - 10, y); };
      // the audio, what has not arrived yet in grey
      row("audio", 54); ctx.lineWidth = 1;
      ctx.strokeStyle = "#d9d5cd"; wave(ctx, audio, 0, audio.n, x0, x1, 50, 40);
      ctx.save(); ctx.beginPath(); ctx.rect(x0, 0, sx(got) - x0, 100); ctx.clip();
      ctx.strokeStyle = INK; wave(ctx, audio, 0, audio.n, x0, x1, 50, 40); ctx.restore();
      // the packets
      row(VI ? "gói" : "packets", 118); row("100 ms", 133);
      for (let p = 0; p * 0.1 < END - 1e-6; ++p) {
        const a = sx(p * 0.1), b = sx(Math.min((p + 1) * 0.1, END));
        ctx.fillStyle = (p + 1) * 0.1 <= got + 1e-6 || got >= END ? "#8f8a82" : "#ece9e4"; ctx.fillRect(a + 0.7, 110, b - a - 1.4, 20);
      }
      // the chunks, and the context the newest one sees
      row(VI ? "chunk" : "chunks", 172); row("320 ms", 187);
      if (done > 0) {
        const c = edge(done - 2), from = Math.max(0, c - CONTEXT);
        ctx.fillStyle = YELLOW; ctx.fillRect(sx(from), 158, sx(c) - sx(from), 38);
        font(12); ctx.fillStyle = INK; ctx.textAlign = "left";
        if (c - from > 1.6) ctx.fillText(VI ? "ngữ cảnh trong cache" : "cached context", sx(from) + 2, 212);
      }
      for (let k = 0; k <= 20; ++k) {
        const a = sx(edge(k - 1)), b = sx(edge(k));
        ctx.fillStyle = k === done - 1 ? RED : k < done ? BLUE : "#ece9e4"; ctx.fillRect(a + 0.8, 164, b - a - 1.6, 26);
      }
      // the text
      row(VI ? "văn bản" : "text", 258);
      const said = TEXT.filter((e) => e[0] <= now), last = said.length ? said[said.length - 1] : null;
      font(16); ctx.textAlign = "left";
      let x = x0, y = 246;
      for (const e of said) {
        const w = ctx.measureText(e[1]).width;
        if (x + w > x1 && e[1][0] === " ") { x = x0; y += 24; }
        ctx.fillStyle = e === last && now < FINAL ? RED : INK;
        ctx.fillText(x === x0 ? e[1].trimStart() : e[1], x, y); x += w;
      }
      font(12); ctx.fillStyle = MUTED;
      if (now >= FINAL) ctx.fillText(VI ? "kết quả cuối, 5 ms sau khi hết audio" : "final, 5 ms after the end of the audio", x0, 300);
      else if (last) ctx.fillText((VI ? "văn bản mới nhất ở " : "latest text at ") + last[0].toFixed(2) + " s", x0, 300);
      else ctx.fillText(VI ? "chưa có văn bản" : "no text yet", x0, 300);
    } });
}));
