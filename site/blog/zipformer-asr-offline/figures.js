// The animated figure of the post; the player and the example are in assets/blog.js.
document.addEventListener("DOMContentLoaded", () => VwBlog.example().then((audio) => {
  const { VI, animate, wave, INK, MUTED, RED, YELLOW } = VwBlog;

  // a 25 ms window over the waveform, and the features up to it
  const D = audio;
  animate({ id: "fbank-anim", w: 760, h: 480, frames: D.T, ms: 70, still: 330,
    label: (frame) => "frame " + frame + (VI ? " trên " : " of ") + D.T,
    draw(ctx, frame, font) {
      const T = D.T, M = D.mels, hop = D.hop, len = D.frame, sr = D.sr;
      const start = frame * hop + hop / 2 - len / 2;          // first sample of the window
      const centre = start + len / 2;

      // A: 200 ms of audio around the window
      const ax0 = 60, ax1 = 740, ay0 = 52, ay1 = 172, span = 0.2 * sr;
      const s0 = centre - span / 2, px = (s) => ax0 + (s - s0) / span * (ax1 - ax0);
      font(15); ctx.fillStyle = INK; ctx.textAlign = "left";
      ctx.fillText((VI ? "dạng sóng quanh frame " : "waveform around frame ") + frame + "  (" + (frame * 10) + " ms)", ax0, 22);
      const mid = (ay0 + ay1) / 2, amp = (ay1 - ay0) / 2 - 6;
      // previous window, dashed, and the current one
      if (frame > 0) {
        ctx.setLineDash([4, 3]); ctx.strokeStyle = MUTED; ctx.lineWidth = 1;
        ctx.strokeRect(px(start - hop), ay0, px(start - hop + len) - px(start - hop), ay1 - ay0);
        ctx.setLineDash([]);
      }
      ctx.fillStyle = YELLOW; ctx.fillRect(px(start), ay0, px(start + len) - px(start), ay1 - ay0);
      ctx.strokeStyle = RED; ctx.lineWidth = 1.6; ctx.strokeRect(px(start), ay0, px(start + len) - px(start), ay1 - ay0);
      ctx.strokeStyle = INK; ctx.lineWidth = 1;
      wave(ctx, D, s0, span, ax0, ax1, mid, amp);
      // labels: window above, step below
      font(14, "italic"); ctx.fillStyle = RED; ctx.textAlign = "center";
      ctx.fillText(VI ? "cửa sổ: 25 ms = 400 mẫu" : "window: 25 ms = 400 samples", (px(start) + px(start + len)) / 2, ay0 - 8);
      if (frame > 0) {
        const y = ay1 + 16;
        ctx.strokeStyle = INK; ctx.lineWidth = 1; ctx.beginPath();
        ctx.moveTo(px(start - hop), y); ctx.lineTo(px(start), y);
        ctx.moveTo(px(start - hop), y - 4); ctx.lineTo(px(start - hop), y + 4);
        ctx.moveTo(px(start), y - 4); ctx.lineTo(px(start), y + 4); ctx.stroke();
        ctx.fillStyle = INK; ctx.textAlign = "right";
        ctx.fillText(VI ? "bước: 10 ms = 160 mẫu" : "shift: 10 ms = 160 samples", px(start - hop) - 6, y + 5);
      }

      // B: the features so far
      const bx0 = 60, bx1 = 600, by0 = 236, by1 = 446, cw = (bx1 - bx0) / T, rh = (by1 - by0) / M;
      font(15); ctx.fillStyle = INK; ctx.textAlign = "left";
      ctx.fillText((VI ? "đặc trưng log-Mel: [" : "log-Mel features: [") + (frame + 1) + ", 80]", bx0, by0 - 12);
      ctx.fillStyle = "#f0eeeb"; ctx.fillRect(bx0, by0, bx1 - bx0, by1 - by0);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(D.image, 0, 0, frame + 1, M, bx0, by0, (frame + 1) * cw, by1 - by0);
      const cx = bx0 + (frame + 0.5) * cw;
      ctx.strokeStyle = RED; ctx.lineWidth = 1.6; ctx.strokeRect(bx0 + frame * cw - 1, by0 - 1, cw + 2, by1 - by0 + 2);
      // link from the window to its column
      ctx.strokeStyle = RED; ctx.lineWidth = 1; ctx.beginPath();
      ctx.moveTo((px(start) + px(start + len)) / 2, ay1);
      ctx.bezierCurveTo((px(start) + px(start + len)) / 2, ay1 + 40, cx, by0 - 50, cx, by0 - 2); ctx.stroke();
      // axes
      font(13); ctx.fillStyle = MUTED; ctx.textAlign = "right";
      for (const b of [0, 20, 40, 60, 79]) {
        ctx.fillText(b === 0 || b === 79 ? D.band_hz[b] + " Hz" : D.band_hz[b] + "", bx0 - 6, by1 - (b + 0.5) * rh + 4);
      }
      ctx.textAlign = "center";
      for (let s = 0; s <= 6; ++s) ctx.fillText(s + " s", bx0 + s * 100 * cw, by1 + 18);

      // C: this frame's 80 values, as bars on the same rows
      const qx0 = 620, qx1 = 740;
      font(15); ctx.fillStyle = INK; ctx.textAlign = "left";
      ctx.fillText(VI ? "80 dải tần" : "80 bands", qx0, by0 - 12);
      for (let b = 0; b < M; ++b) {
        const v = D.fbank[frame * M + b], y = by1 - (b + 1) * rh;
        ctx.fillStyle = "rgb(" + D.lut[3 * v] + "," + D.lut[3 * v + 1] + "," + D.lut[3 * v + 2] + ")";
        ctx.fillRect(qx0, y + 0.3, (qx1 - qx0) * v / 255, Math.max(rh - 0.6, 0.8));
      }
      ctx.strokeStyle = MUTED; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(qx0, by0); ctx.lineTo(qx0, by1); ctx.stroke();
      font(13); ctx.fillStyle = MUTED; ctx.textAlign = "left";
      ctx.fillText(VI ? "thấp" : "low", qx0, by1 + 18); ctx.textAlign = "right"; ctx.fillText(VI ? "cao" : "high", qx1, by1 + 18);
    } });
}));
