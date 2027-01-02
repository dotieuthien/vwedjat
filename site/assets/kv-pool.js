// Follow one stream through a four-chunk window.
document.addEventListener("DOMContentLoaded", () => {
  const root = document.querySelector("[data-memory]");
  if (!root) return;
  const find = key => root.querySelector("[data-" + key + "]");
  const vi = document.documentElement.lang === "vi";
  const words = ["meet", "me", "at", "noon", "by", "the", "old", "bridge", "in", "town"];
  const capacity = 4;
  const play = find("play");
  const slider = find("position");
  slider.max = words.length;
  const notes = words.map((_, i) => {
    const note = document.createElement("span");
    const n = i + 1, first = i - capacity + 1;
    if (vi) {
      if (!i) note.textContent = "A1 mở đầu luồng. Encoder lưu key và value của nó.";
      else if (i < capacity) note.textContent = "A" + n + " vào cache. Cache đang giữ " + n + " trên " + capacity + " chunk.";
      else note.textContent = "A" + n + " dùng A" + first + " đến A" + i + ". Cửa sổ trượt tới và bỏ A" + first + ".";
    } else if (!i) note.textContent = "A1 starts the stream. The encoder saves its keys and values.";
    else if (i < capacity) note.textContent = "A" + n + " joins the cache. It now holds " + n + " of " + capacity + " chunks.";
    else note.textContent = "A" + n + " uses A" + first + " through A" + i + ". The window slides forward and drops A" + first + ".";
    return note;
  });
  // Stack the notes so line wrapping never moves the rest of the page.
  find("reason").replaceChildren(...notes);

  let playing = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let step = playing ? 0 : capacity;
  let timer;
  function frame(i) {
    const chip = document.createElement("span");
    chip.classList.toggle("picked", i === step);
    chip.textContent = "A" + (i + 1);
    const word = document.createElement("b");
    word.textContent = "“" + words[i] + "”";
    chip.append(word);
    return chip;
  }

  function render() {
    slider.value = step + 1;
    find("step").textContent = "Chunk " + (step + 1) + (vi ? " trên " : " of ") + words.length;
    const history = words.map((_, i) => i).slice(Math.max(0, step - capacity), step);
    find("old").replaceChildren(...history.map(frame));
    if (!history.length) {
      const empty = document.createElement("span");
      empty.className = "empty";
      empty.textContent = vi ? "Trống" : "Empty";
      find("old").append(empty);
    }
    find("new").replaceChildren(frame(step));
    find("saved").replaceChildren(...history.concat(step).slice(-capacity).map(frame));
    notes.forEach((note, i) => { note.style.visibility = i === step ? "visible" : "hidden"; });
  }

  function updatePlayback() {
    clearInterval(timer);
    play.textContent = playing ? (vi ? "Tạm dừng" : "Pause") : (vi ? "Phát" : "Play");
    if (playing && !document.hidden) {
      timer = setInterval(() => {
        step = (step + 1) % words.length;
        render();
      }, 3200);
    }
  }

  play.addEventListener("click", () => {
    playing = !playing;
    updatePlayback();
  });
  slider.addEventListener("input", () => {
    playing = false;
    step = slider.valueAsNumber - 1;
    updatePlayback();
    render();
  });
  document.addEventListener("visibilitychange", updatePlayback);
  render();
  updatePlayback();
});
