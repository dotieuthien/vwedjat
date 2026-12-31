// vwedjat site: the shared header, footer and user-guide menu (edit DOCS below to add a
// page), copy buttons on code blocks, an article's table of contents, and
// the math and code rendering of the libraries a page loads.
//
// A page sets <body data-root="../"> (the path to the site root) and, for the user guide,
// data-doc="server" (its id in DOCS); it holds <header data-site-header>,
// <footer data-site-footer> and, in the guide, <aside data-docs-nav>.

const DOCS = [
  { section: "Getting started", pages: [
    { id: "intro", title: "Introduction", path: "docs/" },
    { id: "installation", title: "Installation", path: "docs/installation/" },
  ] },
  { section: "Using vwedjat", pages: [
    { id: "cli", title: "Command line", path: "docs/cli/" },
    { id: "server", title: "OpenAI-compatible server", path: "docs/server/" },
    { id: "models", title: "Models", path: "docs/models/", children: [
      { id: "nemotron", title: "Nemotron", path: "docs/models/nemotron/" },
      { id: "zipformer", title: "Zipformer", path: "docs/models/zipformer/" },
      { id: "cohere-transcribe-2", title: "Cohere Transcribe 2.0", path: "docs/models/cohere-transcribe-2/" },
      { id: "cosyvoice3", title: "CosyVoice3", path: "docs/models/cosyvoice3/" },
      { id: "zerotts", title: "ZeroTTS", path: "docs/models/zerotts/" },
      { id: "moshi", title: "Moshi", path: "docs/models/moshi/" },
    ] },
  ] },
  { section: "Performance", pages: [
    { id: "benchmarking", title: "Benchmarking", path: "docs/benchmarking/" },
    { id: "monitoring", title: "Metrics and tracing", path: "docs/monitoring/" },
  ] },
  { section: "Internals", pages: [
    { id: "architecture", title: "Architecture", path: "docs/architecture/" },
  ] },
];

const GITHUB = "https://github.com/dotieuthien/vwedjat";

// The posts, newest first: the blog menu on each post. Add a post here and as a card on blog/.
const POSTS = [
  { title: "Optimizing Cohere Transcribe 2.0 in vwedjat",
    path: "blog/cohere-transcribe-2/", date: "Dec 31, 2026" },
  { title: "Optimizing Streaming Nemotron ASR in vwedjat",
    path: "blog/nemotron-asr-streaming/", date: "Dec 26, 2026" },
  { title: "Optimizing Offline Zipformer ASR in vwedjat",
    path: "blog/zipformer-asr-offline/", date: "Dec 14, 2026" },
];

// The text of the shared parts and the home page: an element with data-i18n="key" gets
// the string, data-i18n-html="key" for strings with markup.
const STRINGS = {
  "nav.guide": "User guide", "nav.blog": "Blog", "nav.models": "Models",
  "foot.tagline": "Lightweight, fast speech inference on ggml.", "foot.docs": "Docs", "foot.project": "Project",
  "foot.api": "Server API", "foot.models": "Models",
  "foot.issues": "Issues", "foot.license": 'Code under the <a href="' + GITHUB + '/blob/main/LICENSE">MIT License</a>.',
  "foot.made": "Open source, built in Vietnam.",
  "pager.prev": "Previous", "pager.next": "Next", "toc": "On this page",
  "hero.title": "Lightweight, fast speech inference on ggml",
  "hero.lead": "One C++ binary that runs speech models and serves them with high throughput, from an app on your own machine to a service for many users.",
  "hero.start": "Get started", "hero.guide": "User guide",
  "hero.caption": "Serve a model, then call it",
  "welcome": "<strong>vwedjat</strong> is an inference engine for speech models built on <a href=\"https://github.com/ggml-org/ggml\">ggml</a>. It aims to be light enough for a laptop and fast enough to serve your users: no Python at runtime, every stage of a model batched, and the OpenAI audio API.",
  "read.title": "From the blog", "meta.blog": "Blog", "meta.guide": "User guide",
  "card.arch.title": "How a request flows: coordinator, stages, schedulers",
  "card.arch.text": "Each model is a pipeline of stages, each with its own scheduler, so batches form per stage.",
  "quote.text": "A DFT is a matrix product. On Ampere GPUs a matrix product rounds its inputs to ten bits, and the quiet bands of a spectrum do not survive that. So we split every operand in three.",
  "quote.by": "From “Offline Zipformer ASR”, Step 5", "quote.cta": "Read the post",
  "why.kicker": "Why vwedjat", "why.title": "Light, fast, high throughput",
  "why.1.title": "Light", "why.1.text": "One C++ binary. No Python.",
  "why.2.title": "Fast", "why.2.text": "ggml graphs on CPU, CUDA and Metal.",
  "why.3.title": "High throughput", "why.3.text": "Many streams batched on one GPU.",
  "blog.kicker": "From the blog", "blog.title": "Latest", "blog.all": "All posts →",
  "post.cohere.title": "Optimizing Cohere Transcribe 2.0 in vwedjat",
  "post.cohere.text": "On one RTX 4090, vwedjat returned 95% of transcripts within a second for bursts of 144 ten-second clips or 160 clips of mixed lengths. We show how batching and GPU memory use affected the results.",
  "post.cohere.meta": "Dec 31, 2026 · 7 min read",
  "post.nemotron.title": "Optimizing Streaming Nemotron ASR in vwedjat",
  "post.nemotron.text": "Follow a voice from its first audio packet to the final transcript, then see how one RTX 4090 handled 1,024 live streams for 60 seconds and where listeners still had to wait.",
  "post.nemotron.meta": "Dec 26, 2026 · 9 min read",
  "post.zipformer.title": "Optimizing Offline Zipformer ASR in vwedjat",
  "post.zipformer.text": "How we serve Zipformer offline speech recognition: a two-stage pipeline, length-aware batching, a GPU that no longer waits for the CPU, and a comparison with sherpa-onnx on an RTX 4090.",
  "post.zipformer.meta": "Dec 14, 2026 · 11 min read",
  "who.title": "For your app, or for your users",
  "who.1.title": "Personal",
  "who.1.text": "Runs on your laptop. Your audio stays on your machine.",
  "who.2.title": "Business",
  "who.2.text": "Serve your users through an OpenAI-compatible API.",
  "hero.eyebrow": "Inference engine on ggml",
  "hero.title2": "Light. Fast. <em>Built to serve.</em>",
  "welcome2": "<strong>vwedjat</strong> is an inference engine for speech models, built on ggml. Light enough for a laptop, fast enough to serve your users.",
  "blogpage.title": "Notes from building vwedjat",
  "blogpage.lead": "How the engine is built and measured, with the code and the commands behind it.",

};

function t(key) {
  return STRINGS[key] || "";
}

(function () {
  const root = document.documentElement;


  const GITHUB_ICON = '<svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0c4.42 0 8 3.58 8 8a8.013 8.013 0 0 1-5.45 7.59c-.4.08-.55-.17-.55-.38 0-.27.01-1.13.01-2.2 0-.75-.25-1.23-.54-1.48 1.78-.2 3.65-.88 3.65-3.95 0-.88-.31-1.59-.82-2.15.08-.2.36-1.02-.08-2.12 0 0-.67-.22-2.2.82-.64-.18-1.32-.27-2-.27-.68 0-1.36.09-2 .27-1.53-1.03-2.2-.82-2.2-.82-.44 1.1-.16 1.92-.08 2.12-.51.56-.82 1.28-.82 2.15 0 3.06 1.86 3.75 3.64 3.95-.23.2-.44.55-.51 1.07-.46.21-1.61.55-2.33-.66-.15-.24-.6-.83-1.23-.82-.67.01-.27.38.01.53.34.19.73.9.82 1.13.16.45.68 1.31 2.69.94 0 .67.01 1.3.01 1.49 0 .21-.15.45-.55.38A7.995 7.995 0 0 1 0 8c0-4.42 3.58-8 8-8Z"/></svg>';

  function header(r, active) {
    const link = (href, text, key, cls) =>
      `<a class="${cls || ""}${active === key ? " active" : ""}" href="${href}">${text}</a>`;
    return `<div class="wrap">
      <a class="brand" href="${r}">
        <img src="${r}images/logo-dark.svg" alt="">
        <span><span class="v">v</span>wedjat</span>
      </a>
      <nav class="nav-links">
        ${link(r + "docs/", t("nav.guide"), "docs")}
        ${link(r + "blog/", t("nav.blog"), "blog")}
        <a class="icon-btn" href="${GITHUB}" aria-label="GitHub">${GITHUB_ICON}</a>
      </nav>
    </div>`;
  }

  function footer(r) {
    return `<div class="wrap">
      <div class="cols">
        <div><h4>vwedjat</h4><p style="margin:0;color:#9b978f;">${t("foot.tagline")}</p></div>
        <div><h4>${t("foot.docs")}</h4><ul>
          <li><a href="${r}docs/server/">${t("foot.api")}</a></li>
          <li><a href="${r}docs/models/">${t("foot.models")}</a></li>
        </ul></div>
        <div><h4>${t("foot.project")}</h4><ul>
          <li><a href="${GITHUB}">GitHub</a></li>
          <li><a href="${r}blog/">Blog</a></li>
          <li><a href="${GITHUB}/issues">${t("foot.issues")}</a></li>
        </ul></div>
      </div>
      <div class="legal">
        <span>${t("foot.license")}</span>
        <span>${t("foot.made")}</span>
      </div>
    </div>`;
  }

  function docsNav(r, current) {
    let html = "";
    let prev = null, next = null, seen = false;
    function link(p) {
      const on = p.id === current;
      if (on) seen = true; else if (!seen) prev = p; else if (!next) next = p;
      return `<a ${on ? 'class="active" aria-current="page" ' : ''}href="${r}${p.path}">${p.title}</a>`;
    }
    for (const s of DOCS) {
      html += `<div class="docs-section">${s.section}</div>`;
      for (const p of s.pages) {
        if (!p.children) {
          html += link(p);
          continue;
        }
        const open = p.id === current || p.children.some(child => child.id === current);
        html += `<details${open ? " open" : ""}><summary>${link(p)}</summary>
          <div class="docs-children">${p.children.map(link).join("")}</div></details>`;
      }
    }
    return { html, prev, next };
  }

  document.addEventListener("DOMContentLoaded", function () {
    const body = document.body;
    const r = body.dataset.root || "";
    const section = body.dataset.doc ? "docs" : body.dataset.section || "";

    const h = document.querySelector("[data-site-header]");
    if (h) { h.classList.add("nav"); h.innerHTML = header(r, section); }
    const f = document.querySelector("[data-site-footer]");
    if (f) { f.classList.add("footer"); f.innerHTML = footer(r); }

    const blogNav = document.querySelector("[data-blog-nav]");
    if (blogNav) {
      const here = location.pathname;
      blogNav.innerHTML = `<div class="docs-section">${t("nav.blog")}</div>` +
        `<a href="${r}blog/">${t("blog.all")}</a>` +
        POSTS.map(function (p) {
          const on = here.endsWith(p.path);
          return `<a class="${on ? "active" : ""}" href="${r}${p.path}">${p.title}<span class="post-date">${p.date}</span></a>`;
        }).join("");
    }

    const nav = document.querySelector("[data-docs-nav]");
    if (nav) {
      const { html, prev, next } = docsNav(r, body.dataset.doc);
      nav.innerHTML = html;
      const pager = document.querySelector("[data-docs-pager]");
      if (pager) {
        pager.innerHTML =
          (prev ? `<a href="${r}${prev.path}"><span>${t("pager.prev")}</span>${prev.title}</a>` : "<span></span>") +
          (next ? `<a class="next" href="${r}${next.path}"><span>${t("pager.next")}</span>${next.title}</a>` : "");
      }
    }

    document.querySelectorAll("[data-i18n]").forEach(function (el) { el.textContent = t(el.dataset.i18n); });
    document.querySelectorAll("[data-i18n-html]").forEach(function (el) { el.innerHTML = t(el.dataset.i18nHtml); });
    document.querySelectorAll(".toc-title").forEach(function (el) { el.textContent = t("toc"); });

    // code: highlight, then a copy button on each block
    if (window.hljs) window.hljs.highlightAll();
    document.querySelectorAll("pre > code").forEach(function (code) {
      const button = document.createElement("button");
      button.className = "copy-btn";
      button.type = "button";
      button.textContent = "Copy";
      button.addEventListener("click", function () {
        navigator.clipboard.writeText(code.innerText).then(function () {
          button.textContent = "Copied";
          setTimeout(function () { button.textContent = "Copy"; }, 1500);
        });
      });
      code.parentElement.appendChild(button);
    });

    // math: $...$ inline, $$...$$ display
    if (window.renderMathInElement) {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false },
        ],
        ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code"],
        throwOnError: false,
      });
    }

    // table of contents: the h2 of the page
    const toc = document.querySelector("[data-toc]");
    const headings = document.querySelectorAll(".prose h2");
    if (toc && headings.length) {
      const links = [];
      headings.forEach(function (hd) {
        if (!hd.id) hd.id = hd.textContent.toLowerCase().trim().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
        const a = document.createElement("a");
        a.href = "#" + hd.id;
        a.textContent = hd.textContent;
        toc.appendChild(a);
        links.push(a);
      });
      const observer = new IntersectionObserver(function (entries) {
        entries.forEach(function (entry) {
          if (!entry.isIntersecting) return;
          links.forEach(function (a) { a.classList.toggle("active", a.hash === "#" + entry.target.id); });
        });
      }, { rootMargin: "0px 0px -70% 0px" });
      headings.forEach(function (hd) { observer.observe(hd); });
    }
  });
})();
