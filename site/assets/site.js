// vwedjat site: the shared header, footer and user-guide menu (edit DOCS below to add a
// page), copy buttons on code blocks, an article's table of contents, and
// the math and code rendering of the libraries a page loads.
//
// A page sets <body data-root="../"> (the path to the site root) and, for the user guide,
// data-doc="server" (its id in DOCS); it holds <header data-site-header>,
// <footer data-site-footer> and, in the guide, <aside data-docs-nav>.
//
// The site is in English and Vietnamese. vi/ mirrors the pages of the site (vi/docs/cli/ is
// docs/cli/) with <html lang="vi">, and shares assets/, images/ and the figures of the posts.
// A change to a page goes in both. The `vi` of an entry below is its Vietnamese title.

const DOCS = [
  { section: "Getting started", vi: "Bắt đầu", pages: [
    { id: "intro", title: "Introduction", vi: "Giới thiệu", path: "docs/" },
    { id: "installation", title: "Installation", vi: "Cài đặt", path: "docs/installation/" },
  ] },
  { section: "Using vwedjat", vi: "Sử dụng vwedjat", pages: [
    { id: "cli", title: "Command line", vi: "Dòng lệnh", path: "docs/cli/" },
    { id: "server", title: "OpenAI-compatible server", vi: "Server tương thích OpenAI", path: "docs/server/" },
    { id: "models", title: "Models", vi: "Mô hình", path: "docs/models/", children: [
      { id: "nemotron", title: "Nemotron", path: "docs/models/nemotron/" },
      { id: "zipformer", title: "Zipformer", path: "docs/models/zipformer/" },
      { id: "cohere-transcribe-2", title: "Cohere Transcribe 2.0", path: "docs/models/cohere-transcribe-2/" },
      { id: "cosyvoice3", title: "CosyVoice3", path: "docs/models/cosyvoice3/" },
      { id: "zerotts", title: "ZeroTTS", path: "docs/models/zerotts/" },
      { id: "moshi", title: "Moshi", path: "docs/models/moshi/" },
    ] },
  ] },
  { section: "Performance", vi: "Hiệu năng", pages: [
    { id: "benchmarking", title: "Benchmarking", vi: "Đo hiệu năng", path: "docs/benchmarking/" },
    { id: "monitoring", title: "Metrics and tracing", vi: "Metrics và trace", path: "docs/monitoring/" },
  ] },
  { section: "Internals", vi: "Bên trong", pages: [
    { id: "architecture", title: "Architecture", vi: "Kiến trúc", path: "docs/architecture/" },
  ] },
];

const GITHUB = "https://github.com/dotieuthien/vwedjat";

// The posts, newest first: the blog menu on each post. Add a post here and as a card on blog/.
const POSTS = [
  { title: "Optimizing Cohere Transcribe 2.0 in vwedjat", vi: "Tối ưu Cohere Transcribe 2.0 trong vwedjat",
    path: "blog/cohere-transcribe-2/", date: "Dec 31, 2026" },
  { title: "Optimizing Streaming Nemotron ASR in vwedjat", vi: "Tối ưu Nemotron ASR streaming trong vwedjat",
    path: "blog/nemotron-asr-streaming/", date: "Dec 26, 2026" },
  { title: "Optimizing Offline Zipformer ASR in vwedjat", vi: "Tối ưu Zipformer ASR offline trong vwedjat",
    path: "blog/zipformer-asr-offline/", date: "Dec 14, 2026" },
];

// The text of the shared parts. The pages hold their own.
const STRINGS = {
  "nav.guide": "User guide",
  "nav.blog": "Blog",
  "nav.about": "About us",
  "foot.tagline": "Lightweight, fast speech inference on ggml.",
  "foot.docs": "Docs",
  "foot.project": "Project",
  "foot.api": "Server API",
  "foot.models": "Models",
  "foot.issues": "Issues",
  "foot.license": 'Code under the <a href="' + GITHUB + '/blob/main/LICENSE">MIT License</a>.',
  "foot.made": "Open source, built in Vietnam.",
  "copy": "Copy",
  "copied": "Copied",
  "pager.prev": "Previous",
  "pager.next": "Next",
  "toc": "On this page",
  "blog.all": "All posts →",
};

const STRINGS_VI = {
  "nav.guide": "Hướng dẫn", "nav.blog": "Blog", "nav.about": "Về chúng tôi",
  "foot.tagline": "Chạy mô hình tiếng nói nhẹ và nhanh trên ggml.", "foot.docs": "Tài liệu", "foot.project": "Dự án",
  "foot.api": "API của server", "foot.models": "Mô hình",
  "foot.issues": "Báo lỗi", "foot.license": 'Mã nguồn theo <a href="' + GITHUB + '/blob/main/LICENSE">giấy phép MIT</a>.',
  "foot.made": "Mã nguồn mở, làm tại Việt Nam.",
  "copy": "Chép", "copied": "Đã chép",
  "pager.prev": "Trang trước", "pager.next": "Trang sau", "toc": "Trong trang này",
  "blog.all": "Tất cả bài viết →",
};

const VI = document.documentElement.lang === "vi";

function t(key) {
  return (VI ? STRINGS_VI : STRINGS)[key] || "";
}

// the title of a DOCS or POSTS entry
function title(entry) {
  return VI && entry.vi || entry.title || entry.section;
}

// "Dec 31, 2026", or "31/12/2026" in Vietnamese
function postDate(date) {
  return VI ? new Date(date).toLocaleDateString("en-GB") : date;
}

(function () {
  const root = document.documentElement;


  const GITHUB_ICON = '<svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0c4.42 0 8 3.58 8 8a8.013 8.013 0 0 1-5.45 7.59c-.4.08-.55-.17-.55-.38 0-.27.01-1.13.01-2.2 0-.75-.25-1.23-.54-1.48 1.78-.2 3.65-.88 3.65-3.95 0-.88-.31-1.59-.82-2.15.08-.2.36-1.02-.08-2.12 0 0-.67-.22-2.2.82-.64-.18-1.32-.27-2-.27-.68 0-1.36.09-2 .27-1.53-1.03-2.2-.82-2.2-.82-.44 1.1-.16 1.92-.08 2.12-.51.56-.82 1.28-.82 2.15 0 3.06 1.86 3.75 3.64 3.95-.23.2-.44.55-.51 1.07-.46.21-1.61.55-2.33-.66-.15-.24-.6-.83-1.23-.82-.67.01-.27.38.01.53.34.19.73.9.82 1.13.16.45.68 1.31 2.69.94 0 .67.01 1.3.01 1.49 0 .21-.15.45-.55.38A7.995 7.995 0 0 1 0 8c0-4.42 3.58-8 8-8Z"/></svg>';

  // the same page in the other language; root is the path to the site root
  function otherLanguage(root) {
    const base = new URL(root || ".", location.href).pathname;
    const page = location.pathname.slice(base.length);
    return base + (VI ? page.replace(/^vi\//, "") : "vi/" + page);
  }

  // r: the path to the pages in this language, root: the path to the site root
  function header(r, root, active) {
    const link = (href, text, key, cls) =>
      `<a class="${cls || ""}${active === key ? " active" : ""}" href="${href}">${text}</a>`;
    return `<div class="wrap">
      <a class="brand" href="${r}">
        <img src="${root}images/logo-dark.svg" alt="">
        <span><span class="v">v</span>wedjat</span>
      </a>
      <nav class="nav-links">
        ${link(r + "docs/", t("nav.guide"), "docs")}
        ${link(r + "blog/", t("nav.blog"), "blog")}
        ${link(r + "about/", t("nav.about"), "about")}
        <a class="icon-btn" href="${GITHUB}" aria-label="GitHub">${GITHUB_ICON}</a>
        <a class="icon-btn" href="${otherLanguage(root)}" data-lang-switch hreflang="${VI ? "en" : "vi"}"
           lang="${VI ? "en" : "vi"}" aria-label="${VI ? "English" : "Tiếng Việt"}">${VI ? "EN" : "VI"}</a>
      </nav>
    </div>`;
  }

  function footer(r) {
    return `<div class="wrap">
      <div class="cols">
        <div><h4>vwedjat</h4><p>${t("foot.tagline")}</p></div>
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
      return `<a ${on ? 'class="active" aria-current="page" ' : ''}href="${r}${p.path}">${title(p)}</a>`;
    }
    for (const s of DOCS) {
      html += `<div class="docs-section">${title(s)}</div>`;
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
    const siteRoot = body.dataset.root || "";
    const r = siteRoot + (VI ? "vi/" : "");
    const section = body.dataset.doc ? "docs" : body.dataset.section || "";

    const h = document.querySelector("[data-site-header]");
    if (h) { h.classList.add("nav"); h.innerHTML = header(r, siteRoot, section); }
    const f = document.querySelector("[data-site-footer]");
    if (f) { f.classList.add("footer"); f.innerHTML = footer(r); }

    const blogNav = document.querySelector("[data-blog-nav]");
    if (blogNav) {
      const here = location.pathname;
      blogNav.innerHTML = `<div class="docs-section">${t("nav.blog")}</div>` +
        `<a href="${r}blog/">${t("blog.all")}</a>` +
        POSTS.map(function (p) {
          const on = here.endsWith(p.path);
          return `<a class="${on ? "active" : ""}" href="${r}${p.path}">${title(p)}<span class="post-date">${postDate(p.date)}</span></a>`;
        }).join("");
    }

    // the home page shows the two newest posts of the blog page
    const latest = document.querySelector("[data-latest-posts]");
    if (latest) {
      const blog = new URL(r + "blog/", location.href);
      fetch(blog).then((page) => page.text()).then(function (html) {
        const posts = new DOMParser().parseFromString(html, "text/html").querySelectorAll(".feature-post");
        [...posts].slice(0, 2).forEach(function (post) {
          const img = post.querySelector("img");
          post.href = new URL(post.getAttribute("href"), blog);
          img.src = new URL(img.getAttribute("src"), blog);
          latest.append(post);
        });
      });
    }

    const nav = document.querySelector("[data-docs-nav]");
    if (nav) {
      const { html, prev, next } = docsNav(r, body.dataset.doc);
      nav.innerHTML = html;
      const pager = document.querySelector("[data-docs-pager]");
      if (pager) {
        pager.innerHTML =
          (prev ? `<a href="${r}${prev.path}"><span>${t("pager.prev")}</span>${title(prev)}</a>` : "<span></span>") +
          (next ? `<a class="next" href="${r}${next.path}"><span>${t("pager.next")}</span>${title(next)}</a>` : "");
      }
    }

    // keep the reader's section when they change the language
    const lang = document.querySelector("[data-lang-switch]");
    if (lang) lang.addEventListener("click", function () { lang.hash = location.hash; });

    document.querySelectorAll(".toc-title").forEach(function (el) { el.textContent = t("toc"); });

    // code: highlight, then a copy button on each block
    if (window.hljs) window.hljs.highlightAll();
    document.querySelectorAll("pre > code").forEach(function (code) {
      const button = document.createElement("button");
      button.className = "copy-btn";
      button.type = "button";
      button.textContent = t("copy");
      button.addEventListener("click", function () {
        navigator.clipboard.writeText(code.innerText).then(function () {
          button.textContent = t("copied");
          setTimeout(function () { button.textContent = t("copy"); }, 1500);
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
