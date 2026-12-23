"use strict";

// Every page works under a project subpath, including a local file:// preview.
const $ = (selector, el = document) => el.querySelector(selector);
const all = (selector, el = document) => [...el.querySelectorAll(selector)];
const root = document.documentElement;
const dark = matchMedia("(prefers-color-scheme: dark)");
const theme = $(".theme-btn");
function updateTheme() {
  const current = root.dataset.theme || (dark.matches ? "dark" : "light");
  theme.setAttribute("aria-label", "Switch to " + (current === "dark" ? "light" : "dark") + " mode");
  theme.title = theme.getAttribute("aria-label");
  return current;
}
theme.onclick = () => {
  root.dataset.theme = updateTheme() === "light" ? "dark" : "light";
  try { localStorage.setItem("causilo-theme", root.dataset.theme); } catch {}
  updateTheme();
};
dark.addEventListener("change", updateTheme);
updateTheme();

const menu = $(".menu"), rail = $(".rail"), shade = $(".shade");
function navigation(open) {
  rail.classList.toggle("open", open);
  menu.setAttribute("aria-expanded", String(open));
  shade.hidden = !open;
  $(".mast").inert = $("#main").inert = open;
  if (open) {
    $(".close-nav").focus();
    rail.scrollTop = 0;
  } else {
    menu.focus({preventScroll: true});
  }
}
menu.onclick = () => navigation(true);
$(".close-nav").onclick = shade.onclick = () => navigation(false);
rail.addEventListener("click", event => {
  if (event.target.closest("a") && rail.classList.contains("open")) navigation(false);
});
matchMedia("(max-width: 940px)").addEventListener("change", () => {
  if (!shade.hidden) navigation(false);
});
$(".jump")?.addEventListener("click", event => {
  if (event.target.closest("a")) $(".jump").open = false;
});
const active = $(".rail nav a[aria-current]");
if (active && active.offsetTop > rail.clientHeight - 90) {
  rail.scrollTop = active.offsetTop - rail.clientHeight * .62;
}
const headings = all(".prose h2[id]");
const pageLinks = all('.toc a[href^="#"], .rail nav a[href^="prediction-analysis.html#"]');
if (headings.length) {
  let previous;
  const track = () => {
    const atEnd = innerHeight + scrollY >= document.body.scrollHeight - 2;
    const current = atEnd ? headings.at(-1) : headings.filter(h => h.getBoundingClientRect().top < 136).at(-1) || headings[0];
    if (current === previous) return;
    previous = current;
    for (const a of pageLinks) {
      if (a.hash === "#" + current.id) a.setAttribute("aria-current", "location");
      else a.removeAttribute("aria-current");
    }
  };
  track();
  addEventListener("scroll", track, {passive: true});
  addEventListener("resize", track);
}

function copySource(button) {
  switch (button.dataset.copy) {
    case "sample": return $("#sample").content.textContent;
    case "full": return all("details pre, .example", button.closest(".recipe")).map(p => p.textContent).join("\n\n");
    default: {
      const container = button.closest(".snippet, .signature, dialog");
      return ($(".example", container) || $("pre:not([hidden]) code", container)).textContent;
    }
  }
}
async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    // Offline previews and embedded WebViews may only allow the legacy clipboard.
    const field = document.createElement("textarea");
    field.style.cssText = "position:fixed;top:0;opacity:0";
    field.value = text;
    ($("dialog[open]") || document.body).append(field);
    const before = document.activeElement;
    field.select();
    const copied = document.execCommand("copy");
    field.remove();
    before?.focus({preventScroll: true});
    return copied;
  }
}
let noticeTimer;
for (const button of all(".copy")) {
  button.onclick = async () => {
    const success = await copyText(copySource(button));
    button.classList.toggle("copied", success);
    const notice = $("#notice");
    ($("dialog[open]") || document.body).append(notice);
    notice.textContent = success ? "Copied to clipboard" : "Copy blocked. Select the code to copy it.";
    clearTimeout(noticeTimer);
    noticeTimer = setTimeout(() => { notice.textContent = ""; }, 1800);
    setTimeout(() => button.classList.remove("copied"), 1800);
  };
}
for (const button of all("[data-choice]")) {
  button.onclick = () => {
    const group = button.closest(".snippet");
    all("[data-choice]", group).forEach(b => b.setAttribute("aria-pressed", String(b === button)));
    all("pre", group).forEach((pre, i) => { pre.hidden = i !== Number(button.dataset.choice); });
  };
}

// The conversation can reveal only results computed in the saved run.
const thread = $("#conversation");
if (thread) {
  const prompts = $(".prompts");
  const turns = all(".turn", thread);
  function reveal(turn) {
    if (turn.hidden) thread.append(turn);
    turn.hidden = false;
    prompts.hidden = turns.every(item => !item.hidden);
    for (const link of all("a", prompts)) {
      link.hidden = !document.getElementById(link.hash.slice(1)).hidden;
    }
    $("h2", turn).focus({preventScroll:true});
    turn.scrollIntoView({block:"start"});
  }
  function reset() {
    turns.forEach((turn, i) => {
      turn.hidden = i > 0;
      $("details", turn).open = false;
    });
    $(".run-details").open = false;
    prompts.hidden = false;
    all("a", prompts).forEach(link => link.hidden = false);
    all(".options button:first-child", thread).forEach(button => button.click());
    for (const control of all("select, input", thread)) {
      if (control.matches("select")) control.selectedIndex = 0;
      else control.value = 0;
      control.dispatchEvent(new Event("input"));
    }
  }
  for (const turn of turns.slice(1)) {
    const link = document.createElement("a");
    link.textContent = $("h2", turn).textContent;
    link.href = "#" + turn.id;
    $("div", prompts).append(link);
  }
  for (const group of all(".switcher", thread)) {
    const buttons = all(".options button", group);
    buttons.forEach((button, i) => button.onclick = () => {
      buttons.forEach(other => other.setAttribute("aria-pressed", String(other === button)));
      all(".option-panel", group).forEach((panel, j) => panel.hidden = i !== j);
    });
  }
  for (const sweep of all(".sweep", thread)) {
    const slider = $("input", sweep), points = all(".columns button", sweep);
    slider.oninput = () => {
      const point = points[Number(slider.value)];
      const reading = point.dataset.reading + " → " + point.dataset.score;
      $("output", sweep).textContent = reading;
      slider.setAttribute("aria-valuetext", reading);
      points.forEach(b => b.setAttribute("aria-pressed", String(b === point)));
    };
    points.forEach((button, i) => button.onclick = () => {
      slider.value = i;
      slider.oninput();
    });
  }
  const removal = $(".removal select", thread);
  if (removal) removal.oninput = () => $(".removal output", thread).textContent = removal.value;
  function follow() {
    const turn = turns.find(item => "#" + item.id === location.hash);
    if (turn) reveal(turn);
    else if (!location.hash) reset();
  }
  $("#restart").onclick = () => {
    history.replaceState(null, "", location.pathname + location.search);
    reset();
    $("h2", thread).focus({preventScroll:true});
    window.scrollTo(0, 0);
  };
  reset();
  if (location.hash) follow();
  addEventListener("hashchange", follow);
}

for (const button of all("[data-close]")) button.onclick = () => button.closest("dialog").close();
for (const dialog of all("dialog")) {
  dialog.addEventListener("click", event => {
    const box = dialog.getBoundingClientRect();
    if (event.target === dialog && (event.clientX < box.left || event.clientX > box.right ||
        event.clientY < box.top || event.clientY > box.bottom)) dialog.close();
  });
}

// Rank exact method and parameter matches ahead of prose. Keep the index local.
const finder = $("#finder"), search = $("input", finder), hits = $("#hits");
const normalize = text => text.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
const index = docsIndex.map(([href, section, title, intro, body, parameters]) =>
  ({href, section, title, intro, parameters, fields: [normalize(title), normalize(intro), normalize(body)]}));
function rank(item, terms, query) {
  const [name, description, content] = item.fields;
  const compact = query.replaceAll(" ", "");
  const key = name.replaceAll(" ", "");
  if (key === compact) return item.href.includes("#") ? 950 : 1000;
  if (key.startsWith(compact)) return 750;
  if (item.section === "Playground" && description.startsWith(query)) return 730;
  const field = item.parameters.find(p => normalize(p) === query);
  if (field) return 900;
  if (item.parameters.some(p => normalize(p).startsWith(query))) return 500;
  let weight = 0;
  for (const term of terms) {
    if (name.includes(term)) weight += 70;
    else if (description.includes(term)) weight += 25;
    else if (content.includes(term)) weight += 8;
    else if (item.parameters.some(p => p.includes(term))) weight += 15;
    else return 0;
  }
  return weight;
}
let selected = 0;
function selectHit(i, scroll) {
  const links = all("a", hits);
  if (!links.length) return;
  selected = (i + links.length) % links.length;
  links.forEach((a, n) => a.setAttribute("aria-selected", String(selected === n)));
  search.setAttribute("aria-activedescendant", links[selected].id);
  if (scroll) links[selected].scrollIntoView({block: "nearest"});
}
function results() {
  const query = normalize(search.value.trim().replace(/^(analysis|explainer|result|view|predictionanalysis)\./i, ""));
  const terms = query.split(" ").filter(t => !/^(a|an|the|to|i|do|is|my|how|can|for|does|this|of|which|did|are|with)$/.test(t));
  const defaults = ["getting-started", "api-analyze", "api-feature-effects", "api-what-if", "api-counterfactuals", "index"];
  const matches = query ? index.map(item => ({item, weight: rank(item, terms, query)}))
    .filter(hit => hit.weight > 0).sort((a, b) => b.weight - a.weight).slice(0, 12).map(hit => hit.item)
    : defaults.map(id => index.find(item => item.href === id + ".html"));
  hits.replaceChildren();
  search.removeAttribute("aria-activedescendant");
  if (!matches.length) {
    const p = document.createElement("p");
    p.textContent = "No matches. Try a method name, a parameter or a shorter phrase.";
    hits.append(p);
  }
  matches.forEach(({href, section, title, intro, parameters}, i) => {
    const field = parameters.find(p => normalize(p) === query);
    const a = document.createElement("a");
    a.href = field ? href + "#" + field : href;
    a.id = "hit-" + i;
    a.setAttribute("role", "option");
    a.tabIndex = -1;
    const icon = section === "Guides" ? "book" : section === "Playground" ? "play" : "code";
    a.innerHTML = '<svg class="icon" aria-hidden="true"><use href="#i-' + icon + '"></use></svg><span><strong></strong><small></small></span>';
    $("strong", a).textContent = field ? title + " · " + field : title;
    $("small", a).textContent = section + " · " + intro;
    a.onpointermove = () => selectHit(i, false);
    a.onclick = () => finder.close();
    hits.append(a);
  });
  hits.scrollTop = 0;
  selectHit(0, false);
}
function openSearch() {
  if (finder.open) return;
  if (!shade.hidden) navigation(false);
  search.value = "";
  results();
  finder.showModal();
  search.focus();
}
if (/Mac|iPhone|iPad/.test(navigator.platform)) $(".search-btn kbd").textContent = "⌘ K";
$(".search-btn").onclick = openSearch;
search.oninput = results;
search.onkeydown = event => {
  if (["ArrowUp", "ArrowDown", "Enter"].includes(event.key)) {
    event.preventDefault();
    if (event.key === "Enter") $("a[aria-selected=true]", hits)?.click();
    else selectHit(selected + (event.key === "ArrowUp" ? -1 : 1), true);
  }
};
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && !shade.hidden) navigation(false);
  if (event.target.matches("input, textarea, select, [contenteditable]") || $("dialog[open]")) return;
  if ((event.key.toLowerCase() === "k" && (event.metaKey || event.ctrlKey)) || event.key === "/") {
    event.preventDefault();
    openSearch();
  }
});
