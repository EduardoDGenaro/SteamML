const el = (id) => document.getElementById(id);
const query = el("query");
const form = el("search-form");
const results = el("results");
const reference = el("reference");
const list = el("matches");
const number = new Intl.NumberFormat("pt-BR");
const similarity = new Intl.NumberFormat("pt-BR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const genreLabels = new Map(Object.entries({
  Action: "Ação", Adventure: "Aventura", Indie: "Indie", Casual: "Casual",
  Strategy: "Estratégia", Simulation: "Simulação", RPG: "RPG", Sports: "Esportes",
  Racing: "Corrida", "Early Access": "Acesso antecipado", "Free to Play": "Gratuito",
  "Massively Multiplayer": "Multijogador massivo", Violent: "Violência",
  Gore: "Violência gráfica", Nudity: "Nudez", "Sexual Content": "Conteúdo sexual",
  Utilities: "Utilitários", "Design & Illustration": "Design e ilustração",
  "Animation & Modeling": "Animação e modelagem", Education: "Educação",
  "Video Production": "Produção de vídeo", "Software Training": "Treinamento em software",
  "Audio Production": "Produção de áudio", "Web Publishing": "Publicação na web",
  "Game Development": "Desenvolvimento de jogos", "Photo Editing": "Edição de fotos",
  Accounting: "Contabilidade", Tutorial: "Tutorial", Documentary: "Documentário",
}));
const label = (value) => genreLabels.get(value) ?? value;

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

async function get(path, signal) {
  const response = await fetch(path, { signal });
  if (!response.ok) throw new Error("Resposta indisponível");
  return response.json();
}

const imageObserver = new IntersectionObserver((entries) => {
  for (const { target, isIntersecting } of entries) {
    if (isIntersecting) {
      imageObserver.unobserve(target);
      target.loadCover();
    }
  }
}, { rootMargin: "160px" });

function artwork(game) {
  const frame = element("div", "art");
  const image = element("img");
  image.alt = "";
  image.decoding = "async";
  image.hidden = true;
  const fallback = element("span", "", "Capa indisponível");
  fallback.hidden = true;
  frame.append(fallback, image);
  image.addEventListener("load", () => { image.hidden = false; fallback.hidden = true; });
  image.addEventListener("error", () => { image.hidden = true; fallback.hidden = false; });
  frame.loadCover = async () => {
    const cdn = "https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/"
      + game.appid + "/header.jpg";
    image.src = cdn;
    try {
      const data = await get("/api/image?appid=" + game.appid);
      if (data.url && data.url !== cdn && frame.isConnected) {
        const verified = new Image();
        verified.onload = () => { image.src = data.url; };
        verified.src = data.url;
      }
    } catch {
      // The CDN and the image error handler cover Steam API outages.
    }
  };
  imageObserver.observe(frame);
  return frame;
}

function steamLink(game) {
  const link = element("a", "store", "Ver na Steam");
  link.href = "https://store.steampowered.com/app/" + game.appid + "/";
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  link.setAttribute("aria-label", "Ver " + game.name + " na Steam");
  return link;
}

function showCards(id, games, niche = false, empty = "Nenhum jogo encontrado para esta seção.") {
  const grid = el(id);
  grid.replaceChildren();
  if (!games.length) grid.append(element("p", "empty", empty));
  for (const game of games) {
    const card = element("article", "card");
    const body = element("div", "card-body");
    const title = element("button", "card-title", game.name);
    title.type = "button";
    title.setAttribute("aria-label", "Usar " + game.name + " como referência");
    title.onclick = () => choose(game.appid, { moveFocus: true });
    const attributes = game.shared.length ? game.shared : game.genres;
    const detail = element("p", "card-detail", attributes.map(label).join(" · "));
    const meta = element("div", "card-meta");
    const metric = niche
      ? number.format(game.reviews) + (game.reviews === 1 ? " avaliação" : " avaliações")
      : similarity.format(game.score / 100) + " de afinidade";
    meta.append(element("span", "metric", metric), steamLink(game));
    body.append(title, detail, meta);
    card.append(artwork(game), body);
    grid.append(card);
  }
}

function render(data) {
  for (const frame of document.querySelectorAll(".art")) imageObserver.unobserve(frame);
  const game = data.reference;
  const details = element("div", "reference-meta");
  const copy = element("div");
  const title = element("h2", "", game.name);
  title.tabIndex = -1;
  copy.append(title, element("p", "reference-genres",
    [game.year, ...game.genres.map(label)].filter(Boolean).join(" · ")));
  details.append(copy, steamLink(game));
  reference.replaceChildren(artwork(game), details);
  reference.classList.remove("reference-reveal");
  reference.getBoundingClientRect();
  reference.classList.add("reference-reveal");

  showCards("similar-grid", data.similar);
  showCards("niche-grid", data.niche, true,
    "Nenhum jogo de nicho compartilha gêneros ou tags com este título.");
  el("niche-note").textContent = "Jogos relacionados com até "
    + number.format(data.niche_limit) + " avaliações no catálogo histórico.";

  const genres = game.genres.map(label);
  el("genre-note").textContent = genres.length
    ? "Gêneros considerados · " + genres.join(" · ") + ". As combinações mais próximas aparecem primeiro."
    : "O jogo de referência não tem gênero cadastrado.";
  showCards("genre-grid", data.genre, false, genres.length
    ? "Nenhum jogo encontrado para essa combinação."
    : "Escolha um jogo com gêneros cadastrados para ver esta lista.");
  return title;
}

let matches = [];
let active = -1;
let searchTimer;
let searchRequest;
let recommendationRequest;

function closeSearch() {
  clearTimeout(searchTimer);
  searchRequest?.abort();
  el("suggestions").hidden = true;
  query.setAttribute("aria-expanded", "false");
  query.removeAttribute("aria-activedescendant");
  active = -1;
}

async function choose(appid, { moveFocus = false, updateUrl = true } = {}) {
  closeSearch();
  recommendationRequest?.abort();
  const request = new AbortController();
  recommendationRequest = request;
  reference.setAttribute("aria-busy", "true");
  results.setAttribute("aria-busy", "true");
  el("status").textContent = "Buscando recomendações…";
  try {
    const data = await get("/api/recommendations?appid=" + appid, request.signal);
    if (request.signal.aborted) return;
    const title = render(data);
    query.value = data.reference.name;
    el("status").textContent = "Recomendações para " + data.reference.name + ".";
    if (updateUrl) {
      const url = new URL(location.href);
      url.searchParams.set("appid", appid);
      if (moveFocus) url.hash = "";
      if (url.href !== location.href) history.pushState(null, "", url);
    }
    if (moveFocus) {
      title.focus({ preventScroll: true });
      reference.scrollIntoView({ block: "center" });
    }
  } catch (error) {
    if (error.name !== "AbortError") {
      el("status").textContent = "Não foi possível abrir este jogo. Busque outro título ou tente novamente.";
      if (!reference.querySelector("h2")) reference.replaceChildren();
    }
  } finally {
    if (request === recommendationRequest) {
      reference.setAttribute("aria-busy", "false");
      results.setAttribute("aria-busy", "false");
    }
  }
}

function showMatches(games, message) {
  matches = games;
  active = -1;
  query.removeAttribute("aria-activedescendant");
  list.replaceChildren();
  for (const [i, game] of games.entries()) {
    const option = element("div", "option");
    option.id = "match-" + i;
    option.setAttribute("role", "option");
    option.setAttribute("aria-selected", "false");
    option.append(element("span", "", game.name), element("span", "", game.year));
    option.onpointerdown = (event) => event.preventDefault();
    option.onclick = () => choose(game.appid);
    list.append(option);
  }
  el("search-message").textContent = message;
  el("search-message").hidden = !message;
  el("suggestions").hidden = false;
  query.setAttribute("aria-expanded", "true");
}

async function search(selectFirst = false) {
  clearTimeout(searchTimer);
  searchRequest?.abort();
  const term = query.value.trim();
  if (!term) return closeSearch();
  const request = new AbortController();
  searchRequest = request;
  showMatches([], "Buscando jogos…");
  try {
    const games = await get("/api/search?q=" + encodeURIComponent(term), request.signal);
    if (request.signal.aborted) return;
    if (selectFirst && games.length) return choose(games[0].appid);
    showMatches(games, games.length ? "" : "Nenhum jogo encontrado. Tente outro nome.");
  } catch (error) {
    if (error.name !== "AbortError") showMatches([], "A busca falhou. Use Buscar para tentar novamente.");
  }
}

query.addEventListener("input", () => {
  closeSearch();
  searchTimer = setTimeout(search, 160);
});
query.addEventListener("keydown", (event) => {
  if (event.key === "Escape") { closeSearch(); return; }
  if (event.key === "Enter" && active >= 0 && !el("suggestions").hidden) {
    event.preventDefault();
    choose(matches[active].appid);
    return;
  }
  if (!["ArrowDown", "ArrowUp"].includes(event.key)) return;
  event.preventDefault();
  if (el("suggestions").hidden) { search(); return; }
  if (!matches.length) return;
  const delta = event.key === "ArrowDown" ? 1 : -1;
  active = active < 0 ? (delta === 1 ? 0 : matches.length - 1)
    : (active + delta + matches.length) % matches.length;
  [...list.children].forEach((option, i) => option.setAttribute("aria-selected", String(i === active)));
  const selected = list.children[active];
  query.setAttribute("aria-activedescendant", selected.id);
  selected.scrollIntoView({ block: "nearest" });
});
form.addEventListener("submit", (event) => {
  event.preventDefault();
  search(true);
});
form.addEventListener("focusout", (event) => {
  if (!form.contains(event.relatedTarget)) closeSearch();
});
document.addEventListener("pointerdown", (event) => {
  if (!form.contains(event.target)) closeSearch();
});

function openFromUrl() {
  const appid = new URLSearchParams(location.search).get("appid") || 620;
  choose(appid, { updateUrl: false });
}
window.addEventListener("popstate", openFromUrl);
openFromUrl();
