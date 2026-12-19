const $ = id => document.getElementById(id);
const node = (tag, text, cls) => {
  const e = document.createElement(tag);
  if (text) e.textContent = text;
  if (cls) e.className = cls;
  return e;
};
const link = (text, href) => {
  const a = node("a", text);
  a.href = href;
  a.target = "_blank";
  a.rel = "noopener";
  return a;
};
async function init() {
  const s = await (await fetch("/status")).json();
  $("status").textContent = (s.cloud ? "OpenRouter" : "Source search") + " · " + s.mode.toUpperCase();
  $("notice").textContent = s.cloud ?
    "Questions, excerpts and relevant images go to OpenRouter. Drawings require an explicit request. API charges may apply." :
    "Offline preview · English excerpts and original figures only. Start the server with --cloud to enable multilingual answers.";
  if (!s.cloud) {
    for (const id of ["style", "language", "reply"]) $(id).disabled = true;
    $("ask").firstChild.textContent = "Search ";
  }
  $("count").textContent = s.sources.reduce((n, b) => n + b.count, 0) + " pages · " + s.figures + " figures";
  for (const book of s.sources) {
    const a = link(book.title, "/pdf/" + book.book);
    a.className = "book";
    a.append(node("span", book.count + " pages ↗"));
    $("books").append(a);
  }
  const examples = [
    ["Original figure", "Show Figure 4.22 and explain the shadows."],
    [s.cloud ? "En français" : "Cloud formation", s.cloud ? "Comment se forme le brouillard d’advection ?" : "How does upslope fog form?"],
    ["Table lookup", "What is the Sun’s effective temperature in Table 15.1?"]
  ];
  for (const [label, question] of examples) {
    const btn = node("button", "", "example");
    const title = node("strong", label);
    title.append(node("span", "↗"));
    btn.append(title, node("span", question));
    btn.onclick = () => { $("question").value = question; $("question").focus(); };
    $("questions").append(btn);
  }
}
function show(r) {
  const card = node("article", "", "answer");
  card.append(node("h2", r.question));
  const answer = node("p");
  answer.dir = "auto";
  for (const part of r.answer.split(/(\[S\d+\])/g)) {
    const ref = r.sources.find(s => "[" + s.id + "]" === part);
    answer.append(ref ? link(part, ref.href) : document.createTextNode(part));
  }
  card.append(answer);
  for (const msg of r.warnings) card.append(node("p", msg, "warn"));
  const fr = r.reply_language === "fr";
  for (const item of r.images) {
    const figure = node("figure");
    const img = node("img");
    img.src = "data:image/png;base64," + item.data;
    img.alt = item.label;
    const label = item.kind === "original" ? (fr ? "Figure originale" : "Original figure") :
      (fr ? "Illustration générée et vérifiée" : "Verified illustration");
    const caption = node("figcaption", label + " · ");
    caption.append(item.href ? link(item.label, item.href) : item.label);
    figure.append(caption, img);
    card.append(figure);
  }
  for (const src of r.sources) {
    const d = node("details");
    const title = node("summary", "[" + src.id + "] " + src.label);
    title.append(link(fr ? "Ouvrir ↗" : "Open page ↗", src.href));
    d.append(title, node("p", src.text));
    card.append(d);
  }
  if (r.query && r.reply_language !== "en") {
    const d = node("details");
    d.append(node("summary", "English query and draft"), node("p", r.query + "\n\n" + r.draft));
    card.append(d);
  }
  const cost = r.cost_usd == null ? "" : " · $" + r.cost_usd.toFixed(5);
  card.append(node("div", r.route + " · " + r.coverage + " · " + r.timing.total.toFixed(2) +
    " s · " + r.calls.length + " cloud calls" + cost, "meta"));
  $("output").prepend(card);
}
$("composer").onsubmit = async e => {
  e.preventDefault();
  if ($("ask").disabled || !$("question").value.trim()) return;
  const body = Object.fromEntries(["question","language","reply","style"].map(k => [k, $(k).value]));
  $("ask").disabled = true;
  const progress = node("p", "Checking the sources…");
  $("output").prepend(progress);
  try {
    const response = await fetch("/ask", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Request failed.");
    show(result);
    if ($("question").value === body.question) $("question").value = "";
  } catch (err) {
    $("output").prepend(node("p", err.message, "warn"));
  } finally {
    progress.remove();
    $("ask").disabled = false;
  }
};
$("question").onkeydown = e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {e.preventDefault(); $("composer").requestSubmit();}
};
init().catch(() => $("status").textContent = "Index unavailable");
