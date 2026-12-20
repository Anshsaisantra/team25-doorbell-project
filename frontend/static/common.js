// Shared by both pages: fetching, button groups, tooltip, bars and the line chart.
const $ = (id) => document.getElementById(id);
const num = (x, d = 0) => x.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (x) => (100 * x).toFixed(1) + "%";

async function api(path) {
  const r = await fetch("api/" + path).catch(() => { throw Error("Can't reach the server. Is uvicorn still running?"); });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw Error(typeof body.detail === "string" ? body.detail : "The server could not answer.");
  return body;
}
function showError(e) { $("error").textContent = e ? e.message : ""; $("error").hidden = !e; }

// A row of buttons of which one is pressed. options: [[value, text], ...]
function choice(el, options, value, onPick) {
  el.innerHTML = options.map(([v, t]) => `<button type="button" data-v="${v}" aria-pressed="${v === value}">${t}</button>`).join("");
  el.onclick = (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    pick(el, b.dataset.v); onPick(b.dataset.v);
  };
}
const pick = (el, v) => el.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.v === v));

document.body.insertAdjacentHTML("beforeend", `<div id="tip"></div>`);
function tip(e, text) {
  const t = $("tip");
  t.textContent = text; t.style.display = text ? "block" : "none";
  if (!text) return;
  t.style.left = Math.max(4, Math.min(e.clientX + 14, innerWidth - t.offsetWidth - 8)) + "px";
  t.style.top = Math.max(4, e.clientY - t.offsetHeight - 10) + "px";
}

// rows: [{name, value, text, dim}]; mark: a value to draw a dashed line at
function bars(el, rows, max, mark) {
  el.className = "bars";
  el.innerHTML = rows.map((r) => `<span>${r.name}</span><div class="track ${r.dim ? "dim" : ""}">
    <i style="width:${Math.min(100, 100 * r.value / max)}%"></i>${mark ? `<u style="left:${100 * mark / max}%"></u>` : ""}</div>
    <span class="val">${r.text}</span>`).join("");
}

// series: [{name, color, y: [...]}] over shared x; o: {min, max, yTicks, xTicks, xLabel, fmt, xFmt, markers}
function lineChart(el, xs, series, o) {
  const W = 480, H = 190, L = 42, R = 8, T = 8, B = 34;
  const x0 = xs[0], x1 = xs[xs.length - 1];
  const X = (v) => L + (v - x0) / (x1 - x0) * (W - L - R), Y = (v) => T + (o.max - v) / (o.max - o.min) * (H - T - B);
  el.innerHTML = `<div class="legend">${series.map((s) => `<span><i style="background:${s.color}"></i>${s.name}</span>`).join("")}</div>
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${o.label}">
    ${o.yTicks.map((t) => `<line x1="${L}" x2="${W - R}" y1="${Y(t)}" y2="${Y(t)}" stroke="var(--line)"/><text x="${L - 6}" y="${Y(t) + 4}" text-anchor="end">${o.tick ? o.tick(t) : t}</text>`).join("")}
    ${o.xTicks.map((t) => `<text x="${X(t)}" y="${H - B + 16}" text-anchor="middle">${t}</text>`).join("")}
    <text x="${(L + W - R) / 2}" y="${H - 3}" text-anchor="middle">${o.xLabel}</text>
    ${series.map((s) => `<polyline fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" points="${s.y.map((v, i) => `${X(xs[i])},${Y(v)}`).join(" ")}"/>` +
      (o.markers ? s.y.map((v, i) => `<circle cx="${X(xs[i])}" cy="${Y(v)}" r="4.5" fill="${s.color}" stroke="var(--panel)" stroke-width="2"/>`).join("") : "")).join("")}
    <line class="cross" y1="${T}" y2="${H - B}" stroke="var(--ink)" visibility="hidden"/></svg>`;
  const svg = el.querySelector("svg"), cross = svg.querySelector(".cross");
  svg.onpointermove = (e) => {
    const b = svg.getBoundingClientRect(), px = (e.clientX - b.left) / b.width * W;
    let i = 0;
    xs.forEach((v, k) => { if (Math.abs(X(v) - px) < Math.abs(X(xs[i]) - px)) i = k; });
    cross.setAttribute("x1", X(xs[i])); cross.setAttribute("x2", X(xs[i])); cross.setAttribute("visibility", "visible");
    tip(e, [o.xFmt(xs[i]), ...series.map((s) => `${s.name}: ${o.fmt(s.y[i])}`)].join("\n"));
  };
  svg.onpointerleave = () => { cross.setAttribute("visibility", "hidden"); tip(); };
}
