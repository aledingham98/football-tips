"use strict";
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const pct = (p) => (p > 0 && p < 0.01 ? "<1%" : `${Math.round(p * 100)}%`);
const store = {
  get(k, d) { try { return JSON.parse(localStorage.getItem("tips." + k)) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem("tips." + k, JSON.stringify(v)); } catch { /* private mode */ } },
};
const SHORT = { E0: "Premier League", E1: "Championship", E2: "League One", E3: "League Two" };
let D, fxById = {};
const S = {
  tab: store.get("screen", "build"), dec: store.get("decimal", true), lg: "all", day: "all",
  acca: store.get("acca", []), bb: store.get("bb", { fx: null, legs: [] }),
  head: "all", everyone: false, sub: store.get("supersub", false), stab: "teams", tstat: "corners", side: "for", sort: "shots", ppos: "all", pteam: "all",
  tip: { kind: "match", fx: "", bet: "H", player: "", pbet: "shots|1", price: "" },
};

/* ---------- odds ---------- */
const FRACS = [[1,10],[1,8],[1,7],[1,6],[1,5],[2,9],[1,4],[2,7],[3,10],[1,3],[4,11],[2,5],[4,9],[1,2],[8,15],[4,7],[8,13],[4,6],[8,11],[4,5],[5,6],[10,11],[1,1],[11,10],[6,5],[5,4],[11,8],[7,5],[6,4],[8,5],[13,8],[7,4],[9,5],[15,8],[2,1],[21,10],[11,5],[9,4],[12,5],[5,2],[13,5],[11,4],[14,5],[3,1],[10,3],[7,2],[4,1],[9,2],[5,1],[11,2],[6,1],[13,2],[7,1],[15,2],[8,1],[17,2],[9,1],[10,1]];
function price(d) {
  if (!d) return "–";
  if (S.dec) return d >= 100 ? d.toFixed(0) : d.toFixed(2);
  const v = d - 1;
  if (v > 10.5) return `${Math.round(v)}/1`;
  if (v < 0.09) return `1/${Math.round(1 / Math.max(v, 0.001))}`;
  const f = FRACS.reduce((b, x) => (Math.abs(Math.log(x[0] / x[1] / v)) < Math.abs(Math.log(b[0] / b[1] / v)) ? x : b));
  return f[0] === f[1] ? "Evens" : `${f[0]}/${f[1]}`;
}
function readPrice(t) {
  t = String(t).trim().toLowerCase();
  if (/^ev(en)?s?$/.test(t)) return 2;
  const m = t.match(/^(\d+(?:\.\d+)?)\s*[/-]\s*(\d+(?:\.\d+)?)$/);
  if (m && +m[2]) return +m[1] / +m[2] + 1;
  const n = Number(t);
  return t && n > 1 ? n : null;
}
const offered = (o) => o?.avg ?? null; // always the average market price
// The shortest price worth taking: 5% better than our fair price, to allow for being wrong.
function worth(p) {
  const d = 1.05 / p;
  if (S.dec) return (Math.ceil(d * 20 - 1e-9) / 20).toFixed(2);
  const f = FRACS.find((x) => x[0] / x[1] >= d - 1 - 1e-9);
  return f ? (f[0] === f[1] ? "Evens" : `${f[0]}/${f[1]}`) : `${Math.ceil(d - 1)}/1`;
}

/* ---------- words ---------- */
const when = (iso, o) => new Intl.DateTimeFormat("en-GB", { timeZone: "Europe/London", ...o }).format(new Date(iso));
const dayKey = (iso) => when(iso, { weekday: "short", day: "numeric", month: "short" });
const time = (iso) => when(iso, { hour: "2-digit", minute: "2-digit" });
const betName = (f, s) => ({
  H: `${f.h} to win`, A: `${f.a} to win`, D: "Draw", O: "Over 2.5 goals", U: "Under 2.5 goals",
  O1: "Over 1.5 goals", O3: "Over 3.5 goals", B: "Both teams to score",
  HD: `${f.h} or draw`, DA: `${f.a} or draw`,
}[s]);
const game = (f) => `${f.h} v ${f.a}`;
const ord = (n) => n + (n % 100 > 10 && n % 100 < 14 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th");
const why = (xs) => (xs?.length ? `<ul class="why">${xs.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : "");
const upcoming = () => D.fixtures.filter((f) => new Date(f.ko) > Date.now());

/* ---------- best bets ---------- */
const chipFor = (k, v, t) => `<button class="chip" data-act="set" data-k="${k}" data-v="${esc(v)}" aria-pressed="${S[k] === v}">${esc(t)}</button>`;
function chosen() {
  const all = upcoming(), days = [...new Set(all.map((f) => dayKey(f.ko)))];
  if (S.day !== "all" && !days.includes(S.day)) S.day = "all";
  const chips = `<div class="chips">${chipFor("lg", "all", "All leagues")}${Object.entries(SHORT).map(([k, v]) => chipFor("lg", k, v)).join("")}</div>
    <div class="chips">${chipFor("day", "all", "All days")}${days.map((d) => chipFor("day", d, d)).join("")}</div>`;
  return [chips, all.filter((f) => (S.lg === "all" || f.lg === S.lg) && (S.day === "all" || dayKey(f.ko) === S.day))];
}
const KIND = { likely: "Most likely", safer: "Safer option", tip: "Our stats rate it higher" };
function moved(f, s) {
  const m = f.moves?.[s], now = f.odds[s]?.avg;
  if (!now || !m || Math.abs(1 / now - 1 / m.from) < 0.015) return "";
  return `${now < m.from ? "Shortened" : "Drifted"} from ${price(m.from)} on ${dayKey(m.at)}`;
}
// "Our stats 62%, market 58%"
const versus = (f, s) => `Our stats <b>${pct(f.p[s])}</b>${f.mk[s] ? `, market ${pct(f.mk[s])}` : ""}`;
function option(f, x) {
  const d = offered(f.odds[x.s]);
  return `<div class="opt"><div class="row sp"><div><span class="tag ${x.kind === "tip" ? "good" : ""}">${KIND[x.kind]}</span><h3>${esc(betName(f, x.s))}</h3></div>${d ? addBtn(f, x.s) : ""}</div>
    <div class="small">${versus(f, x.s)} · ${d ? `average price <b>${price(d)}</b>` : `take <b>${worth(f.p[x.s])}</b> or bigger`}</div>
    <div class="muted">${[...(x.why || []).slice(0, 2), moved(f, x.s)].filter(Boolean).map(esc).join(". ")}</div></div>`;
}
function readyCard(f, b, i) {
  return `<div class="opt"><div class="row sp"><div><span class="tag">${esc(b.name)}</span><div class="small"><b>${pct(b.p)}</b> chance · take <b>${worth(b.p)}</b> or bigger</div></div>
    <button class="add" data-act="ready" data-id="${esc(f.id)}" data-i="${i}">Open</button></div>
    <ul class="why">${b.legs.map((l) => { const x = legInfo(f, l.key); return x ? `<li>${esc(x.label)}, ${pct(x.p)}</li>` : ""; }).join("")}</ul></div>`;
}
function best() {
  const [chips, fs] = chosen();
  if (!fs.length) return chips + `<p>No games coming up for this choice. Try another league or day.</p>`;
  const top = fs.flatMap((f) => f.tips.map((x) => ({ f, ...x }))).sort((a, b) => b.edge - a.edge).slice(0, 5);
  let h = chips + `<h2 style="margin-top:8px">Strongest tips</h2>${trackRecord()}`, last = "";
  h += top.length ? top.map((x) => tipCard(x.f, x.s, x.why)).join("") : `<p class="small muted">Our stats do not beat the average price on any of these games.</p>`;
  h += `<h2>Every game</h2>`;
  const order = [...fs].sort((a, b) => (dayKey(a.ko) === dayKey(b.ko) ? a.lg.localeCompare(b.lg) : 0) || a.ko.localeCompare(b.ko));
  for (const f of order) {
    const d = dayKey(f.ko);
    if (d !== last) { h += `<h2>${d}</h2>`; last = d; }
    h += `<section class="card"><button class="teams" data-act="game" data-id="${esc(f.id)}"><b>${esc(game(f))}</b><span>${SHORT[f.lg]} · ${time(f.ko)}</span></button>
      ${f.best.map((x) => option(f, x)).join("")}
      ${f.bb?.ready?.length ? `<details ${f === order[0] ? "open" : ""}><summary>Bet builders for this game</summary>${f.bb.ready.map((b, i) => readyCard(f, b, i)).join("")}</details>` : ""}</section>`;
  }
  return h;
}

/* ---------- accas ---------- */
const readyAccas = (fs) => {
  const leg = (f, s) => ({ f, s, p: f.p[s], mk: f.mk[s], d: offered(f.odds[s]) });
  const safe = fs.filter((f) => f.pick && offered(f.odds[f.pick.s]) >= 1.12).map((f) => leg(f, f.pick.s)).sort((a, b) => b.p - a.p);
  const tips = fs.filter((f) => f.tips.length).map((f) => leg(f, f.tips[0].s)).sort((a, b) => b.p * b.d - a.p * a.d);
  return [["Best tips double", tips.slice(0, 2), 2], ["Best tips 4-fold", tips.slice(0, 4), 4], ["Safest double", safe.slice(0, 2), 2], ["Safest 4-fold", safe.slice(0, 4), 4], ["Safest 6-fold", safe.slice(0, 6), 6]].filter(([, l, n]) => l.length === n);
};
function readyAccaCards(fs) {
  const xs = readyAccas(fs);
  if (!xs.length) return "";
  return `<h2>Ready-made accas</h2>` + xs.map(([name, ls]) => {
    const p = product(ls.map((l) => l.p)), d = product(ls.map((l) => l.d));
    return `<div class="card"><div class="row sp"><div><h3>${name}</h3><div class="small"><b>${price(d)}</b> at average prices<br>Our stats <b>${pct(p)}</b>, market ${pct(product(ls.map((l) => l.mk)))}</div></div>
      <button class="add" data-act="readyacca" data-legs="${esc(JSON.stringify(ls.map((l) => ({ id: l.f.id, s: l.s }))))}">Use</button></div>
      <ul class="why">${ls.map((l) => `<li>${esc(betName(l.f, l.s))} (${esc(game(l.f))}), ${price(l.d)}</li>`).join("")}</ul></div>`;
  }).join("");
}
const inAcca = (id, s) => S.acca.some((l) => l.id === id && l.s === s);
function addBtn(f, s) {
  const on = inAcca(f.id, s);
  return `<button class="add" data-act="acca" data-id="${esc(f.id)}" data-s="${s}" aria-pressed="${on}">${on ? "Added" : "Add"}</button>`;
}
function tipCard(f, s, reasons) {
  return `<div class="card"><div class="row sp"><div><h3>${esc(betName(f, s))}</h3>
    <div class="muted">${esc(game(f))} · ${SHORT[f.lg]} · ${dayKey(f.ko)} ${time(f.ko)}</div></div>${addBtn(f, s)}</div>
    <div class="nums"><div><b>${pct(f.p[s])}</b>our stats</div><div><b>${pct(f.mk[s])}</b>market</div><div><b>${price(offered(f.odds[s]))}</b>average price</div><div><b>${price(1 / f.p[s])}</b>our price</div></div>
    ${why(reasons)}</div>`;
}
function trackRecord() {
  const t = D.test?.tips;
  if (!t?.n) return "";
  const r = Math.round(t.roi * 1000) / 10;
  const shaky = Math.abs(t.roi) < 2 * t.se;
  return `<p class="small muted">How tips like these did on ${D.test.matches.toLocaleString("en-GB")} past games: ${t.n.toLocaleString("en-GB")} tips, ${pct(t.won / t.n)} won. Backing them all at the average price would have
    ${Math.abs(r) < 1 ? "<b>roughly broken even</b>" : `<b class="${r < 0 ? "bad" : "good"}">${r < 0 ? "lost" : "made"} ${Math.abs(r)}p for every £1 staked</b>`}.${shaky ? ` That is too few tips to be sure: luck alone could move it by ${Math.round(t.se * 200)}p either way.` : ""}</p>`;
}
function accas() {
  const [chips, fs] = chosen();
  const likely = fs.filter((f) => f.pick && f.p[f.pick.s] >= 0.5).sort((a, b) => b.p[b.pick.s] - a.p[a.pick.s]).slice(0, 8);
  let h = chips;
  if (!fs.length) return h + `<p>No games coming up for this choice. Try another league or day.</p>`;
  h += readyAccaCards(fs);
  h += `<h2>Most likely to land</h2><p class="small muted">Safest picks for an acca. Likely does not mean good value.</p>`;
  h += likely.map((f) => tipCard(f, f.pick.s, f.pick.why)).join("") || `<p class="muted">No strong favourites with prices yet.</p>`;
  h += `<h2>All games</h2><p class="small muted">Tap a price to add it to your acca, or the teams for form and past meetings.</p>`;
  let last = "";
  for (const f of fs) {
    const d = dayKey(f.ko);
    if (d !== last) { h += `<h3 style="margin:16px 0 8px">${d}</h3>`; last = d; }
    h += `<div class="game"><button class="teams" data-act="game" data-id="${esc(f.id)}"><b>${esc(game(f))}</b><span>${SHORT[f.lg]} · ${time(f.ko)}</span></button><div class="prices">` +
      [["H", "Home"], ["D", "Draw"], ["A", "Away"], ["O", "Over 2.5"], ["U", "Under 2.5"]].map(([s, t]) =>
        `<button class="price" data-act="acca" data-id="${esc(f.id)}" data-s="${s}" aria-pressed="${inAcca(f.id, s)}" ${f.odds[s] ? "" : "disabled"}>${price(offered(f.odds[s]))}<small>${t}</small></button>`).join("") + `</div></div>`;
  }
  return h;
}
const outcome = (g) => (g.f > g.a ? "W" : g.f < g.a ? "L" : "D");
function formRow(t) {
  const x = D.teams[t] || { recent: [] };
  const g = x.recent.slice(-6).reverse();
  const at = (v) => { const y = x.recent.filter((r) => r.v === v); return `${y.filter((r) => outcome(r) === "W").length} wins in ${y.length} ${v === "H" ? "at home" : "away"}`; };
  return `<div class="card"><div class="row sp"><h3>${esc(t)}</h3><span class="muted">${x.pos ? `${ord(x.pos)}, ${x.pts} pts` : ""}</span></div>
    <div style="margin:8px 0">${g.map((r) => `<span class="pill ${outcome(r)}" title="${esc(`${r.f}-${r.a} v ${r.o}`)}">${outcome(r)}</span>`).join("") || "No recent games"}</div>
    <div class="muted">Latest first: ${g.map((r) => `${r.f}–${r.a} ${r.v === "H" ? "v" : "at"} ${esc(r.o)}`).join(" · ")}</div>
    <div class="muted" style="margin-top:4px">Last ${x.recent.length}: ${at("H")}, ${at("A")}</div></div>`;
}
function gameSheet(f) {
  const rows = ["H", "D", "A", "O", "U"].filter((s) => f.odds[s]);
  return `<div class="row sp"><h2 style="margin:10px 0">${esc(game(f))}</h2><button class="ghost" data-act="close">Close</button></div>
    <p class="muted" style="margin-top:0">${SHORT[f.lg]} · ${dayKey(f.ko)} ${time(f.ko)}</p>
    <h2>Recent form</h2>${formRow(f.h)}${formRow(f.a)}
    <h2>Past meetings</h2><div class="card">${f.h2h.length ? `<table><tr><th>Date</th><th>Score</th></tr>${f.h2h.slice().reverse().map((m) => `<tr><td>${when(m.d, { day: "numeric", month: "short", year: "numeric" })}</td><td>${esc(m.h)} ${m.hg}–${m.ag} ${esc(m.a)}</td></tr>`).join("")}</table>` : "No league meetings in the last six seasons."}</div>
    <h2>Prices and chances</h2><div class="card">${rows.length ? `<table><tr><th>Bet</th><th>Our stats</th><th>Market</th><th>Average</th><th>Sky Bet</th></tr>
    ${rows.map((s) => `<tr><td>${esc(betName(f, s))}</td><td><b>${pct(f.p[s])}</b></td><td>${pct(f.mk[s])}</td><td>${price(f.odds[s].avg)}</td><td>${price(f.odds[s].sky)}</td></tr>`).join("")}</table>
    ${rows.map((s) => moved(f, s) && `<p class="small" style="margin:6px 0 0">${esc(betName(f, s))}: ${moved(f, s).toLowerCase()}</p>`).filter(Boolean).join("")}
    <p class="muted">${f.fetched ? `Prices from ${dayKey(f.fetched)} ${time(f.fetched)}.` : "Daily average prices."}</p>` : "No prices yet."}
    <p class="small">Both teams to score: ${pct(f.p.B)}. Over 1.5 goals: ${pct(f.p.O1)}. Over 3.5 goals: ${pct(f.p.O3)}. Expected goals: ${f.goals[0]}–${f.goals[1]}.</p></div>`;
}

/* ---------- build a bet ---------- */
const TEAM_BETS = { corners: "corners", cards: "cards", tshots: "shots", tsot: "sot", saves: "saves", most: "corners" };
const NOUN = { corners: "corners", cards: "cards", tshots: "shots", tsot: "shots on target", saves: "saves" };
const teamBet = (f, k, who, n) => (k === "most" ? { h: `${f.h} to win most corners`, a: `${f.a} to win most corners`, d: "Equal corners" }[who]
  : `${{ t: "Match", h: f.h, a: f.a }[who]}${k === "saves" ? " keeper" : ""} ${n}+ ${NOUN[k]}`);
const plFx = () => upcoming().filter((f) => f.bb);
function legInfo(f, key) {
  const [k, who, n] = key.split("|");
  if (k === "res") return { label: betName(f, who), p: f.p[who] };
  if (TEAM_BETS[k]) return { label: teamBet(f, k, who, n), p: f.bb.curve[k][who][+n] };
  const r = f.bb.players.find((x) => x.id === who), p = D.pl.players[who];
  return r && p ? { label: `${p.name} ${pword(k, +n)}`, p: chanceOf(r, k, +n), sub: S.sub } : null;
}
// A player's expected count of something. With Super Sub, his replacement's count is added to his.
const expects = (r, k) => -Math.log(1 - Math.min(r[k][0], 0.999)) * (S.sub ? 90 / r.mins : 1);
const chanceOf = (r, k, n) => (S.sub ? 1 - upTo(expects(r, k), 1)[n - 1] : r[k][n - 1]);
const pword = (k, n) => ({ shots: `${n}+ shot${n > 1 ? "s" : ""}`, sot: `${n}+ shot${n > 1 ? "s" : ""} on target`, fouls: `${n}+ foul${n > 1 ? "s" : ""}`, fouled: `to be fouled ${n}+ time${n > 1 ? "s" : ""}`, goals: n > 1 ? `to score ${n}+` : "to score", yel: "to be booked" }[k]);
const STATS = { shots: ["Shots", [1, 2, 3]], sot: ["On target", [1, 2]], yel: ["Booked", [1]], goals: ["Scorer", [1, 2]], fouls: ["Fouls", [1, 2, 3]], fouled: ["Fouls won", [1, 2, 3]] };
const full = (p) => p.mins / 90;
const logged = (p, k) => p.log.filter((g) => g.s && g[k] != null);
const lastFew = (p, k) => { const g = logged(p, k).slice(-5); return g.length >= 3 ? ` <span>last ${g.length}: ${g.map((x) => x[k]).join(" ")}</span>` : ""; };
const thin = (p) => full(p) < 5;

// The headings under each game. "cols" are the columns of its heatmap.
const HEADS = {
  all: { t: "All", say: "Each player's chance of at least one." },
  res: { t: "Result" },
  shots: { t: "Shots", cols: [1, 2, 3, 4], say: "Chance of each player having this many shots." },
  sot: { t: "On target", cols: [1, 2, 3], say: "Chance of each player having this many shots on target." },
  goals: { t: "Scorers", cols: [1, 2], say: "Chance of each player scoring." },
  fouls: { t: "Fouls", cols: [1, 2, 3, 4], say: "Chance of each player giving away this many fouls." },
  fouled: { t: "Fouls won", cols: [1, 2, 3, 4], say: "Chance of each player being fouled this many times." },
  yel: { t: "Cards", cols: [1], say: "Chance of each player being booked." },
  corners: { t: "Corners" },
  saves: { t: "Saves" },
};
const ALL = [["shots", "Shot"], ["sot", "On target"], ["fouls", "Foul"], ["fouled", "Fouled"], ["yel", "Card"], ["goals", "Goal"]];
const STEPS = 12; // shades in the heatmap; each shade means the same chance on every heading
const shade = (p) => Math.min(STEPS - 1, Math.floor(p * STEPS));
const hot = (key, p, label) => `<td><button class="hot h${shade(p)}" data-act="leg" data-key="${esc(key)}" aria-pressed="${S.bb.legs.includes(key)}" aria-label="${esc(label)}, ${pct(p)}">${p > 0.99 ? "99%" : pct(p)}</button></td>`;
const hotTable = (wide, heads, rows) => `<table class="hm" style="--name:${wide}%"><tr><td></td>${heads.map((x) => `<th scope="col">${x}</th>`).join("")}</tr>${rows}</table>`;
function usual(p, k) {
  if (k === "yel") return `booked in ${p.ks} of ${p.ls} starts`;
  if (k === "goals") return `${p.goals} goal${p.goals === 1 ? "" : "s"}${p.pens ? ", takes penalties" : ""}`;
  return `${(p[k] / full(p)).toFixed(1)} a game${lastFew(p, k)}`;
}
function playerHeat(f, side, k) {
  const all = k === "all", P = D.pl.players, by = all ? "shots" : k;
  const lately = (p) => p.log.slice(-4).filter((g) => g.s).length;
  let rs = f.bb.players.filter((r) => r.side === side && (k === "yel" || P[r.id].pos !== "GK"));
  if (!S.everyone) rs = rs.sort((x, y) => P[y.id].reg - P[x.id].reg || lately(P[y.id]) - lately(P[x.id]) || P[y.id].starts - P[x.id].starts).slice(0, k === "yel" ? 11 : 10);
  rs.sort((x, y) => y[by][0] - x[by][0]);
  const cols = all ? ALL.map(([s]) => [s, 1]) : HEADS[k].cols.map((n) => [k, n]);
  const heads = all ? ALL.map(([, t]) => t) : k === "yel" ? ["Booked"] : k === "goals" ? ["Scores", "2 or more"] : HEADS[k].cols.map((n) => `${n}+`);
  return `<h3 class="side">${esc(f[side])}</h3>` + hotTable({ all: 28, yel: 66, goals: 48 }[k] || 41, heads, rs.map((r) => {
    const p = P[r.id], note = [all ? "" : usual(p, k), p.status === "d" ? `<span class="bad">doubtful</span>` : "", thin(p) ? "few games" : ""].filter(Boolean).join(" · ");
    return `<tr><th scope="row">${esc(p.name)}${note ? `<small>${note}</small>` : ""}</th>${cols.map(([s, n]) => hot(`${s}|${r.id}|${n}`, chanceOf(r, s, n), `${p.name} ${pword(s, n)}`)).join("")}</tr>`;
  }).join(""));
}
function teamHeat(f, k, each, both) {
  const b = f.bb, [eh, ea] = b.exp[TEAM_BETS[k]], keeper = k === "saves" ? " keeper" : "", name = { t: "Both teams", h: f.h + keeper, a: f.a + keeper }, exp = { t: eh + ea, h: eh, a: ea };
  const rows = (whos, ns) => hotTable(ns.length > 5 ? 29 : 34, ns.map((n) => `${n}+`), whos.map((w) => `<tr><th scope="row">${esc(name[w])}<small>expect ${exp[w].toFixed(1)}</small></th>${ns.map((n) => hot(`${k}|${w}|${n}`, b.curve[k][w][n], teamBet(f, k, w, n))).join("")}</tr>`).join(""));
  if (!both) return rows(["h", "a"], each);
  const weak = D.pl.check?.[`${k}|t`]?.gain > 0.004 ? "" : `<p class="small muted">When tested, our totals for both teams together were no better than quoting the league average. Each team's own ${k} did better.</p>`;
  return `<h3 class="side">Each team</h3>${rows(["h", "a"], each)}<h3 class="side">Both teams together</h3>${weak}${rows(["t"], both)}`;
}
// One pick per row, for bets that either happen or do not.
const listHeat = (f, keys) => hotTable(66, ["Chance"], keys.map((key) => { const x = legInfo(f, key); return `<tr><th scope="row">${esc(x.label)}</th>${hot(key, x.p, x.label)}</tr>`; }).join(""));
const superSub = () => `<button class="switch" role="switch" data-act="supersub" aria-checked="${S.sub}"><span>Super Sub<small>Adds the replacement's count if a player is taken off</small></span><i></i></button>`;
function build() {
  const fs = plFx();
  if (!fs.length) return `<p>No Premier League games with stats in the next 10 days.</p>`;
  let f = fxById[S.bb.fx];
  if (!f || !fs.includes(f)) { f = fs[0]; S.bb = { fx: f.id, legs: [] }; }
  const k = HEADS[S.head] ? S.head : "all", ref = D.pl.refs[f.bb.ref], days = [...new Set(fs.map((x) => dayKey(x.ko)))];
  const key = `<div class="key" aria-hidden="true"><span>Less likely</span><i>${Array.from({ length: STEPS }, (_, i) => `<b class="h${i}"></b>`).join("")}</i><span>More likely</span></div>`;
  let h = `<label for="bbfx">Game</label><select id="bbfx" data-chg="bbfx">${days.map((d) => `<optgroup label="${d}">${fs.filter((x) => dayKey(x.ko) === d).map((x) => `<option value="${esc(x.id)}" ${x === f ? "selected" : ""}>${esc(game(x))}, ${time(x.ko)}</option>`).join("")}</optgroup>`).join("")}</select>
    <div class="heads">${Object.entries(HEADS).map(([v, x]) => chipFor("head", v, x.t).replace(`aria-pressed="${S.head === v}"`, `aria-pressed="${k === v}"`)).join("")}</div>`;
  if (k === "corners") return `${h}<p class="small">Chance of at least this many corners.</p>${key}${teamHeat(f, k, [3, 4, 5, 6, 7], [7, 8, 9, 10, 11])}<h3 class="side">Most corners</h3>${listHeat(f, ["most|h|1", "most|a|1", "most|d|1"])}`;
  const hard = ["h", "a"].some((w) => (D.pl.check?.[`saves|${w}`]?.gain ?? 0) < 0.02);
  if (k === "saves") return `${h}<p class="small">Chance of each goalkeeper making at least this many saves.</p>${key}${teamHeat(f, k, [2, 3, 4, 5, 6])}${hard ? `<p class="small muted">Saves are hard to predict. When tested, these were only slightly better than quoting the league average.</p>` : ""}`;
  if (k === "res") return `${h}<p class="small">Tap a square to add it to your bet.</p>${key}<h3 class="side">Result</h3>${listHeat(f, ["H", "D", "A", "HD", "DA"].map((s) => `res|${s}|1`))}<h3 class="side">Goals</h3>${listHeat(f, ["O1", "O", "O3", "U", "B"].map((s) => `res|${s}|1`))}`;
  if (k === "shots") h += `<h2>Team shots</h2><p class="small">Chance of each team having at least this many shots.</p>${key}${teamHeat(f, "tshots", [8, 10, 12, 14, 16, 18])}<h2>Player shots</h2>`;
  if (k === "sot") h += `<h2>Team shots on target</h2><p class="small">Chance of each team having at least this many on target.</p>${key}${teamHeat(f, "tsot", [2, 3, 4, 5, 6, 7])}<h2>Player shots on target</h2>`;
  h += `<p class="small">${HEADS[k].say} Tap a square to add it to your bet.</p>${["shots", "sot"].includes(k) ? "" : key}${superSub()}`;
  if (k === "yel") h += `<p class="small">${f.bb.ref ? `Referee: <b>${esc(f.bb.ref)}</b>${ref ? `, ${ref.avg.toFixed(1)} cards a game over ${ref.n} games` : ""}.` : "Referee not announced yet."}</p>`;
  h += playerHeat(f, "h", k) + playerHeat(f, "a", k);
  h += `<button class="ghost" data-act="everyone">${S.everyone ? "Show likely starters only" : "Show the rest of the squads"}</button><p class="muted">These are the chances if the player starts, so check the line-ups first.</p>`;
  if (k === "yel") h += `<h2>Team cards</h2><p class="small">Chance of at least this many cards. Yellows and reds each count as one.</p>${teamHeat(f, "cards", [1, 2, 3, 4, 5], [2, 3, 4, 5, 6])}${matchups(f)}`;
  return h;
}
function basis() {
  const c = D.pl.playerCheck, tbl = (t, xs) => `<table><tr><th>${t}</th><th>We said</th><th>Happened</th></tr>${xs.map((x) => `<tr><td>${x.n.toLocaleString("en-GB")} times</td><td>${pct(x.said)}</td><td><b>${pct(x.did)}</b></td></tr>`).join("")}</table>`;
  return `<details><summary>What are these chances based on?</summary><div class="small">
    <p>Premier League match stats from this season and last. For each player we take:</p>
    <ul><li>how often they shoot, foul, score or get booked per 90 minutes</li><li>how long they usually play when they start</li><li>what is normal for their position, which counts more for players with few games</li><li>how many shots, fouls and goals this opponent usually allows</li><li>for cards, how strict the referee is</li></ul>
    <p>When you add more than one pick, we play the match out ${GAMES.toLocaleString("en-GB")} times and count how often they all land together. That matters because a team on top has more shots, wins more corners and is more likely to win. On past matches this came out much closer to what really happened than multiplying the chances.</p>
    ${c ? `<h3>Does it work?</h3><p>We replayed past games using only what was known beforehand, then compared our chance for each player with what happened.</p>${tbl("Booked", c.yel)}${tbl("Scored", c.goals)}<p>Shots and fouls cannot be checked game by game yet. We have started recording them, so that will come.</p>` : ""}</div></details>`;
}
function cell(box, team, pos) {
  const c = (D.pl.pos[box][team] || {})[pos];
  return c ? [c[0] + c[2], c[1] + c[3], c[0], c[1]] : null;
}
function matchups(f) {
  const out = [];
  for (const [t, o] of [[f.h, f.a], [f.a, f.h]]) {
    for (const pos of ["CB", "FB", "CM", "AM", "ST"]) {
      const all = D.pl.pos.all[pos], base = (all[1] + all[3]) / (all[0] + all[2]);
      const own = cell("for", t, pos), vs = cell("vs", o, pos);
      if (!own || !vs || own[0] < 25 || vs[0] < 25) continue;
      const a = own[1] / own[0], b = vs[1] / vs[0];
      if (a > base * 1.15 && b > base * 1.15) out.push([a * b, `${t} ${D.pl.posNames[pos].toLowerCase()}s are booked in ${pct(a)} of starts, and that position is booked in ${pct(b)} of starts against ${o}. Average is ${pct(base)}.`]);
    }
  }
  return out.length ? `<h2>Booking match-ups</h2><div class="card"><ul class="why" style="margin:0">${out.sort((x, y) => y[0] - x[0]).slice(0, 3).map((x) => `<li>${esc(x[1])}</li>`).join("")}</ul></div>` : "";
}

/* ---------- playing the match out ---------- */
// The same sums as tips/together.py, done here for whatever picks are tapped. Keep the two in step.
const PLAYED = ["goals", "sot", "shots", "corners", "cards", "fouls"], GAMES = 40000;
function random(seed) { // the same numbers every time, so a chance never flickers
  return () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function upTo(mean, spread) { // chance of k or fewer
  const r = mean / (spread - 1), even = spread <= 1.02, out = [];
  let p = even ? Math.exp(-mean) : (1 / spread) ** r, sum = 0;
  for (let k = 1; k <= 60; k++) { sum += p; out.push(Math.min(1, sum)); p *= even ? mean / k : ((k - 1 + r) / k) * (1 - 1 / spread); }
  return out;
}
function cuts(chances) { // points on a bell curve at which the count goes up by one
  const out = [];
  let x = -6, area = 0;
  for (const c of chances) { while (area < c && x < 6) { area += Math.exp(-x * x / 2) * 0.001 / 2.5066282746; x += 0.001; } out.push(x); }
  return out;
}
let played = null;
function playOut(f) {
  if (played?.f === f) return played;
  const { spread, low } = D.pl.link, rand = random(1), z = new Float64Array(12), n = { h: {}, a: {} }, steps = [];
  for (const [i, w] of ["h", "a"].entries()) for (const [j, s] of PLAYED.entries()) { n[w][s] = new Uint8Array(GAMES); steps.push([n[w][s], cuts(upTo(f.bb.exp[s][i], spread[j]))]); }
  for (let g = 0; g < GAMES; g++) {
    for (let i = 0; i < 12; i += 2) { const r = Math.sqrt(-2 * Math.log(1 - rand())), t = 2 * Math.PI * rand(); z[i] = r * Math.cos(t); z[i + 1] = r * Math.sin(t); }
    for (let i = 0; i < 12; i++) { let x = 0, k = 0; for (let j = 0; j <= i; j++) x += low[i][j] * z[j]; const [to, at] = steps[i]; while (k < 59 && x > at[k]) k++; to[g] = k; }
  }
  const avg = (a) => a.reduce((x, y) => x + y, 0) / GAMES;
  for (const [w, o] of ["ha", "ah"]) {
    n[w].saved = n[o].saves = n[w].sot.map((x, g) => Math.max(0, x - n[w].goals[g])); // on target, but kept out
    n[w].fouled = n[o].fouls;
    n[w].off = n[w].shots.map((x, g) => Math.max(0, x - n[w].goals[g] - n[w].saved[g]));
  }
  for (const w of "ha") n[w].avg = Object.fromEntries(["goals", "saved", "off", "fouls", "cards", "fouled"].map((s) => [s, Math.max(avg(n[w][s]), 1e-9)]));
  return (played = { f, n });
}
// The chance of every pick landing: the separate chances, times how much they help each other.
function together(f, ls) {
  if (ls.length < 2) return product(ls.map((l) => l.p));
  const { n } = playOut(f), rand = random(2), booked = D.pl.link.booked, sides = { h: [], a: [] }, got = {};
  const picks = ls.map((l) => { const [k, who, x] = l.k.split("|"); return { k, who, x: +x }; });
  for (const { k, who } of picks) {
    if (k === "res" || TEAM_BETS[k] || got[who]) continue;
    const r = f.bb.players.find((p) => p.id === who), A = n[r.side].avg, mu = Object.fromEntries(Object.keys(STATS).map((s) => [s, expects(r, s)]));
    const c = upTo(mu.fouls, 1), usually = booked.reduce((t, b, i) => t + b * ((i < booked.length - 1 ? c[i] : 1) - (i ? c[i - 1] : 0)), 0);
    got[who] = { goals: 0, sot: 0, shots: 0, fouls: 0, fouled: 0, yel: 0 };
    sides[r.side].push({ got: got[who], usually, goals: mu.goals / A.goals, saved: Math.max(0, mu.sot - mu.goals) / A.saved, off: Math.max(0, mu.shots - mu.sot) / A.off, fouls: mu.fouls / A.fouls, fouled: mu.fouled / A.fouled, cards: mu.yel / A.cards });
  }
  const hand = (w, g, ps, s, to) => { // one shot, foul or card at a time
    for (let i = n[w][s][g]; i > 0; i--) {
      let u = rand();
      for (const p of ps) { u -= s === "cards" ? p.cards * booked[Math.min(p.got.fouls, booked.length - 1)] / p.usually : p[s]; if (u < 0) { for (const t of to) p.got[t]++; break; } }
    }
  };
  const lands = ({ k, who, x }, g) => {
    const s = k === "res" ? "goals" : TEAM_BETS[k];
    if (!s) return got[who][k] >= x;
    const h = n.h[s][g], a = n.a[s][g];
    if (k === "res") return { H: h > a, D: h === a, A: h < a, HD: h >= a, DA: h <= a, O1: h + a > 1, O: h + a > 2, O3: h + a > 3, U: h + a < 3, B: h > 0 && a > 0 }[who];
    if (k === "most") return { h: h > a, a: a > h, d: h === a }[who];
    return { t: h + a, h, a }[who] >= x;
  };
  const alone = picks.map(() => 0);
  let all = 0;
  for (let g = 0; g < GAMES; g++) {
    for (const w of "ha") {
      const ps = sides[w];
      if (!ps.length) continue;
      for (const p of ps) for (const s in p.got) p.got[s] = 0;
      hand(w, g, ps, "goals", ["goals", "sot", "shots"]);
      hand(w, g, ps, "saved", ["sot", "shots"]);
      hand(w, g, ps, "off", ["shots"]);
      hand(w, g, ps, "fouls", ["fouls"]);
      hand(w, g, ps, "cards", ["yel"]);
      hand(w, g, ps, "fouled", ["fouled"]);
    }
    let ok = 1;
    for (let i = 0; i < picks.length; i++) { if (lands(picks[i], g)) alone[i]++; else ok = 0; }
    all += ok;
  }
  const ps = ls.map((l) => l.p);
  return Math.min(...ps, product(ps) * ((all || 0.5) / GAMES) / product(alone.map((x) => Math.max(x, 1) / GAMES)));
}

/* ---------- stats ---------- */
function stats() {
  const chip = (k, v, t) => `<button class="chip" data-act="set" data-k="${k}" data-v="${v}" aria-pressed="${S[k] === v}">${t}</button>`;
  if (!D.pl.teams) return `<p>Premier League stats could not be loaded in the last update.</p>`;
  let h = `<div class="chips">${chip("stab", "teams", "Teams")}${chip("stab", "pos", "Cards by position")}${chip("stab", "players", "Players")}${chip("stab", "refs", "Referees")}${chip("stab", "record", "Track record")}</div>`;
  if (S.stab === "teams") {
    const k = S.tstat, ts = Object.entries(D.pl.teams).sort((a, b) => b[1][k].for - a[1][k].for);
    h += `<div class="chips">${[["corners", "Corners"], ["cards", "Cards"], ["shots", "Shots"], ["sot", "On target"], ["fouls", "Fouls"]].map(([v, t]) => chip("tstat", v, t)).join("")}</div>
      <div class="card"><table><tr><th>Average per game</th><th>For</th><th>Against</th><th>Home</th><th>Away</th></tr>${ts.map(([t, x]) => `<tr><td>${esc(t)}</td><td><b>${x[k].for.toFixed(1)}</b></td><td>${x[k].vs.toFixed(1)}</td><td>${x[k].home?.toFixed(1) ?? "–"}</td><td>${x[k].away?.toFixed(1) ?? "–"}</td></tr>`).join("")}</table>
      <p class="muted">This season, Premier League. Home and Away are the team's own ${k === "sot" ? "shots on target" : k}.</p></div>`;
  } else if (S.stab === "pos") {
    const P = Object.keys(D.pl.posNames), all = D.pl.pos.all, box = D.pl.pos[S.side];
    const names = { GK: "Keeper", CB: "Centre-back", FB: "Full-back", CM: "Central mid", AM: "Winger / AM", ST: "Striker" };
    const row = (t, r) => `<tr><td>${esc(t)}</td>${P.map((p) => { const c = r[p]; if (!c) return "<td>–</td>"; const n = c[0] + c[2], x = (c[1] + c[3]) / n; return `<td style="background:rgba(var(--heat),${Math.min(0.55, x * 1.3).toFixed(2)})">${pct(x)}<small>${c[1] + c[3]}/${n}</small></td>`; }).join("")}</tr>`;
    h += `<div class="chips">${chip("side", "for", "Their own players")}${chip("side", "vs", "Players facing them")}</div>
      <div class="card"><p class="small" style="margin-top:0">How often a starter in each position is booked, this season and last. ${S.side === "vs" ? "Counts the opposition's players." : ""}</p>
      <div class="scroll"><table class="heat"><tr><th></th>${P.map((p) => `<th>${names[p]}</th>`).join("")}</tr>${row("League", all)}${Object.keys(D.pl.teams).map((t) => row(t, box[t] || {})).join("")}</table></div>
      <p class="muted">Small numbers are bookings / starts. Fewer than 30 starts can be luck. Promoted teams only have this season.</p></div>`;
  } else if (S.stab === "players") {
    const cols = { shots: "Shots", sot: "On target", fouls: "Fouls", fouled: "Fouled", yel: "Booked" };
    const val = (p) => (S.sort === "yel" ? p.ks / Math.max(p.ls, 1) : p[S.sort] / full(p));
    const ps = Object.values(D.pl.players).filter((p) => full(p) >= 4 && (S.ppos === "all" || p.pos === S.ppos) && (S.pteam === "all" || p.team === S.pteam)).sort((a, b) => val(b) - val(a)).slice(0, 50);
    h += `<div class="two"><select data-chg="pteam" aria-label="Team"><option value="all">All teams</option>${Object.keys(D.pl.teams).map((t) => `<option ${S.pteam === t ? "selected" : ""}>${esc(t)}</option>`).join("")}</select>
      <select data-chg="ppos" aria-label="Position"><option value="all">All positions</option>${Object.entries(D.pl.posNames).map(([k, v]) => `<option value="${k}" ${S.ppos === k ? "selected" : ""}>${v}</option>`).join("")}</select></div>
      <div class="card" style="margin-top:10px"><div class="scroll"><table><tr><th>Per 90 minutes</th>${Object.entries(cols).map(([k, t]) => `<th><button data-act="set" data-k="sort" data-v="${k}" aria-pressed="${S.sort === k}">${t}</button></th>`).join("")}</tr>
      ${ps.map((p) => `<tr><td>${esc(p.name)}<small>${esc(p.team)} · ${p.pos} · ${p.mins} mins</small></td>${Object.keys(cols).map((k) => `<td>${k === "yel" ? `${p.ks}/${p.ls}` : (p[k] / full(p)).toFixed(1)}</td>`).join("")}</tr>`).join("")}</table></div>
      <p class="muted">At least four full matches this season. Booked is bookings / starts. Tap a heading to sort.</p></div>`;
  } else if (S.stab === "record") {
    h += record();
  } else {
    h += `<div class="card"><table><tr><th>Referee</th><th>Games</th><th>Cards a game</th></tr>${Object.entries(D.pl.refs).filter(([, r]) => r.n >= 5).sort((a, b) => b[1].avg - a[1].avg).map(([n, r]) => `<tr><td>${esc(n)}</td><td>${r.n}</td><td><b>${r.avg.toFixed(1)}</b></td></tr>`).join("")}</table><p class="muted">Premier League, this season and last. At least five games.</p></div>`;
  }
  return h;
}

function record() {
  const r = D.record || {}, row = (n, x) => `<tr><td>${esc(n)}<small>${x.n.toLocaleString("en-GB")} marked</small></td><td>${pct(x.said)}</td><td><b>${pct(x.did)}</b></td></tr>`;
  const head = (t) => `<tr><th>${t}</th><th>We said</th><th>Landed</th></tr>`;
  const b = D.test?.hits && D.test, pc = (x) => `${(x * 100).toFixed(1)}%`;
  const past = !b ? "" : `<h2>Tested on past seasons</h2>
    <p class="small">${b.matches.toLocaleString("en-GB")} games from the last ${b.seasons} seasons, each predicted using only what was known before that week.</p>
    <div class="card"><h3>How often our pick was right</h3><table><tr><th>Bet</th><th>Our stats</th><th>Bookies' favourite</th></tr>
    ${[["Win, draw or lose", "result"], ["Over or under 2.5", "goals"], ...Object.entries(SHORT).map(([k, v]) => [`${v} results`, k])].filter(([, k]) => b.hits[k])
      .map(([n, k]) => `<tr><td>${n}<small>${b.hits[k].n.toLocaleString("en-GB")} games</small></td><td><b>${pc(b.hits[k].ours)}</b></td><td>${pc(b.hits[k].market)}</td></tr>`).join("")}</table></div>
    <div class="card"><h3>When we gave a chance, how often did it land?</h3><table>${head("Our chance")}
    ${b.bands.map((x) => row(x.from === 70 ? "70% or more" : `${x.from}–${x.from + 9}%`, { n: x.n, said: x.said, did: x.did })).join("")}</table></div>`;
  let h = `<h2 style="margin-top:8px">This season, live</h2><p class="small">Every prediction is saved before kick-off and marked afterwards. If we are any good, the two columns should be close.</p>`;
  if (!r.games) h += `<div class="card"><h3>Nothing marked yet</h3><p class="small" style="margin-bottom:0">${r.waiting ? `${r.waiting} games are saved and waiting for results.` : "Predictions are saved from 36 hours before kick-off."}</p></div>`;
  else {
    h += `<p class="small muted">${r.games} games since ${dayKey(r.since)}.${r.games < 100 ? " That is too few to judge by, so expect big gaps for now." : ""}</p>`;
    const own = [["Our best match options", r.best], ["Strongest builder options", r.top], ["Ready-made builders", r.ready]].filter(([, x]) => x);
    if (own.length) h += `<h2>What we suggested</h2><div class="card"><table>${head("Suggestion")}${own.map(([n, x]) => row(n, x)).join("")}</table></div>`;
    if (r.tips) h += `<div class="card small">Tips our stats rated higher than the price: ${r.tips.won} of ${r.tips.n} won. £1 on each would be <b class="${r.tips.profit < 0 ? "bad" : "good"}">${r.tips.profit < 0 ? "down" : "up"} £${Math.abs(r.tips.profit).toFixed(2)}</b>.</div>`;
    h += `<h2>By type of bet</h2><div class="card"><table>${head("Type")}${r.groups.map((g) => row(g.name, g)).join("")}</table></div>
      <h2>By how sure we were</h2><div class="card"><table>${head("Our chance")}${r.bands.map((b) => row(`${b.from}–${b.to}%`, b)).join("")}</table></div>`;
  }
  return h + past;
}

/* ---------- tip checker ---------- */
const MATCH_BETS = [["H", "Home win"], ["D", "Draw"], ["A", "Away win"], ["O1", "Over 1.5 goals"], ["O", "Over 2.5 goals"], ["O3", "Over 3.5 goals"], ["U", "Under 2.5 goals"], ["B", "Both teams to score"]];
const lands = {
  O1: (g) => g.f + g.a > 1, O: (g) => g.f + g.a > 2, O3: (g) => g.f + g.a > 3, U: (g) => g.f + g.a < 3, B: (g) => g.f > 0 && g.a > 0,
};
const dots = (xs) => xs.map((x) => `<span class="pill ${x ? "y" : ""}">${x ? "✓" : "–"}</span>`).join("");
function verdict(p, d, note) {
  let v = "";
  if (d) {
    const e = p * d - 1, pence = Math.round(Math.abs(e) * 100);
    const [c, t] = e > 0.05 ? ["g", "Good price, if our estimate is right"] : e > -0.05 ? ["", "About the right price"] : ["b", "Poor price"];
    v = `<div class="verdict ${c}"><div class="big">${t}</div><div>At ${price(d)} it needs to land ${pct(1 / d)} of the time. We make it ${pct(p)}, so you would expect to ${e >= 0 ? "make" : "lose"} about ${pence}p per £1.</div></div>`;
  }
  return `<div class="nums"><div><b>${pct(p)}</b>our chance</div><div><b>${price(1 / Math.max(p, 0.001))}</b>fair price</div></div>${v}${note ? `<p class="muted">${note}</p>` : ""}`;
}
function tipResult() {
  const t = S.tip, d = readPrice(t.price);
  const bad = t.price && !d ? `<p class="bad">Enter odds like 3.5 or 5/2.</p>` : "";
  if (t.kind === "match") {
    const f = fxById[t.fx];
    if (!f) return "";
    let p, rows;
    if (TEAM_BETS[t.bet.split("|")[0]]) {
      const [k, , n] = t.bet.split("|");
      if (!f.bb) return `<p>Corners and cards are only covered for the Premier League.</p>`;
      p = f.bb.curve[k].t[+n];
      rows = [f.h, f.a].map((x) => [x, D.teams[x].recent.filter((g) => g[k[0]] != null).slice(-10).map((g) => g[k[0]] >= +n)]);
    } else {
      p = f.p[t.bet];
      const r = (x) => (D.teams[x]?.recent || []).slice(-10);
      const win = (w) => (g) => outcome(g) === w;
      const fn = { H: [win("W"), win("L")], A: [win("L"), win("W")], D: [win("D"), win("D")] }[t.bet] || [lands[t.bet], lands[t.bet]];
      const note = { H: ["wins", "defeats"], A: ["defeats", "wins"], D: ["draws", "draws"] }[t.bet] || ["", ""];
      rows = [[`${f.h} ${note[0]}`, r(f.h).map(fn[0])], [`${f.a} ${note[1]}`, r(f.a).map(fn[1])]];
    }
    return `${bad}<div class="card">${verdict(p, d)}<h3 style="margin-top:16px">Last 10 league games</h3>${rows.map(([x, xs]) => `<p class="small" style="margin:10px 0 4px">${esc(x)}: <b>${xs.filter(Boolean).length} of ${xs.length}</b></p>${dots(xs)}`).join("")}</div>`;
  }
  const [k, n] = t.pbet.split("|"), p = D.pl.players?.[t.player];
  if (!p) return "";
  const f = plFx().find((x) => x.bb.players.some((r) => r.id === p.id));
  if (!f) return `<p>${esc(p.name)} is injured, suspended or has no game coming up.</p>`;
  const r = f.bb.players.find((x) => x.id === p.id), starts = p.log.filter((g) => g.s);
  const hist = { yel: "k", goals: "g" }[k], rec = logged(p, k);
  const seen = !hist && rec.length >= 3 ? `<h3 style="margin-top:16px">Last ${rec.length} starts we have recorded</h3><p class="small" style="margin:10px 0 4px"><b>${rec.filter((g) => g[k] >= +n).length} of ${rec.length}</b></p>${dots(rec.map((g) => g[k] >= +n))}` : hist && +n === 1 ? `<h3 style="margin-top:16px">Last ${starts.length} starts</h3><p class="small" style="margin:10px 0 4px"><b>${starts.filter((g) => g[hist]).length} of ${starts.length}</b></p>${dots(starts.map((g) => g[hist]))}`
    : `<p class="small">${(p[k] / full(p)).toFixed(2)} per 90 minutes this season${p.last && p.last.mins > 450 ? `, ${(p.last[k] / (p.last.mins / 90)).toFixed(2)} last season` : ""}.</p>`;
  const notes = [`For ${game(f)}, if they start.`, thin(p) ? "Based on few games, so treat it with care." : "", p.status === "d" ? p.news : ""].filter(Boolean).map(esc).join(" ");
  return `${bad}<div class="card"><h3>${esc(p.name)} ${pword(k, +n)}</h3>${verdict(r[k][+n - 1], d, notes)}${seen}</div>`;
}
function check() {
  const t = S.tip, fs = upcoming(), opt = (v, l, on) => `<option value="${esc(v)}" ${on ? "selected" : ""}>${esc(l)}</option>`;
  if (!fs.length) return `<p>No games coming up.</p>`;
  if (!fxById[t.fx] || !fs.includes(fxById[t.fx])) t.fx = fs[0].id;
  const kinds = `<div class="chips">${[["match", "Match bet"], ["player", "Player bet"]].map(([v, l]) => `<button class="chip" data-act="kind" data-v="${v}" aria-pressed="${t.kind === v}">${l}</button>`).join("")}</div>`;
  let h = `<p class="small muted">Got a tip? See how often it lands and what price would be fair.</p>${kinds}`;
  if (t.kind === "match") {
    const f = fxById[t.fx];
    const extra = f.bb ? [["corners", [8, 9, 10, 11, 12]], ["cards", [3, 4, 5, 6]]].flatMap(([k, ns]) => ns.map((n) => [`${k}|t|${n}`, `${n} or more ${k}`])) : [];
    const bets = [...MATCH_BETS, ...extra];
    if (!bets.some(([v]) => v === t.bet)) t.bet = "H";
    h += `<label for="tfx">Match</label><select id="tfx" data-chg="tip.fx">${Object.keys(SHORT).map((lg) => { const x = fs.filter((g) => g.lg === lg); return x.length ? `<optgroup label="${SHORT[lg]}">${x.map((g) => opt(g.id, `${game(g)}, ${dayKey(g.ko)}`, g.id === t.fx)).join("")}</optgroup>` : ""; }).join("")}</select>
      <div class="two"><div><label for="tbet">Bet</label><select id="tbet" data-chg="tip.bet">${bets.map(([v, l]) => opt(v, l, v === t.bet)).join("")}</select></div>`;
  } else {
    const ids = [...new Set(plFx().flatMap((f) => f.bb.players.map((r) => r.id)))].map((i) => D.pl.players[i]).sort((a, b) => a.team.localeCompare(b.team) || a.name.localeCompare(b.name));
    if (!ids.length) return h + `<p>No Premier League players to show right now.</p>`;
    if (!ids.some((p) => p.id === t.player)) t.player = ids[0].id;
    const teams = [...new Set(ids.map((p) => p.team))];
    const bets = Object.entries(STATS).flatMap(([k, [, ns]]) => ns.map((n) => [`${k}|${n}`, pword(k, n)]));
    h += `<label for="tpl">Player</label><select id="tpl" data-chg="tip.player">${teams.map((x) => `<optgroup label="${esc(x)}">${ids.filter((p) => p.team === x).map((p) => opt(p.id, p.name, p.id === t.player)).join("")}</optgroup>`).join("")}</select>
      <div class="two"><div><label for="tbet">Bet</label><select id="tbet" data-chg="tip.pbet">${bets.map(([v, l]) => opt(v, l, v === t.pbet)).join("")}</select></div>`;
  }
  return h + `<div><label for="tprice">Odds offered</label><input id="tprice" data-inp="tip.price" placeholder="3.5" autocomplete="off" value="${esc(t.price)}"></div></div><div id="tipout" style="margin-top:14px">${tipResult()}</div>`;
}

/* ---------- slips ---------- */
function accaLegs() { return S.acca.map((l) => ({ ...l, f: fxById[l.id] })).filter((l) => l.f && l.f.odds[l.s] && new Date(l.f.ko) > Date.now()); }
function bbLegs() { const f = fxById[S.bb.fx]; return f?.bb && new Date(f.ko) > Date.now() ? S.bb.legs.map((k) => ({ k, ...legInfo(f, k) })).filter((l) => l.label) : []; }
const product = (xs) => xs.reduce((a, b) => a * b, 1);
const fine = (p) => (p >= 0.1 ? pct(p) : p >= 0.001 ? `${(p * 100).toFixed(1)}%` : "under 0.1%");
function bbChance(ls) {
  const f = fxById[S.bb.fx], same = (b) => b.legs.length === ls.length && b.legs.every((l) => S.bb.legs.includes(l.key));
  return (!S.sub && f.bb.ready.find(same)?.p) || together(f, ls); // a ready-made bet keeps the chance it was shown with
}
function drawSlip() {
  const b = $("#slip");
  if (S.tab === "build") {
    const ls = bbLegs();
    b.hidden = !ls.length;
    b.innerHTML = `<span>${ls.length} in your bet</span><span>${ls.length ? fine(bbChance(ls)) : ""} chance</span>`;
  } else {
    const ls = accaLegs();
    b.hidden = !["accas", "best"].includes(S.tab) || !ls.length;
    b.innerHTML = `<span>${ls.length === 1 ? "1 pick" : `${ls.length}-fold acca`}</span><span>${price(product(ls.map((l) => offered(l.f.odds[l.s]))))} · ${pct(product(ls.map((l) => l.f.p[l.s])))}</span>`;
  }
}
function accaSheet() {
  const ls = accaLegs(), p = product(ls.map((l) => l.f.p[l.s])), d = product(ls.map((l) => offered(l.f.odds[l.s])));
  return `<div class="row sp"><h2 style="margin:10px 0">Your acca</h2><button class="ghost" data-act="close">Close</button></div>
    ${ls.map((l) => `<div class="row sp card"><div><h3>${esc(betName(l.f, l.s))}</h3><div class="muted">${esc(game(l.f))} · ${price(offered(l.f.odds[l.s]))} · ${pct(l.f.p[l.s])} chance</div></div><button class="ghost" data-act="acca" data-id="${esc(l.id)}" data-s="${l.s}">Remove</button></div>`).join("") || "<p>No picks yet.</p>"}
    ${ls.length ? verdict(p, d, "Prices are the market average, so check Sky Bet's before you bet.") : ""}`;
}
function bbSheet() {
  const ls = bbLegs(), f = fxById[S.bb.fx], p = ls.length ? bbChance(ls) : 1, apart = product(ls.map((l) => l.p)), tied = p / apart;
  return `<div class="row sp"><h2 style="margin:10px 0">Your bet</h2><button class="ghost" data-act="close">Close</button></div><p class="muted">${f ? esc(game(f)) : ""}</p>
    ${ls.map((l) => `<div class="row sp card"><div><h3>${esc(l.label)}</h3><div class="muted">${pct(l.p)} chance${l.sub ? " with Super Sub" : ""}</div></div><button class="ghost" data-act="leg" data-key="${esc(l.k)}">Remove</button></div>`).join("") || "<p>Nothing picked yet.</p>"}
    ${ls.length ? `<p class="big" style="margin:16px 0 0">${fine(p)} chance</p><p class="small" style="margin:2px 0">${p >= 0.5 ? "More likely than not." : `Lands about 1 time in ${Math.round(1 / p).toLocaleString("en-GB")}.`} Fair odds <b>${price(1 / p)}</b>, so anything shorter is poor value.</p>
      ${ls.length > 1 ? `<p class="muted">${tied > 1.1 ? `These picks help each other, so they land together more often than multiplying them would say (${fine(apart)}).` : tied < 0.9 ? `These picks work against each other, so they land together less often than multiplying them would say (${fine(apart)}).` : "These picks have little effect on each other."}${p < 0.02 ? " The chance of a long shot like this is only a rough guide." : ""}</p>` : ""}` : ""}`;
}

/* ---------- shell ---------- */
const VIEWS = { best: ["Best bets", best], accas: ["Accas", accas], build: ["Build a bet", build], stats: ["Stats", stats], check: ["Check a tip", check] };
let sheetKind = null;
function draw(keep = true) {
  const y = scrollY, xs = [...document.querySelectorAll("main .chips, main .scroll")].map((e) => e.scrollLeft);
  if (!VIEWS[S.tab]) S.tab = "build";
  const [title, view] = VIEWS[S.tab];
  $("#title").textContent = title;
  const odds = !["build", "stats"].includes(S.tab);
  $("#fmt").hidden = !odds;
  status(odds);
  $("#fmt").textContent = S.dec ? "Show 5/2" : "Show 3.50";
  document.querySelectorAll("nav button").forEach((b) => (b.dataset.tab === S.tab ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current")));
  $("#main").innerHTML = (D.demo ? `<div class="demo">Demo: made-up odds and lower-league teams</div>` : "") + view() + footer();
  drawSlip();
  if (keep) document.querySelectorAll("main .chips, main .scroll").forEach((e, i) => (e.scrollLeft = xs[i] || 0));
  scrollTo(0, keep ? y : 0);
}
function status(odds) {
  const o = Object.values(D.odds.fetched || {}).sort().pop(), old = Date.now() - new Date(D.built) > 36 * 3600e3;
  $("#status").innerHTML = `${odds ? (o ? `Odds from ${dayKey(o)} ${time(o)} · stats` : "Daily average odds · stats") : "Stats"} from ${dayKey(D.built)} ${time(D.built)}${old ? ` <span class="bad">Updates have stopped, so this is out of date.</span>` : ""}`;
}
function footer() {
  const foot = `<p class="foot">Estimates, not promises. Only bet what you can afford to lose. 18+ · begambleaware.org</p>`;
  if (S.tab === "build" && D.pl.players) return basis() + foot;
  const to = Object.entries(D.resultsTo).filter(([, d]) => d).map(([k, d]) => `${SHORT[k]} ${when(d, { day: "numeric", month: "short" })}`).join(", ");
  return `<details><summary>About this data</summary><div class="small muted"><p>“Our stats” come from three seasons of results, shots and shots on target, with the last few weeks counting most. Days of rest and each club's home record are allowed for. Corners, cards and player bets come from Premier League match stats. “Market” is the chance implied by the average price across UK bookmakers, with their cut removed. A tip is a bet our stats rate higher than the average price does.</p><p>Results up to: ${to || "none"}.</p>
    ${D.problems.length ? `<p>Problems in the last update:</p><ul>${D.problems.map((p) => `<li>${esc(p)}</li>`).join("")}</ul>` : ""}</div></details>${foot}`;
}
function openSheet(kind, html) { sheetKind = kind; $("#sheetbody").innerHTML = html; const s = $("#sheet"); if (!s.open) s.showModal(); s.scrollTop = 0; }
const ACT = {
  fmt() { S.dec = !S.dec; store.set("decimal", S.dec); draw(); },
  set(b) { S[b.dataset.k] = b.dataset.v; draw(); },
  kind(b) { S.tip.kind = b.dataset.v; draw(); },
  game(b) { openSheet("game", gameSheet(fxById[b.dataset.id])); },
  close() { $("#sheet").close(); },
  everyone() { S.everyone = !S.everyone; draw(); },
  supersub() { S.sub = !S.sub; store.set("supersub", S.sub); draw(); },
  ready(b) {
    const f = fxById[b.dataset.id];
    S.bb = { fx: f.id, legs: f.bb.ready[+b.dataset.i].legs.map((l) => l.key) };
    S.tab = "build";
    store.set("bb", S.bb); store.set("screen", S.tab);
    draw(false);
    openSheet("bb", bbSheet());
  },
  readyacca(b) { S.acca = JSON.parse(b.dataset.legs); store.set("acca", S.acca); draw(); openSheet("acca", accaSheet()); },
  openslip() { S.tab === "build" ? openSheet("bb", bbSheet()) : openSheet("acca", accaSheet()); },
  acca(b) {
    const { id, s } = b.dataset, had = inAcca(id, s);
    S.acca = S.acca.filter((l) => l.id !== id); // one pick per match, as in a real acca
    if (!had) S.acca.push({ id, s });
    store.set("acca", S.acca);
    if ($("#sheet").open && sheetKind === "acca") $("#sheetbody").innerHTML = accaSheet();
    draw();
  },
  leg(b) {
    // One leg per idea: choosing 3+ shots replaces 2+, and a win replaces win or draw.
    const root = (x) => { const [a, w] = x.split("|"); return a === "res" ? `res|${"HDA".includes(w[0]) ? "result" : "goals"}` : `${a}|${w}`; };
    const k = b.dataset.key, had = S.bb.legs.includes(k);
    S.bb.legs = S.bb.legs.filter((x) => root(x) !== root(k));
    if (!had) S.bb.legs.push(k);
    store.set("bb", S.bb);
    if ($("#sheet").open && sheetKind === "bb") $("#sheetbody").innerHTML = bbSheet();
    draw();
  },
};
document.addEventListener("click", (e) => {
  if (e.target === $("#sheet")) return $("#sheet").close();
  const b = e.target.closest("button");
  if (!b || !D) return;
  if (b.dataset.tab) { S.tab = b.dataset.tab; store.set("screen", S.tab); draw(false); } else ACT[b.dataset.act]?.(b);
});
document.addEventListener("change", (e) => {
  const k = e.target.dataset.chg;
  if (!k) return;
  if (k === "bbfx") { S.bb = { fx: e.target.value, legs: [] }; store.set("bb", S.bb); }
  else if (k.startsWith("tip.")) S.tip[k.slice(4)] = e.target.value;
  else S[k] = e.target.value;
  draw();
});
document.addEventListener("input", (e) => {
  const k = e.target.dataset.inp;
  if (k === "tip.price") { S.tip.price = e.target.value; $("#tipout").innerHTML = tipResult(); }
});
async function load() {
  try {
    const r = await fetch("data.json", { cache: "no-cache" });
    if (!r.ok) throw new Error(r.status);
    D = await r.json();
  } catch {
    if (!D) $("#status").textContent = "Could not load the data. Check your signal and reopen the app.";
    return;
  }
  fxById = Object.fromEntries(D.fixtures.map((f) => [f.id, f]));
  draw();
}
document.addEventListener("visibilitychange", () => { if (!document.hidden && D && Date.now() - new Date(D.built) > 3600e3 && !$("#sheet").open) load(); });
load();
if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});
