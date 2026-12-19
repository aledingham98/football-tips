"use strict";
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const pct = (p) => (p > 0 && p < 0.01 ? "<1%" : `${Math.round(p * 100)}%`);
const fine = (p) => (p >= 0.1 ? pct(p) : p >= 0.001 ? `${(p * 100).toFixed(1)}%` : "under 0.1%");
const price = (d) => (d >= 100 ? d.toFixed(0) : d.toFixed(2));
const product = (xs) => xs.reduce((a, b) => a * b, 1);
const store = {
  get(k, d) { try { return JSON.parse(localStorage.getItem("tips." + k)) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem("tips." + k, JSON.stringify(v)); } catch { /* private mode */ } },
};
let D, fxById = {};
const S = {
  tab: store.get("screen", "picks"), bb: store.get("bb", { fx: null, legs: [] }), sub: store.get("supersub", false),
  more: false, head: "all", everyone: false, stab: "teams", tstat: "corners", side: "for", sort: "shots", ppos: "all", pteam: "all",
};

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
const ROLE = { GK: "goalkeeper", CB: "centre-back", FB: "full-back", CM: "central midfielder", AM: "winger", ST: "striker" };
const chipFor = (k, v, t, on = S[k] === v) => `<button class="chip" data-act="set" data-k="${k}" data-v="${esc(v)}" aria-pressed="${on}">${esc(t)}</button>`;
const upcoming = () => D.fixtures.filter((f) => new Date(f.ko) > Date.now());

/* ---------- picks: the main screen ---------- */
function pickRow(f, x) {
  const l = legInfo(f, x.key);
  if (!l) return "";
  const [k, who] = x.key.split("|"), p = D.pl.players[who];
  const than = p ? `A typical ${ROLE[p.pos]}` : who === "t" ? "An average game" : "An average team";
  return `<button class="pick" data-act="leg" data-key="${esc(x.key)}" aria-pressed="${S.bb.legs.includes(x.key)}">
    <span><b>${esc(l.label)}</b><small>${esc(x.why)}${p && k !== "goals" ? " this season" : ""}</small><small>${than}: ${pct(x.usual)}</small></span><i class="h${shade(l.p)}">${pct(l.p)}</i></button>`;
}
function scoreLine() {
  const r = D.record?.picks;
  return r ? `<p class="score"><b>${pct(r.did)}</b> of the ${r.n.toLocaleString("en-GB")} picks shown so far have landed. We expected ${pct(r.said)}.${r.n < 100 ? " It is too early to judge." : ""}</p>`
    : `<p class="score">Every pick is marked after its game, so you can see how many land. None have finished yet.</p>`;
}
function picks() {
  const fs = upcoming();
  if (!fs.length) return `<p>No Premier League games with stats in the next 10 days.</p>`;
  let f = fxById[S.bb.fx];
  if (!f || !fs.includes(f)) { f = fs[0]; S.bb = { fx: f.id, legs: [] }; }
  const days = [...new Set(fs.map((x) => dayKey(x.ko)))], xs = f.bb.picks;
  return `<label for="bbfx">Game</label><select id="bbfx" data-chg="bbfx">${days.map((d) => `<optgroup label="${d}">${fs.filter((x) => dayKey(x.ko) === d).map((x) => `<option value="${esc(x.id)}" ${x === f ? "selected" : ""}>${esc(game(x))}, ${time(x.ko)}</option>`).join("")}</optgroup>`).join("")}</select>
    <h2>What stands out</h2>${xs.length ? `<p class="small">Likely to land, and likelier here than usual. Tap any to add to your bet.</p>${xs.map((x) => pickRow(f, x)).join("")}
    <p class="muted">Player picks only count if they start. Line-ups come out about an hour before kick-off.</p>` : `<p>Nothing stands out in this game.</p>`}
    ${scoreLine()}
    <button class="wide" data-act="more" aria-expanded="${S.more}">${S.more ? "Hide everything else" : "See everything for this game"}</button>${S.more ? everything(f) : ""}`;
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
/* ---------- every chance for one game ---------- */
const TEAM_BETS = { corners: "corners", cards: "cards", tshots: "shots", tsot: "sot", saves: "saves", most: "corners" };
const NOUN = { corners: "corners", cards: "cards", tshots: "shots", tsot: "shots on target", saves: "saves" };
const teamBet = (f, k, who, n) => (k === "most" ? { h: `${f.h} to win most corners`, a: `${f.a} to win most corners`, d: "Equal corners" }[who]
  : `${{ t: "Match", h: f.h, a: f.a }[who]}${k === "saves" ? " keeper" : ""} ${n}+ ${NOUN[k]}`);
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
const PLAYER_BETS = ["shots", "sot", "goals", "fouls", "fouled", "yel"];
const full = (p) => p.mins / 90;
const logged = (p, k) => p.log.filter((g) => g.s && g[k] != null);
const lastFew = (p, k) => { const g = logged(p, k).slice(-5); return g.length >= 3 ? ` <span>last ${g.length}: ${g.map((x) => x[k]).join(" ")}</span>` : ""; };
const thin = (p) => full(p) < 5;

// The headings under each game. "cols" are the columns of its heatmap.
const HEADS = {
  all: { t: "Players", say: "Each player's chance of at least one." },
  form: { t: "Form" },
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
function form(f) {
  return `${formRow(f.h)}${formRow(f.a)}<h3 class="side">Past meetings</h3><div class="card">${f.h2h.length ? `<table><tr><th>Date</th><th>Score</th></tr>${f.h2h.slice().reverse().map((m) => `<tr><td>${when(m.d, { day: "numeric", month: "short", year: "numeric" })}</td><td>${esc(m.h)} ${m.hg}–${m.ag} ${esc(m.a)}</td></tr>`).join("")}</table>` : "No league meetings in the last six seasons."}</div>`;
}
function everything(f) {
  const k = S.head, ref = D.pl.refs[f.bb.ref], one = (s) => `res|${s}|1`;
  const key = `<div class="key" aria-hidden="true"><span>Less likely</span><i>${Array.from({ length: STEPS }, (_, i) => `<b class="h${i}"></b>`).join("")}</i><span>More likely</span></div>`;
  const h = `<div class="heads">${Object.entries(HEADS).map(([v, x]) => chipFor("head", v, x.t)).join("")}</div>`;
  if (k === "form") return h + form(f);
  if (k === "corners") return `${h}<p class="small">Chance of at least this many corners.</p>${key}${teamHeat(f, k, [3, 4, 5, 6, 7], [7, 8, 9, 10, 11])}<h3 class="side">Most corners</h3>${listHeat(f, ["most|h|1", "most|a|1", "most|d|1"])}`;
  if (k === "saves") return `${h}<p class="small">Chance of each goalkeeper making at least this many saves.</p>${key}${teamHeat(f, k, [2, 3, 4, 5, 6])}<p class="small muted">Saves are hard to predict. When tested, these were only slightly better than quoting the league average.</p>`;
  if (k === "res") return `${h}${key}<h3 class="side">Result</h3>${listHeat(f, ["H", "D", "A", "HD", "DA"].map(one))}<h3 class="side">Goals</h3>${listHeat(f, ["O1", "O", "O3", "U", "B"].map(one))}`;
  const team = { shots: ["Team shots", "tshots", [8, 10, 12, 14, 16, 18]], sot: ["Team shots on target", "tsot", [2, 3, 4, 5, 6, 7]] }[k];
  return `${h}${key}${team ? `<h3 class="side">${team[0]}</h3>${teamHeat(f, team[1], team[2])}` : ""}
    <p class="small">${HEADS[k].say}</p>${playerHeat(f, "h", k)}${playerHeat(f, "a", k)}
    <button class="ghost" data-act="everyone">${S.everyone ? "Show likely starters only" : "Show the rest of the squads"}</button>
    ${k === "yel" ? `<h2>Team cards</h2><p class="small">Chance of at least this many cards. Yellows and reds each count as one. ${f.bb.ref ? `Referee: <b>${esc(f.bb.ref)}</b>${ref ? `, ${ref.avg.toFixed(1)} cards a game over ${ref.n} games` : ""}.` : "Referee not announced yet."}</p>${teamHeat(f, "cards", [1, 2, 3, 4, 5], [2, 3, 4, 5, 6])}` : ""}`;
}
function basis() {
  const c = D.pl.playerCheck, tbl = (t, xs) => `<table><tr><th>${t}</th><th>We said</th><th>Happened</th></tr>${xs.map((x) => `<tr><td>${x.n.toLocaleString("en-GB")} times</td><td>${pct(x.said)}</td><td><b>${pct(x.did)}</b></td></tr>`).join("")}</table>`;
  return `<details><summary>What are these chances based on?</summary><div class="small">
    <p>Premier League match stats from this season and last. For each player we take:</p>
    <ul><li>how often they shoot, foul, score or get booked per 90 minutes</li><li>how long they usually play when they start</li><li>what is normal for their position, which counts more for players with few games</li><li>how many shots, fouls and goals this opponent usually allows</li><li>whether they are at home or away</li><li>for cards, how strict the referee is</li></ul>
    <p>A pick stands out when it should land at least 60% of the time and is likelier here than for an average team, or a typical player in that position. On 810 past games, picks chosen this way landed 74% of the time when we said 73%. Those were older games, from 2015/16.</p>
    <p>When you add more than one pick, we play the match out ${GAMES.toLocaleString("en-GB")} times and count how often they all land together. That matters because a team on top has more shots, wins more corners and is more likely to win. On past matches this came out much closer to what really happened than multiplying the chances.</p>
    ${c ? `<h3>Does it work?</h3><p>We replayed past games using only what was known beforehand, then compared our chance for each player with what happened.</p>${tbl("Booked", c.yel)}${tbl("Scored", c.goals)}` : ""}${D.problems.length ? `<h3>Problems in the last update</h3><ul>${D.problems.map((p) => `<li>${esc(p)}</li>`).join("")}</ul>` : ""}</div></details>`;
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
    const r = f.bb.players.find((p) => p.id === who), A = n[r.side].avg, mu = Object.fromEntries(PLAYER_BETS.map((s) => [s, expects(r, s)]));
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
  const chip = chipFor;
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
      <div class="card"><p class="small" style="margin-top:0">How often a starter in each position is booked, this season and last. ${S.side === "vs" ? "Counts the opposition's players. <b>Mostly luck:</b> when tested, these barely repeated from one set of games to the next." : ""}</p>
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
  let h = `<p class="small">Every chance is saved before kick-off and marked afterwards. If we are any good, the two columns should be close.</p>`;
  if (!r.games) return `${h}<div class="card"><h3>Nothing marked yet</h3><p class="small" style="margin-bottom:0">${r.waiting ? `${r.waiting} games are saved and waiting for results.` : "Chances are saved from 36 hours before kick-off."}</p></div>`;
  h += `<p class="small muted">${r.games} games since ${dayKey(r.since)}.${r.games < 100 ? " That is too few to judge by, so expect big gaps for now." : ""}</p>`;
  return `${h}<div class="card"><table>${head("Type of bet")}${r.picks ? row("The picks we showed", r.picks) : ""}${r.groups.map((g) => row(g.name, g)).join("")}</table></div>
    <h2>By how sure we were</h2><div class="card"><table>${head("Our chance")}${r.bands.map((b) => row(`${b.from}–${b.to}%`, b)).join("")}</table></div>`;
}

/* ---------- your bet ---------- */
const bbLegs = () => { const f = fxById[S.bb.fx]; return f && new Date(f.ko) > Date.now() ? S.bb.legs.map((k) => ({ k, ...legInfo(f, k) })).filter((l) => l.label) : []; };
function drawSlip() {
  const b = $("#slip"), ls = S.tab === "picks" ? bbLegs() : [];
  b.hidden = !ls.length;
  b.innerHTML = ls.length ? `<span>${ls.length} in your bet</span><span>${fine(together(fxById[S.bb.fx], ls))} chance</span>` : "";
}
const superSub = () => `<button class="switch" role="switch" data-act="supersub" aria-checked="${S.sub}"><span>Super Sub<small>Adds the replacement's count if a player is taken off</small></span><i></i></button>`;
function bbSheet() {
  const ls = bbLegs(), f = fxById[S.bb.fx], p = ls.length ? together(f, ls) : 1, apart = product(ls.map((l) => l.p)), tied = p / apart;
  return `<div class="row sp"><h2 style="margin:10px 0">Your bet</h2><button class="ghost" data-act="close">Close</button></div><p class="muted">${f ? esc(game(f)) : ""}</p>
    ${ls.map((l) => `<div class="row sp card"><div><h3>${esc(l.label)}</h3><div class="muted">${pct(l.p)} chance${l.sub ? " with Super Sub" : ""}</div></div><button class="ghost" data-act="leg" data-key="${esc(l.k)}">Remove</button></div>`).join("") || "<p>Nothing picked yet.</p>"}
    ${ls.some((l) => "sub" in l) ? superSub() : ""}
    ${ls.length ? `<p class="big" style="margin:16px 0 0">${fine(p)} chance</p><p class="small" style="margin:2px 0">${p >= 0.5 ? "More likely than not." : `Lands about 1 time in ${Math.round(1 / p).toLocaleString("en-GB")}.`} Fair odds <b>${price(1 / p)}</b>, so anything shorter is poor value.</p>
      ${ls.length > 1 ? `<p class="muted">${tied > 1.1 ? `These picks help each other, so they land together more often than multiplying them would say (${fine(apart)}).` : tied < 0.9 ? `These picks work against each other, so they land together less often than multiplying them would say (${fine(apart)}).` : "These picks have little effect on each other."}${p < 0.02 ? " The chance of a long shot like this is only a rough guide." : ""}</p>` : ""}` : ""}`;
}

/* ---------- shell ---------- */
const VIEWS = { picks: ["Picks", picks], stats: ["Stats", stats] };
function draw(keep = true) {
  const y = scrollY, bars = "main .chips, main .scroll", xs = [...document.querySelectorAll(bars)].map((e) => e.scrollLeft);
  if (!VIEWS[S.tab]) S.tab = "picks";
  const [title, view] = VIEWS[S.tab];
  $("#title").textContent = title;
  $("#status").innerHTML = `Stats from ${dayKey(D.built)} ${time(D.built)}${Date.now() - new Date(D.built) > 36 * 3600e3 ? ` <span class="bad">Updates have stopped, so this is out of date.</span>` : ""}`;
  document.querySelectorAll("nav button").forEach((b) => (b.dataset.tab === S.tab ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current")));
  $("#main").innerHTML = `${D.demo ? `<div class="demo">Demo: not live</div>` : ""}${D.pl.players ? view() : "<p>Premier League stats could not be loaded in the last update.</p>"}${D.pl.players && S.tab === "picks" ? basis() : ""}
    <p class="foot">Estimates, not promises. Only bet what you can afford to lose. 18+ · begambleaware.org</p>`;
  drawSlip();
  if (keep) document.querySelectorAll(bars).forEach((e, i) => (e.scrollLeft = xs[i] || 0));
  scrollTo(0, keep ? y : 0);
}
const sheet = () => { $("#sheetbody").innerHTML = bbSheet(); };
const ACT = {
  set(b) { S[b.dataset.k] = b.dataset.v; draw(); },
  close() { $("#sheet").close(); },
  everyone() { S.everyone = !S.everyone; draw(); },
  more() { S.more = !S.more; draw(); },
  supersub() { S.sub = !S.sub; store.set("supersub", S.sub); sheet(); draw(); },
  openslip() { sheet(); $("#sheet").showModal(); $("#sheet").scrollTop = 0; },
  leg(b) {
    // One leg per idea: choosing 3+ shots replaces 2+, and a win replaces win or draw.
    const root = (x) => { const [a, w] = x.split("|"); return a === "res" ? `res|${"HDA".includes(w[0]) ? "result" : "goals"}` : a === "most" ? a : `${a}|${w}`; };
    const k = b.dataset.key, had = S.bb.legs.includes(k);
    S.bb.legs = S.bb.legs.filter((x) => root(x) !== root(k));
    if (!had) S.bb.legs.push(k);
    store.set("bb", S.bb);
    if ($("#sheet").open) sheet();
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
  if (k === "bbfx") { S.bb = { fx: e.target.value, legs: [] }; store.set("bb", S.bb); } else S[k] = e.target.value;
  draw();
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
