"""Opens the built app at phone size and uses every screen. Prints counts only, never prices."""

from __future__ import annotations

import functools
import http.server
import json
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

from tips import builder, together

WIDTH = 375  # the narrowest current iPhone


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def linked_chances(data: dict) -> list[tuple[str, list[str], float]]:
    """Bets of linked picks for a few games, with their chance worked out here in Python."""
    out = []
    for f in [f for f in data["fixtures"] if f.get("bb")][:3]:
        bb = f["bb"]
        m = together.Match(bb["exp"], data["pl"]["link"], 60_000)
        rows = [r for r in bb["players"] if r["side"] == "a" and data["pl"]["players"][r["id"]]["pos"] in ("AM", "ST", "CM")][:3]
        if len(rows) < 3:
            continue
        m.share_out("a", {r["id"]: builder.means(r) for r in rows})
        x, y, z = (r["id"] for r in rows)
        for keys in (["res|A|1", "corners|a|5", "tshots|a|10", "tsot|a|4"], ["most|a|1", "saves|h|3", f"shots|{x}|1", f"shots|{y}|1"],
                     [f"fouls|{x}|1", f"yel|{x}|1"], [f"shots|{y}|1", f"sot|{y}|1", f"fouled|{z}|1", "cards|t|3"], ["res|U|1", "tsot|a|4"]):
            ps = []
            for k in keys:
                s, who, n = k.split("|")
                row = next((r for r in rows if r["id"] == who), None)
                ps.append(f["p"][who] if s == "res" else row[s][int(n) - 1] if row else bb["curve"][s][who][n if s == "most" else int(n)])
            out.append((f["id"], keys, together.all_land(ps, [m.lands(k) for k in keys])))
    return out


def main() -> int:
    data = json.loads(Path("site/data.json").read_text())
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory="site"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    errors: list[str] = []
    with sync_playwright() as p:
        page = p.chromium.launch(channel="chrome").new_page(viewport={"width": WIDTH, "height": 812})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"http://127.0.0.1:{srv.server_port}/")
        page.wait_for_selector("main .chips, main p", timeout=15000)

        def wide(name):
            over = page.evaluate("document.documentElement.scrollWidth") - WIDTH
            if over > 0:
                errors.append(f"{name} is {over}px wider than the phone")

        def cut_off(name):
            n = page.evaluate("[...document.querySelectorAll('.hot,.hm th,.heads button,.pick i,nav button')].filter(e => e.scrollWidth > e.clientWidth + 1).length")
            if n:
                errors.append(f"{name}: {n} labels cut off")

        games = page.locator("#bbfx option").count()
        shown = [len(f["bb"]["picks"]) for f in data["fixtures"]]
        print(f"picks: {games} games, {page.locator('.pick').count()} on screen, {min(shown, default=0)} to {max(shown, default=0)} a game")
        wide("Picks")
        cut_off("Picks")
        if games and not page.locator(".pick").count() and shown[0]:
            errors.append("no picks on screen")
        if "shown so far" not in page.locator(".score").inner_text() and "marked after" not in page.locator(".score").inner_text():
            errors.append("no line saying how the picks have done")
        if page.locator(".pick").count() >= 2:
            page.locator(".pick").nth(0).click()
            page.locator(".pick").nth(1).click()
            if page.locator(".pick[aria-pressed=true]").count() != 2:
                errors.append("tapping a pick did not add it")
            took = page.evaluate("() => { const t = performance.now(); played = null; bbSheet(); return performance.now() - t; }")
            print(f"two picks worked out in {took:.0f} ms")
            page.locator("#slip").click()
            text = page.locator("dialog[open]").inner_text()
            if "Fair odds" not in text or "chance" not in text:
                errors.append("your bet gave no chance or fair odds")
            page.locator("dialog[open] [data-act=leg]").first.click()
            if page.locator("dialog[open] .card").count() != 1:
                errors.append("a pick could not be removed")
            page.locator("dialog[open] [data-act=close]").click()
        for f, keys, want in linked_chances(data):
            got = page.evaluate("([id, ks]) => { const f = fxById[id]; return together(f, ks.map((k) => ({ k, ...legInfo(f, k) }))); }", [f, keys])
            print(f"linked picks, {len(keys)} together: server {want:.1%}, phone {got:.1%}")
            if abs(got - want) > 0.004 + 0.06 * want:
                errors.append(f"phone and server disagree on {' + '.join(k.split('|')[0] for k in keys)}: {got:.3f} v {want:.3f}")
        page.click("[data-act=more]")
        for head in ("all", "form", "res", "shots", "sot", "goals", "fouls", "fouled", "yel", "corners", "saves"):
            page.click(f"[data-k=head][data-v={head}]")
            print(f"everything, {head}:", page.locator(".hm tr").count(), "rows,", page.locator(".hot").count(), "squares")
            wide(f"Everything, {head}")
            cut_off(f"Everything, {head}")
            if head != "form" and not page.locator(".hot").count():
                errors.append(f"Everything, {head}: nothing shown")
        page.click("[data-k=head][data-v=shots]")
        page.locator(".hot[data-key^='shots|']").first.click()
        page.locator("#slip").click()
        chances = "[...document.querySelectorAll('#sheetbody .card .muted')].map(e => parseInt(e.textContent)).reduce((a, b) => a + b)"
        before = page.evaluate(chances)
        page.click("[data-act=supersub]")
        if "with Super Sub" not in page.locator("dialog[open]").inner_text() or page.evaluate(chances) < before:
            errors.append("Super Sub did not raise the player's chance")
        page.click("[data-act=supersub]")
        page.locator("dialog[open] [data-act=close]").click()
        page.select_option("#bbfx", index=games - 1)
        if page.locator("#slip").is_visible():
            errors.append("picks from one game were kept for another")
        page.click("nav [data-tab=stats]")
        for tab in ("teams", "pos", "players", "refs", "record"):
            page.click(f"[data-k=stab][data-v={tab}]")
            print(f"stats, {tab}:", page.locator("main tr").count(), "rows")
            wide(f"Stats {tab}")
        page.evaluate("localStorage.setItem('tips.screen', JSON.stringify('accas'))")
        page.reload()
        page.wait_for_selector("main .chips, main p", timeout=15000)
        if page.locator("#title").inner_text() != "Picks":
            errors.append("a phone last left on a removed tab does not open on Picks")
    for e in errors:
        print("::error::" + e)
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
