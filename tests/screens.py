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

        page.click("nav [data-tab=best]")
        if __import__("re").search(r"\b\d+/\d+\b|Evens", page.locator("main").inner_text()):
            errors.append("odds are showing as fractions")
        print("best bets:", page.locator("main section").count(), "games,", page.locator("main .opt").count(), "options")
        wide("Best bets")
        if page.locator("[data-act=ready]").count():
            page.locator("[data-act=ready]").first.click()
            if not page.locator("dialog[open] .card").count():
                errors.append("ready-made builder did not open")
            page.locator("dialog[open] [data-act=close]").click()
        page.click("nav [data-tab=accas]")
        print("accas:", page.locator("[data-act=readyacca]").count(), "ready-made,", page.locator("main .card").count(), "tips,", page.locator(".game").count(), "games")
        wide("Accas")
        if page.locator(".price:enabled").count():
            page.locator(".price:enabled").first.click()
            page.locator("#slip").click()
            if not page.locator("dialog[open] .big, dialog[open] .nums").count():
                errors.append("acca slip did not open")
            page.locator("dialog[open] [data-act=close]").click()
            page.locator(".game .teams").first.click()
            page.locator("dialog[open] [data-act=close]").click()
        page.click("nav [data-tab=build]")
        if page.locator("#bbfx").count():
            games = page.locator("#bbfx option").count()
            for head in ("all", "res", "shots", "sot", "goals", "fouls", "fouled", "yel", "corners", "saves"):
                page.click(f"[data-k=head][data-v={head}]")
                print(f"build a bet, {head}:", games, "games,", page.locator(".hm tr").count(), "rows,", page.locator(".hot").count(), "squares")
                wide(f"Build a bet, {head}")
                cut = page.evaluate("[...document.querySelectorAll('.hot,.hm th,.heads button')].filter(e => e.scrollWidth > e.clientWidth + 1).length")
                if cut or not page.locator(".hot").count():
                    errors.append(f"Build a bet, {head}: {cut} labels cut off, {page.locator('.hot').count()} squares")
            for f, keys, want in linked_chances(data):
                got = page.evaluate("([id, ks]) => { const f = fxById[id]; return together(f, ks.map((k) => ({ k, ...legInfo(f, k) }))); }", [f, keys])
                print(f"linked picks, {len(keys)} together: server {want:.1%}, phone {got:.1%}")
                if abs(got - want) > 0.004 + 0.06 * want:
                    errors.append(f"phone and server disagree on {' + '.join(k.split('|')[0] for k in keys)}: {got:.3f} v {want:.3f}")
            page.click("[data-k=head][data-v=sot]")
            before = page.locator(".hm").last.locator(".hot").first.inner_text()
            page.click("[data-act=supersub]")
            after = page.locator(".hm").last.locator(".hot").first.inner_text()
            if int(after.rstrip("%")) < int(before.rstrip("%")):
                errors.append("Super Sub made a player less likely")
            page.click("[data-act=supersub]")
            page.locator(".hot").nth(1).click()
            page.click("[data-k=head][data-v=corners]")
            page.locator(".hot").nth(2).click()
            if page.locator(".hot[aria-pressed=true]").count() != 1:
                errors.append("tapping a square did not select it")
            took = page.evaluate("() => { const t = performance.now(); played = null; bbSheet(); return performance.now() - t; }")
            print(f"two picks worked out in {took:.0f} ms")
            page.locator("#slip").click()
            if "Fair odds" not in page.locator("dialog[open]").inner_text():
                errors.append("bet builder gave no fair odds")
            if "chance" not in page.locator("dialog[open] .big").inner_text():
                errors.append("bet builder gave no overall chance")
            page.locator("dialog[open] [data-act=close]").click()
        page.click("nav [data-tab=stats]")
        for tab in ("teams", "pos", "players", "refs", "record"):
            b = page.locator(f"[data-k=stab][data-v={tab}]")
            if b.count():
                b.click()
                print(f"stats, {tab}:", page.locator("main tr").count(), "rows")
                wide(f"Stats {tab}")
        page.click("nav [data-tab=check]")
        if page.locator("#tprice").count():
            page.fill("#tprice", "2/1")
            if not page.locator("#tipout .verdict").count():
                errors.append("tip checker gave no verdict")
            page.locator("[data-act=kind][data-v=player]").click()
            print("tip checker:", page.locator("#tpl option").count(), "players")
            wide("Check a tip")
    for e in errors:
        print("::error::" + e)
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
