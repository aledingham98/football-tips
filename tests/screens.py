"""Opens the built app at phone size and uses every screen. Prints counts only, never prices."""

from __future__ import annotations

import functools
import http.server
import sys
import threading

from playwright.sync_api import sync_playwright


WIDTH = 375  # the narrowest current iPhone


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def main() -> int:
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
        print("build a bet:", page.locator("#bbfx option").count(), "matches,", page.locator("main .pc").count(), "options")
        wide("Build a bet")
        if page.locator("main .pc").count():
            page.locator("main .pc").first.click()
            page.locator("#slip").click()
            page.fill("#bbprice", "5/2")
            if not page.locator("#bbout .verdict").count():
                errors.append("bet builder gave no verdict")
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
