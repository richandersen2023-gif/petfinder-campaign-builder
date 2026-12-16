"""Game test: a human-like player (mouse paths, varied timing) should be verified; the built-in bot demo should be flagged."""
import sys, os, subprocess, time, random
from playwright.sync_api import sync_playwright
BASE = os.environ.get("BASE"); srv = None
if not BASE:
    srv = subprocess.Popen([sys.executable, "-m", "http.server", "8766", "-d", "web"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(1); BASE = "http://localhost:8766/"
errs = []
try:
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox", "--disable-blink-features=AutomationControlled"])
        def open_campaign():
            pg = b.new_page(viewport={"width": 900, "height": 1400}); pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(BASE); pg.fill("input[name=name]", "Milo"); pg.click("#buildBtn"); pg.click("#viewCampaign"); pg.wait_for_selector(".pick img"); pg.wait_for_timeout(500); return pg
        pg = open_campaign(); random.seed(1)
        for i in range(8):
            loc = pg.locator(".pick").nth(random.randint(0, 1)); loc.scroll_into_view_if_needed(); box = loc.bounding_box()
            x0, y0 = random.uniform(100, 800), random.uniform(100, 1300); tx, ty = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
            pg.mouse.move(x0, y0)
            for t in range(1, 21):  # curved, jittery path
                f = t / 20; pg.mouse.move(x0 + (tx - x0) * f + random.gauss(0, 25) * (1 - f), y0 + (ty - y0) * f + 60 * f * (1 - f) * 4)
            pg.wait_for_timeout(random.uniform(800, 2500)); pg.mouse.click(tx, ty)
        print("human:", pg.get_attribute("#gameMsg", "data-verdict"), pg.get_attribute("#gameMsg", "data-p"), "|", pg.inner_text("#gameMsg"))
        print("raised line:", pg.locator(".camp .hint").first.inner_text())
        pg2 = open_campaign(); pg2.click("#botDemo"); pg2.wait_for_timeout(2500)
        print("bot:", pg2.get_attribute("#gameMsg", "data-verdict"), pg2.get_attribute("#gameMsg", "data-p"), "|", pg2.inner_text("#gameMsg"))
        b.close()
finally:
    if srv: srv.terminate()
print("page errors:", errs or "none")
