"""End-to-end smoke test: serve web/, upload photos, build a campaign, simulate a donation, open the share link.
Usage: python tests/e2e_smoke.py <dir with test photos> <screenshot dir>"""
import sys, glob, subprocess, time, os
from playwright.sync_api import sync_playwright
photos = sorted(glob.glob(os.path.join(sys.argv[1], "*.jpg")))[:3]; shots = sys.argv[2]; os.makedirs(shots, exist_ok=True)
srv = subprocess.Popen([sys.executable, "-m", "http.server", "8765", "-d", "web"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(1)
errors = []
try:
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        pg = b.new_page(viewport={"width": 900, "height": 1400})
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None); pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(os.environ.get("BASE","http://localhost:8765/")); pg.click("#samples") if not photos else pg.set_input_files("#photos", photos)
        pg.wait_for_function("document.querySelector('#photoStatus').textContent.startsWith('Ranked') || document.querySelector('#photoStatus').textContent.includes('could not')", timeout=90000)
        print("photos:", pg.inner_text("#photoStatus")); print([c[:80] for c in pg.locator("#photoGrid figcaption").all_inner_texts()])
        pg.screenshot(path=f"{shots}/1_photos.png", full_page=True)
        pg.click("button[type=submit]"); print("empty-name error:", pg.inner_text("#formError"))
        pg.fill("input[name=name]", "Milo"); pg.fill("input[name=Age]", "8"); pg.select_option("select[name=Health]", "2")
        pg.fill("textarea[name=story]", "Found near a wet market in Petaling Jaya. Gentle, loves belly rubs and naps in the sun.")
        pg.fill("input[name=payLink]", "https://example.org/donate"); pg.click("button[type=submit]")
        pg.wait_for_selector("#viewCampaign", timeout=20000); print("insights:", pg.inner_text("#insights")[:900])
        pg.screenshot(path=f"{shots}/2_insights.png", full_page=True)
        pg.click("#viewCampaign"); pg.wait_for_selector(".camp"); pg.click(".ladder button.primary"); pg.click("#coConfirm")
        pg.wait_for_timeout(500); print("after gift:", pg.locator(".camp .hint").first.inner_text())
        pg.screenshot(path=f"{shots}/3_campaign.png", full_page=True)
        url = pg.evaluate("location.href.split('#')[0]") + "#c=" + pg.evaluate("btoa(unescape(encodeURIComponent(JSON.stringify(window.__c||{}))))")
        pg.context.grant_permissions(["clipboard-read", "clipboard-write"]); pg.click("#share"); link = pg.evaluate("navigator.clipboard.readText()")
        print("share link length:", len(link))
        p2 = b.new_page(); p2.on("pageerror", lambda e: errors.append(str(e))); p2.goto(link); p2.wait_for_selector(".camp", timeout=10000)
        print("shared page title:", p2.inner_text(".camp h1"), "| builder hidden:", p2.evaluate("document.querySelector('#builder').hidden"))
        p3 = b.new_page(); p3.goto(os.environ.get("BASE","http://localhost:8765/")+"#c=garbage"); p3.wait_for_timeout(500); print("broken link msg:", p3.inner_text("#formError"))
        b.close()
finally:
    srv.terminate()
print("console errors:", errors or "none")
