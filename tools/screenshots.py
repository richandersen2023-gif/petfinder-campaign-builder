"""Render product screenshots and the Kaggle cover image from the local web/ build."""
import sys, os, subprocess, time, base64
from playwright.sync_api import sync_playwright
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
srv = subprocess.Popen([sys.executable, "-m", "http.server", "8767", "-d", "web"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(1)
try:
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        pg = b.new_page(viewport={"width": 1100, "height": 900}, device_scale_factor=1.5)
        pg.goto("http://localhost:8767/"); pg.click("#samples"); pg.wait_for_function("document.querySelector('#photoStatus').textContent.startsWith('Ranked')", timeout=90000)
        pg.fill("input[name=name]", "Milo"); pg.fill("input[name=Age]", "8"); pg.select_option("select[name=Health]", "2")
        pg.fill("textarea[name=story]", "Found near a wet market in Petaling Jaya. Gentle, loves belly rubs and naps in the sun.")
        pg.locator("section.card").nth(0).screenshot(path=f"{OUT}/1_photo_ranking.png")
        pg.click("#buildBtn"); pg.wait_for_selector("#viewCampaign"); pg.wait_for_timeout(800)
        pg.locator("#results").screenshot(path=f"{OUT}/2_model_results.png")
        pg.click("#viewCampaign"); pg.wait_for_selector(".pick img"); pg.wait_for_timeout(800)
        pg.click(".ladder button.primary"); pg.click("#coConfirm"); pg.wait_for_timeout(800)
        pg.locator(".camp").screenshot(path=f"{OUT}/3_donor_page.png")
        pg.click("#botDemo"); pg.wait_for_timeout(2500)
        pg.locator("#game").screenshot(path=f"{OUT}/4_game_bot_flagged.png")
        cover = base64.b64encode(open("web/samples/sample1.jpg", "rb").read()).decode()
        c = b.new_page(viewport={"width": 1120, "height": 560})
        c.set_content(f"""<html><body style="margin:0;font-family:system-ui,sans-serif;background:#e0662f;color:#fff;display:flex;height:560px">
        <div style="flex:1;padding:56px 48px;display:flex;flex-direction:column;justify-content:center">
          <div style="font-size:64px;font-weight:800;line-height:1.05">PawFund</div>
          <div style="font-size:30px;font-weight:600;margin-top:8px">One rescue pet, one fundable campaign.</div>
          <div style="font-size:20px;margin-top:28px;line-height:1.5;opacity:.95">Browser-run models pick the best photo, price the care until adoption and size goals donors will finish. A bot-filtered game unlocks sponsor money.</div>
          <div style="font-size:18px;margin-top:28px;background:#fff;color:#e0662f;padding:8px 14px;border-radius:999px;align-self:flex-start;font-weight:700">Hosting + inference: about $0 per 1,000 users</div>
        </div>
        <img src="data:image/jpeg;base64,{cover}" style="width:520px;height:560px;object-fit:cover"></body></html>""")
        c.screenshot(path=f"{OUT}/0_cover.png")
        b.close()
finally:
    srv.terminate()
print(sorted(os.listdir(OUT)))
