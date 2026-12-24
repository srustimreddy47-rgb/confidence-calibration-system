"""Drive the running Streamlit app with a real browser and prove each tab renders.

Fails loudly if Streamlit shows an exception box on any tab.
"""
import os
import sys
import time

from playwright.sync_api import sync_playwright

URL = os.environ.get("CALIB_DASH_URL", "http://localhost:8501")
SHOTS = os.environ.get("CALIB_SHOTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "shots"))
os.makedirs(SHOTS, exist_ok=True)
TABS = ["Overview", "Before / After", "Threshold Explorer",
        "Error Analysis", "Conformal Prediction", "Leaderboard", "Downloads"]

console_errors = []


def settle(page, timeout=90):
    """Wait until Streamlit's 'running' indicator is gone."""
    end = time.time() + timeout
    while time.time() < end:
        running = page.locator('[data-testid="stStatusWidget"]').count()
        if running == 0:
            time.sleep(0.8)
            if page.locator('[data-testid="stStatusWidget"]').count() == 0:
                return True
        time.sleep(0.5)
    return False


def check_exception(page, label):
    boxes = page.locator('[data-testid="stException"]')
    n = boxes.count()
    if n:
        print(f"  !! {label}: {n} exception box(es)")
        for i in range(n):
            print("     " + boxes.nth(i).inner_text()[:900].replace("\n", "\n     "))
        return False
    return True


with sync_playwright() as pw:
    browser = pw.chromium.launch(args=["--no-sandbox"])
    page = browser.new_page(viewport={"width": 1500, "height": 1100})
    page.on("pageerror", lambda e: console_errors.append(str(e)))

    page.goto(URL, wait_until="domcontentloaded", timeout=60000)
    settle(page)
    time.sleep(3)

    ok = True
    ok &= check_exception(page, "initial load")

    title = page.locator("h1").first.inner_text() if page.locator("h1").count() else "(none)"
    print(f"Loaded. H1 = {title!r}")

    for i, name in enumerate(TABS):
        tab = page.get_by_role("tab", name=name)
        if tab.count() == 0:
            print(f"  !! tab not found: {name}")
            ok = False
            continue
        tab.first.click()
        settle(page)
        time.sleep(2.0)
        good = check_exception(page, name)
        ok &= good

        panel_text = page.locator('[data-testid="stMain"]').inner_text()
        print(f"  [{'ok' if good else 'FAIL'}] {name:<20} rendered {len(panel_text):>6} chars")
        page.screenshot(path=os.path.join(SHOTS, f"tab_{i}_{name.replace(' ', '').replace('/', '')}.png"),
                        full_page=True)

    # Exercise the two interactive controls that only run on click.
    print("\nInteractions:")
    page.get_by_role("tab", name="Threshold Explorer").first.click()
    settle(page); time.sleep(1)
    main = page.locator('[data-testid="stMain"]')
    before = main.inner_text()
    slider = page.get_by_role("slider", name="Decision threshold")
    slider.focus()
    for _ in range(25):                      # 0.50 -> 0.75 in 0.01 steps
        page.keyboard.press("ArrowRight")
    settle(page); time.sleep(2.0)
    good = check_exception(page, "threshold slider")
    changed = main.inner_text() != before
    print(f"  [{'ok' if changed else 'FAIL'}] moving the threshold changed the displayed metrics")
    good &= changed
    print(f"  [{'ok' if good else 'FAIL'}] moved decision threshold slider")
    ok &= good

    page.get_by_role("tab", name="Leaderboard").first.click()
    settle(page); time.sleep(1)
    btn = page.get_by_role("button", name="Run leaderboard")
    if btn.count():
        btn.first.click()
        settle(page, timeout=180)
        time.sleep(3)
        good = check_exception(page, "leaderboard run")
        print(f"  [{'ok' if good else 'FAIL'}] ran the leaderboard (trains all 3 models)")
        ok &= good
        page.screenshot(path=os.path.join(SHOTS, "leaderboard_run.png"), full_page=True)

    page.get_by_role("tab", name="Downloads").first.click()
    settle(page); time.sleep(1)
    btn = page.get_by_role("button", name="Build PDF report")
    if btn.count():
        btn.first.click()
        settle(page, timeout=180)
        time.sleep(3)
        good = check_exception(page, "pdf build")
        print(f"  [{'ok' if good else 'FAIL'}] built the PDF report in-app")
        ok &= good
        page.screenshot(path=os.path.join(SHOTS, "downloads_pdf.png"), full_page=True)

    if console_errors:
        print("\nJS page errors:")
        for e in console_errors[:10]:
            print("  " + e[:300])

    browser.close()

print("\nRESULT:", "ALL TABS OK" if ok else "FAILURES PRESENT")
sys.exit(0 if ok else 1)
