from playwright.sync_api import sync_playwright
from pathlib import Path
import os
with sync_playwright() as w:
    b=w.chromium.launch(channel="msedge",headless=True)
    p=b.new_page(viewport={"width":1280,"height":950})
    p.set_default_timeout(9000)
    errors=[]
    p.on("pageerror",lambda e:errors.append(str(e)))
    p.goto("http://127.0.0.1:8101/")
    p.click("#tab-btn-cvec")
    p.wait_for_function("document.querySelector('#cvs-trial-file').options.length>1")
    print(p.locator("#cvs-current").inner_text())
    p.select_option("#cvs-trial-file","BlueFish.gguf")
    p.screenshot(path=str(Path(os.environ["TEMP"])/"steering-new.png"))
    assert not p.request.get("http://127.0.0.1:8101/v1/cvec/studio/state").json()["cvec"]["enabled"]
    try:
        p.fill("#cvs-test-prompt","我回来了。")
        p.click("#cvs-test-run")
        p.wait_for_function("!document.querySelector('#cvs-test-run').disabled",timeout=40000)
        print(p.locator("#cvs-test-status").inner_text(),p.locator("#cvs-original").inner_text()[:32],p.locator("#cvs-steered").inner_text()[:32])
        with p.expect_download(timeout=10000) as dl:p.click("#cvs-trial-file-download")
        print(dl.value.suggested_filename,dl.value.path().stat().st_size)
        p.select_option("#cvs-settings-file","BlueFish.gguf")
        p.select_option("#cvs-settings-file-curve","Closeness.gguf")
        p.fill("#cvs-settings-file-level","75")
        p.click("#cvs-apply")
        p.wait_for_timeout(900)
        print(p.locator("#cvs-apply-status").inner_text())
        for width in (1280,390):
            p.set_viewport_size(dict(width=width,height=870))
            print(width,p.locator(".cvs-cols").evaluate("e=>[e.scrollWidth,e.clientWidth]"))
    finally:
        print(errors)
        p.click("#cvs-unload")
        p.wait_for_timeout(550)
        print(p.locator("#cvs-current").inner_text())
        b.close()
