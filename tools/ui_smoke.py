"""Check Steering UI without changing any running service."""
import os,json
from pathlib import Path
from playwright.sync_api import sync_playwright
d=Path(os.environ['TEMP'])/'steering-ui-8101'
with sync_playwright() as w:
    browser=w.chromium.launch(channel='msedge',headless=True)
    p=browser.new_page()
    p.set_default_timeout(3500)
    errors=[];p.on('pageerror',lambda e:errors.append(str(e)))
    calls=[]
    state=dict(geometry=dict(n_layers=40,model="qwen4"),artifacts_dir="/tmp",artifacts=[
        dict(name="sample",artifact="sample.gguf",format="gguf",profile=dict(system="example",mode="project")),
        dict(name="curve",artifact="curve.gguf",format="gguf",profile=dict(tags={"a":[],"b":[]},curve=[[0,-1,-2],[50,0,0],[100,1,2]])),
        dict(name="linear",artifact="linear.gguf",format="gguf",profile=dict(mode="branch_lora"))
    ],cvec=dict(enabled=False))
    def respond(route):
        path=route.request.url
        if path.endswith('/'):
            return route.fulfill(content_type='text/html',body='<div id="cvec-studio-root"></div>')
        body=route.request.post_data_json
        if body:calls.append((path,body))
        if path.endswith('studio/state'):return route.fulfill(json=state)
        if path.endswith('/v1/cvec'):
            state['cvec']=body
            return route.fulfill(json=state)
        return route.fulfill(json=dict(choices=[dict(message=dict(content='OK'))]))
    p.route('**/*',respond)
    p.goto('http://localhost:8101/')
    for css in ['tokens','components','app','cvec-studio']:
        p.add_style_tag(path=str(d/(css+'.css')))
    p.add_script_tag(path=str(d/'cvec-studio.js'))
    p.evaluate('window.StrataCvecStudio.show()')
    assert p.locator('.cvs-cols > section').evaluate_all('els=>els.map(e=>e.id)')==['cvs-trial','cvs-settings','cvs-solver']
    p.select_option('#cvs-trial-file','sample.gguf')
    p.fill('#cvs-test-prompt','Hello')
    assert not calls
    for mode,counts in [('pure',[1,1]),('full',[1,2]),('same',[2,2])]:
        p.select_option('#cvs-test-mode',mode)
        p.click('#cvs-test-run')
        p.wait_for_function("!document.querySelector('#cvs-test-run').disabled")
        assert [len(b['messages']) for path,b in calls[-2:]]==counts
        assert [b['experimental_speed_projection'] for _,b in calls[-2:]]==[False,True]
    p.select_option('#cvs-settings-file','sample.gguf')
    p.select_option('#cvs-settings-file-curve','curve.gguf')
    for level in [0,25,50,75,100]:
        p.fill('#cvs-settings-file-level',str(level))
        p.click('#cvs-apply')
        p.wait_for_timeout(120)
        items=state['cvec']['items']
        assert len(items)==(1 if level==50 else 3)
        if level!=50:assert items[-1]['scale']==(level-50)/25
    p.select_option('#cvs-settings-file','linear.gguf')
    p.select_option('#cvs-settings-file-target','shared')
    p.click('#cvs-apply')
    p.wait_for_timeout(200)
    assert state['cvec']['mode']=='branch_lora' and state['cvec']['items'][0]['tag']=='shared'
    p.select_option('#cvs-settings-file','sample.gguf')
    p.click('#cvs-s-none')
    assert p.locator('#cvs-s-mask input:checked').count()==0 and p.locator('#cvs-mask input:checked').count()==39
    for width in (1280,390):
        p.set_viewport_size(dict(width=width,height=870))
        assert p.evaluate('document.documentElement.scrollWidth')==width and p.locator('#cvs-steered').is_visible()
    assert not errors,errors
    browser.close()
    print("UI PASS")
