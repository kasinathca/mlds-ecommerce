from pathlib import Path
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from functools import partial
from threading import Thread
server=ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=str(ROOT/'site')))
Thread(target=server.serve_forever,daemon=True).start()
URL=f'http://127.0.0.1:{server.server_address[1]}/index.html'
OUT=ROOT/'REPORT_INPUTS/screenshots'
OUT.mkdir(parents=True,exist_ok=True)
with sync_playwright() as p:
 browser=p.chromium.launch(headless=True,executable_path='/usr/bin/chromium',args=['--no-sandbox','--disable-dev-shm-usage'])
 for w,h in [(1440,900),(390,844),(1024,768)]:
  page=browser.new_page(viewport={'width':w,'height':h},device_scale_factor=1,accept_downloads=True)
  errors=[]
  page.on('pageerror',lambda e:errors.append('PAGE '+str(e)))
  page.on('console',lambda m:errors.append('CONSOLE '+m.text) if m.type=='error' else None)
  # Browser navigation is blocked by container policy; inject the exact local HTML/CSS/JS in about:blank.
  html=(ROOT/'site/index.html').read_text(encoding='utf-8')
  html=html.replace('<link rel="stylesheet" href="assets/style.css">','').replace('<script defer src="assets/model_data.js"></script>','').replace('<script defer src="assets/app.js"></script>','')
  page.set_content(html,wait_until='load')
  page.add_style_tag(content=(ROOT/'site/assets/style.css').read_text(encoding='utf-8'))
  page.add_script_tag(content=(ROOT/'site/assets/model_data.js').read_text(encoding='utf-8'))
  page.add_script_tag(content=(ROOT/'site/assets/app.js').read_text(encoding='utf-8'))
  page.locator('#page-overview').wait_for(state='visible')
  assert page.locator('#monthly-chart svg rect.bar').count()==10
  page.evaluate('window.scrollTo({top:0,behavior:"instant"})')
  page.wait_for_timeout(100)
  page.screenshot(path=str(OUT/f'overview_{w}.png'),full_page=True)
  # Move across four sections, chart updates and data exports.
  page.locator('[data-page="dataset"]').click()
  page.locator('#dimension').select_option('visitor')
  assert page.locator('#segment-table tbody tr').count()==3
  page.evaluate('window.scrollTo({top:0,behavior:"instant"})')
  page.wait_for_timeout(100)
  page.screenshot(path=str(OUT/f'dataset_{w}.png'),full_page=True)
  with page.expect_download() as download_info:
   page.locator('#export-segment').click()
  assert download_info.value.suggested_filename.endswith('.csv')
  page.locator('[data-page="models"]').click()
  assert page.locator('#cm-tp').inner_text().startswith('227')
  assert page.locator('#model-comparison-body tr').count()==5
  page.locator('[data-curve="pr"]').click()
  assert 'Precision–recall' in page.locator('#curve-caption').inner_text()
  page.evaluate('window.scrollTo({top:0,behavior:"instant"})')
  page.wait_for_timeout(100)
  page.screenshot(path=str(OUT/f'models_{w}.png'),full_page=True)
  page.locator('[data-page="predict"]').click()
  page.locator('[data-preset="moderate"]').click()
  assert page.locator('#prediction-value').inner_text()=='—'
  assert 'click Evaluate session' in page.locator('#prediction-class').inner_text()
  page.locator('#session-form button[type=submit]').click()
  assert page.locator('#prediction-value').inner_text().startswith('50.0')
  value=page.locator('#prediction-value').inner_text()
  page.locator('#product').fill('45')
  page.locator('#session-form button[type=submit]').click()
  updated=page.locator('#prediction-value').inner_text()
  assert '%' in updated and updated!=value,(value,updated)
  page.evaluate('window.scrollTo({top:0,behavior:"instant"})')
  page.wait_for_timeout(100)
  page.screenshot(path=str(OUT/f'prediction_{w}.png'),full_page=True)
  page.locator('#admin').focus()
  assert page.locator('#floating-tip').is_visible()
  page.keyboard.press('Escape')
  assert page.locator('#floating-tip').is_hidden()
  page.locator('[data-page="method"]').click()
  assert page.locator('#page-method').is_visible()
  page.evaluate('window.scrollTo({top:0,behavior:"instant"})')
  page.wait_for_timeout(100)
  page.screenshot(path=str(OUT/f'methodology_{w}.png'),full_page=True)
  overflow=page.evaluate('document.documentElement.scrollWidth > window.innerWidth')
  assert not overflow, f'horizontal overflow at {w}'
  assert not errors,errors
  print(f'{w}px: OK; prediction {value} -> {updated}; 5 pages; tooltip; export; no console errors')
  page.close()
 browser.close()
 server.shutdown()
