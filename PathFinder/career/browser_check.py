"""Optional. Run against the local server with Playwright and Chromium installed."""
from playwright.sync_api import sync_playwright
import shutil,sys
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=shutil.which('chromium'))
    for width in (390,1280):
        page=browser.new_page(viewport={'width':width,'height':820})
        page.set_default_timeout(4000)
        page.goto(sys.argv[1])
        page.get_by_text('I enjoy coding and math',exact=True).first.click()
        page.wait_for_selector('article')
        assert 'Game developer' in page.locator('article').inner_text()
        page.locator('[type=text]').fill('Data analyst guide for averages')
        page.locator('form button').click()
        page.locator('article').filter(has_text='Compare average').first.wait_for()
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        print(width,'passed')
    browser.close()
