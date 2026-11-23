// Run against the isolated HTTP fixture: NODE_PATH=/path/to/node_modules node tests/frontend_history.cjs
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const { chromium } = require('playwright');

async function main() {
    const browser = await chromium.launch({ headless: true });
    try {
        const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, reducedMotion: 'reduce' });
        const errors = [];
        page.on('pageerror', error => errors.push(error.message));
        const renameValue = '随访记录 <img src=x onerror=alert(1)>';
        page.on('dialog', dialog => dialog.accept(dialog.type() === 'prompt' ? renameValue : undefined));
        const baseURL = process.env.UI_BASE_URL || 'http://127.0.0.1:8002';
        const waitReady = () => page.waitForFunction(() => !document.getElementById('send-message').disabled);
        const row = title => page.locator('.history-row').filter({ has: page.locator('.history-title', { hasText: title }) });
        await page.goto(baseURL, { waitUntil: 'networkidle' });
        await waitReady();
        await page.locator('#clear-chat').click();
        await waitReady();
        await page.getByText('新对话1', { exact: true }).waitFor();
        await page.locator('#message-input').fill('First question <img src=x onerror=alert(1)>');
        await page.locator('#send-message').click();
        await page.waitForFunction(() => !document.getElementById('send-message').disabled);
        assert.equal(await page.locator('.assistant-message').count(), 1);
        await page.reload({ waitUntil: 'networkidle' });
        await page.waitForFunction(() => !document.getElementById('send-message').disabled);
        assert.equal(await page.locator('.user-message').count(), 1);
        assert.equal(await page.locator('.user-message img').count(), 0);
        assert.equal(await page.locator('.assistant-message').count(), 1);

        await page.locator('#clear-chat').click();
        await waitReady();
        await page.getByText('新对话2', { exact: true }).waitFor();
        await page.locator('#message-input').fill('Second question');
        await page.locator('#send-message').click();
        await page.waitForFunction(() => !document.getElementById('send-message').disabled);
        await row('新对话1').click({ button: 'right' });
        await page.locator('[data-action="rename"]').click();
        await page.getByText(renameValue, { exact: true }).waitFor();
        assert.equal(await page.locator('.history-title img').count(), 0);
        await page.reload({ waitUntil: 'networkidle' });
        await waitReady();
        await page.getByText(renameValue, { exact: true }).waitFor();
        await row(renameValue).locator('.history-more').click();
        const downloadPromise = page.waitForEvent('download');
        await page.locator('[data-action="export"]').click();
        const download = await downloadPromise;
        assert(download.suggestedFilename().endsWith('.json'));
        const exported = JSON.parse(await fs.readFile(await download.path(), 'utf8'));
        assert.equal(exported.title, renameValue);
        assert.equal(exported.messages.length, 2);
        assert.match(exported.messages[0].content, /First question/);
        assert.match(await page.locator('.user-message').textContent(), /Second question/, 'Export must not switch chat');
        await waitReady();
        for (const [width, height] of [[1440, 1000], [768, 900], [390, 844], [320, 640]]) {
            await page.setViewportSize({ width, height });
            if (width <= 768) await page.locator('#history-btn').click();
            assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
            for (const selector of ['.app-header', '.header-actions', '.sidebar', '.history-row']) {
                assert(await page.locator(selector).first().evaluate(element => element.scrollWidth <= element.clientWidth), selector);
            }
            await page.screenshot({ path: `/tmp/medical-history-sidebar-${width}.png`, fullPage: true });
            await row(renameValue).locator('.history-more').click();
            const box = await page.locator('#history-menu').boundingBox();
            assert(box.x >= 0 && box.x + box.width <= width && box.y + box.height <= height);
            await page.screenshot({ path: `/tmp/medical-history-menu-${width}.png`, fullPage: true });
            await page.keyboard.press('Escape');
            assert(await page.locator('#history-menu').isHidden());
        }
        await row(renameValue).locator('.history-open').click();
        await waitReady();
        assert.equal(await page.locator('.sidebar').evaluate(element => element.classList.contains('is-open')), false);
        assert.match(await page.locator('.user-message').textContent(), /First question/);
        await page.locator('#message-input').fill('Follow-up to first question');
        await page.locator('#send-message').click();
        await page.waitForFunction(() => !document.getElementById('send-message').disabled);
        assert.equal(await page.locator('.user-message').count(), 2);
        await page.locator('#history-btn').click();
        await row(renameValue).locator('.history-more').click();
        await page.keyboard.press('End');
        assert.equal(await page.locator('[data-action="delete"]').evaluate(element => element === document.activeElement), true);
        await page.keyboard.press('Enter');
        await page.getByText(renameValue, { exact: true }).waitFor({ state: 'detached' });
        await waitReady();
        await page.locator('.sidebar-close').click();
        await page.locator('#welcome-state').waitFor();
        await page.locator('#clear-chat').click();
        await waitReady();
        await page.locator('#history-btn').click();
        await page.getByText('新对话3', { exact: true }).waitFor();
        await page.locator('.sidebar-close').click();
        await page.reload({ waitUntil: 'networkidle' });
        await page.waitForFunction(() => !document.getElementById('send-message').disabled);
        assert.equal(await page.locator('.user-message').count(), 0);
        assert.deepEqual(errors, []);
        console.log('Passed: sidebar, numbered empty chats, context menu, safe persistent rename, JSON download, no export switch, continued replies, keyboard actions, deletion, desktop/mobile layouts.');
    } finally {
        await browser.close();
    }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
