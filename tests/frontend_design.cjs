// Run against a local app: NODE_PATH=/path/to/node_modules node tests/frontend_design.cjs
const assert = require('node:assert/strict');
const { chromium } = require('playwright');

async function main() {
    const browser = await chromium.launch({ headless: true });
    try {
        const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, reducedMotion: 'reduce' });
        const baseURL = process.env.UI_BASE_URL || 'http://127.0.0.1:8001';
        const origin = new URL(baseURL).origin;
        const externalRequests = [];
        const failedResources = [];
        await page.route('**/*', route => {
            const url = new URL(route.request().url());
            if (url.protocol.startsWith('http') && url.origin !== origin) {
                externalRequests.push(url.href);
                return route.abort();
            }
            return route.continue();
        });
        const errors = [];
        page.on('pageerror', error => errors.push(error.message));
        page.on('requestfailed', request => failedResources.push(request.url()));
        page.on('response', response => {
            if (response.url().includes('/static/') && !response.ok()) failedResources.push(response.url());
        });
        let clearFails = false;
        let streamFails = false;
        let uploadCount = 0;
        let savedSettings = null;
        await page.route('**/locale', route => route.fulfill({ json: { locale: 'zh' } }));
        await page.route('**/conversations', route => route.fulfill({
            status: route.request().method() === 'POST' && clearFails ? 500 : 200,
            json: route.request().method() === 'POST' ? { id: 'new-conversation' } : { conversations: [], active_id: null },
        }));
        await page.route('**/conversation/clear', route => route.fulfill({
            status: clearFails ? 500 : 200, json: { status: 'cleared' },
        }));
        await page.route('**/api/settings', route => {
            if (route.request().method() === 'POST') savedSettings = route.request().postDataJSON();
            return route.fulfill({ json: { chat_model: 'test-model', openai_base_url: 'https://example.com/v1' } });
        });
        await page.route('**/api/models?*', route => route.fulfill({ json: { models: ['account-model', 'ep-test'] } }));
        await page.route('**/chat-stream?*', async route => {
            await new Promise(resolve => setTimeout(resolve, 350));
            const events = streamFails
                ? [{ type: 'error', message: 'Test connection error' }]
                : [
                    { type: 'status', agent: 'CONVERSATION_AGENT' },
                    { type: 'token', content: '**Test reply**\n\n| Item | Result |\n| --- | --- |\n| Sleep | Discuss with a clinician |' },
                    { type: 'response', agent: 'CONVERSATION_AGENT', content: 'Test reply' },
                    { type: 'done' },
                ];
            await route.fulfill({ contentType: 'text/event-stream', body: events.map(event => `data: ${JSON.stringify(event)}\n\n`).join('') });
        });
        await page.route('**/upload', route => {
            uploadCount++;
            return route.fulfill({ json: {
                agent: 'CHEST_XRAY_AGENT', content: 'Test image response',
                needs_validation: true, validation_id: 'test-validation',
            } });
        });
        await page.route('**/validate', route => route.fulfill({ json: {
            status: 'validated', message: 'Review recorded', response: 'Test confirmed result',
        } }));
        const dialogs = [];
        page.on('dialog', async dialog => {
            dialogs.push(dialog.message());
            await dialog.accept();
        });
        await page.goto(baseURL, { waitUntil: 'networkidle' });
        assert.deepEqual(errors, [], 'Page initialization must succeed');
        for (const family of ['Font Awesome 6 Free', 'Font Awesome 6 Brands', 'Font Awesome 5 Free', 'Font Awesome 5 Brands', 'FontAwesome']) {
            const weight = family.includes('Free') ? '900' : '400';
            assert(await page.evaluate(async ({ family, weight }) => {
                const fonts = await document.fonts.load(`${weight} 16px "${family}"`);
                return fonts.length > 0 && fonts.every(font => font.status === 'loaded');
            }, { family, weight }), `Local icon font did not load: ${family}`);
        }
        assert.equal(await page.locator('.brand-mark i').evaluate(element =>
            getComputedStyle(element, '::before').content === 'none'), false);
        const favicon = await page.request.get(`${origin}/static/vendor/fontawesome@6.4.0/staff-snake.svg`);
        assert(favicon.ok(), 'Local favicon must be served');
        await page.selectOption('#locale-select', 'zh');
        await page.waitForFunction(() => document.documentElement.lang === 'zh');
        assert.equal(await page.locator('.sidebar').count(), 1);
        assert.equal(await page.locator('#settings-btn').getAttribute('aria-label'), '模型设置');

        for (const [width, height] of [[1440, 1000], [768, 900], [390, 844], [320, 640]]) {
            await page.setViewportSize({ width, height });
            assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `Overflow at ${width}px`);
            const send = await page.locator('#send-message').boundingBox();
            assert(send.y >= 0 && send.y + send.height <= height, `Composer outside viewport at ${width}px`);
            for (const selector of ['.brand', '.header-actions', '.suggestion', '.composer']) {
                for (const box of await page.locator(selector).all()) {
                    assert(await box.evaluate(element => element.scrollWidth <= element.clientWidth), `Content overflow in ${selector} at ${width}px`);
                }
            }
            await page.screenshot({ path: `/tmp/medical-ui-${width}.png`, fullPage: true });
        }
        await page.setViewportSize({ width: 1440, height: 1000 });
        await page.locator('[data-prompt="prompt_symptoms"]').click();
        assert.match(await page.inputValue('#message-input'), /身体症状/);
        await page.locator('#message-input').dispatchEvent('keydown', { key: 'Enter', isComposing: true });
        assert.equal(await page.locator('.user-message').count(), 0, 'IME Enter must not submit');
        await page.locator('#message-input').fill('Test question <img src=x onerror=alert(1)>');
        await page.locator('#send-message').click();
        assert(await page.locator('#send-message').isDisabled());
        assert(await page.locator('#clear-chat').isDisabled());
        await page.waitForFunction(() => !document.getElementById('send-message').disabled);
        assert.equal(await page.locator('#welcome-state').count(), 0);
        assert.equal(await page.locator('.user-message img').count(), 0, 'User input must remain text');
        assert.equal(await page.locator('.response-content table').count(), 1);
        await page.screenshot({ path: '/tmp/medical-ui-conversation.png', fullPage: true });

        clearFails = true;
        await page.locator('#clear-chat').click();
        await page.waitForFunction(() => !document.getElementById('clear-chat').disabled);
        assert.equal(await page.locator('.user-message').count(), 1, 'Failed clear must keep messages');
        assert(dialogs.some(text => text.includes('清空对话失败')));
        clearFails = false;
        await page.locator('#clear-chat').click();
        await page.locator('#welcome-state').waitFor();
        assert.match(await page.locator('#welcome-state h2').textContent(), /健康问题/);

        await page.locator('#image-upload').setInputFiles('sample_images/chest_x-ray_covid_and_normal/covid-example-02.jpeg');
        await page.locator('#preview-container').waitFor({ state: 'visible' });
        await page.locator('#send-message').click();
        await page.waitForFunction(() => !document.getElementById('send-message').disabled);
        assert.equal(uploadCount, 1);
        assert.equal(await page.locator('#image-upload').evaluate(element => element.files.length), 0);
        assert.equal(await page.locator('#preview-container').isVisible(), false);
        await page.locator('[data-validation="yes"]').click();
        await page.getByText('Test confirmed result', { exact: true }).waitFor();
        assert(await page.locator('[data-validation="yes"]').isDisabled());
        await page.setViewportSize({ width: 390, height: 844 });
        assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
        await page.screenshot({ path: '/tmp/medical-ui-image-review.png', fullPage: true });

        await page.locator('#settings-btn').click();
        await page.locator('#settingsModal').waitFor({ state: 'visible' });
        await page.waitForFunction(() => getComputedStyle(document.getElementById('settingsModal')).opacity === '1');
        assert.equal(await page.inputValue('#chat-model'), 'test-model');
        assert.equal(await page.inputValue('#provider-preset'), '');
        const presets = [
            ['ark', 'https://ark.cn-beijing.volces.com/api/v3', 'doubao-seed-2-1-pro-260915'],
            ['deepseek', 'https://api.deepseek.com/v1', 'deepseek-flash'],
            ['openai', 'https://api.openai.com/v1', 'gpt-4.1-mini'],
            ['qwen', 'https://dashscope.aliyuncs.com/compatible-mode/v1', 'qwen-plus'],
        ];
        for (const [provider, baseUrl, model] of presets) {
            await page.locator('#openai-api-key').fill('old-provider-key');
            await page.selectOption('#provider-preset', provider);
            assert.equal(await page.inputValue('#openai-base-url'), baseUrl);
            assert.equal(await page.inputValue('#chat-model'), model);
            assert.equal(await page.inputValue('#openai-api-key'), '');
        }
        await page.locator('#save-settings-btn').click();
        assert.equal(savedSettings, null, 'Switching provider without a new key must not save');
        assert.match(await page.locator('#settings-feedback').textContent(), /API Key/);
        await page.locator('#openai-api-key').fill('new-provider-key');
        await page.locator('#fetch-models-btn').click();
        await page.locator('#model-list').waitFor({ state: 'visible' });
        await page.selectOption('#model-list', 'ep-test');
        assert.equal(await page.inputValue('#chat-model'), 'ep-test');
        await page.selectOption('#provider-preset', '');
        await page.locator('#chat-model').fill('custom-model');
        assert.equal(await page.inputValue('#openai-base-url'), presets[3][1]);
        await page.locator('#save-settings-btn').click();
        await page.waitForFunction(() => document.getElementById('settings-feedback').classList.contains('alert-success'));
        assert.equal(savedSettings.chat_model, 'custom-model');
        assert.equal(savedSettings.openai_base_url, presets[3][1]);
        assert.equal(savedSettings.openai_api_key, 'new-provider-key');
        assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
        await page.screenshot({ path: '/tmp/medical-ui-settings.png', fullPage: true });
        await page.locator('#settingsModal .btn-close').click();
        await page.locator('#settingsModal').waitFor({ state: 'hidden' });

        streamFails = true;
        await page.locator('#message-input').fill('Test stream failure');
        await page.locator('#send-message').click();
        await page.getByText('Test connection error', { exact: true }).waitFor();
        assert.equal(await page.locator('#send-message').isDisabled(), false);
        await page.selectOption('#locale-select', 'en');
        await page.waitForFunction(() => document.documentElement.lang === 'en');
        assert.equal(await page.locator('#settings-btn').getAttribute('aria-label'), 'Model settings');
        assert.equal(await page.locator('#session-status-text').textContent(), 'Ready');
        await page.locator('#clear-chat').click();
        await page.locator('#welcome-state').waitFor();
        await page.screenshot({ path: '/tmp/medical-ui-english.png', fullPage: true });
        assert.deepEqual(errors, [], 'Browser must not raise JavaScript errors');
        assert.deepEqual(externalRequests, [], 'The interface must not request external assets');
        assert.deepEqual(failedResources, [], 'All local assets must load successfully');
        console.log('Passed: local assets and icon fonts with external traffic blocked, responsive layouts, bilingual labels, IME, streaming, safe rendering, clear errors, image cleanup, clinician review, settings, stream errors.');
    } finally {
        await browser.close();
    }
}

main().catch(error => {
    console.error(error);
    process.exitCode = 1;
});
