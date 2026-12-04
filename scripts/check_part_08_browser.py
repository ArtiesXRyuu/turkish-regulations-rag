#!/usr/bin/env python3
"""Inspect the actual local interface in Chromium with optional Playwright."""

import argparse
import json
from pathlib import Path

from check_part_08_ui import QUESTIONS


def inspect_ui(port, chromium, output):
    from playwright.sync_api import expect, sync_playwright

    base = f"http://127.0.0.1:{port}"
    output.mkdir(parents=True, exist_ok=True)
    external = []
    errors = []
    requests = []
    result = {"browser": "Chromium", "viewports": {}, "screenshots": []}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=chromium, headless=True,
                                              args=["--no-sandbox", "--disable-background-networking"])
        context = browser.new_context(viewport={"width": 1440, "height": 900}, locale="tr-TR")
        def restrict(route):
            url = route.request.url
            if not url.startswith(base + "/"):
                external.append(url.split("/", 3)[2])
                route.abort()
            else:
                requests.append(route.request.resource_type)
                route.continue_()
        context.route("**/*", restrict)

        def new_page(width, height):
            page = context.new_page()
            page.set_viewport_size({"width": width, "height": height})
            page.on("pageerror", lambda error: errors.append(str(error)[:200]))
            page.goto(base + "/", wait_until="domcontentloaded", timeout=15000)
            expect(page.get_by_role("heading", name="Üniversite Mevzuat Asistanı")).to_be_visible()
            expect(page.get_by_text("Sentetik test korpusu kullanılmaktadır.")).to_be_visible()
            expect(page.get_by_text("Yerel yapay zekâ modeli").first).to_be_visible()
            return page

        def question(page):
            return page.locator("#rag-question textarea")

        def status(page):
            return page.locator("#rag-status textarea, #rag-status input")

        def screenshot(page, name):
            path = output / (name + ".png")
            page.screenshot(path=path, full_page=True, animations="disabled")
            result["screenshots"].append(path.name)

        def dimensions(page, name, width, height):
            scroll_width = page.evaluate("document.documentElement.scrollWidth")
            assert scroll_width <= width + 1, (name, scroll_width)
            result["viewports"][name] = {"width": width, "height": height, "scroll_width": scroll_width}

        desktop = new_page(1440, 900)
        screenshot(desktop, "desktop-initial")
        question(desktop).fill(QUESTIONS["direct"])
        desktop.get_by_role("button", name="Soru sor").click()
        expect(status(desktop)).to_have_value("Doğrulanmış yanıt", timeout=45000)
        expect(desktop.locator("#rag-sources article")).to_have_count(1)
        expect(desktop.locator("#rag-sources blockquote")).to_contain_text("mercan belgesi")
        dimensions(desktop, "desktop", 1440, 900)
        screenshot(desktop, "desktop-supported")

        compact = new_page(1024, 768)
        expect(question(compact)).to_have_value("")
        expect(compact.locator("#rag-sources article")).to_have_count(0)
        expect(question(desktop)).to_have_value(QUESTIONS["direct"])
        dimensions(compact, "compact", 1024, 768)
        compact.close()

        question(desktop).fill("")
        desktop.get_by_role("button", name="Soru sor").click()
        expect(status(desktop)).to_have_value("Soru geçersiz")
        expect(desktop.locator("#rag-sources article")).to_have_count(0)
        desktop.locator("#rag-clear").click()
        expect(question(desktop)).to_have_value("")
        expect(status(desktop)).to_have_value("Soru bekleniyor")
        result["clear_and_invalid_remove_prior_citations"] = True

        mobile = new_page(390, 844)
        question(mobile).fill(QUESTIONS["multi_source"])
        question(mobile).press("Shift+Enter")
        expect(status(mobile)).to_have_value("Doğrulanmış yanıt", timeout=45000)
        expect(mobile.locator("#rag-sources article")).to_have_count(2)
        expect(mobile.locator("#rag-sources blockquote").first).to_be_visible()
        dimensions(mobile, "narrow", 390, 844)
        screenshot(mobile, "mobile-two-sources")
        question(mobile).fill(QUESTIONS["unsupported"])
        mobile.get_by_role("button", name="Soru sor").click()
        expect(status(mobile)).to_have_value("Yeterli kaynak bulunamadı", timeout=45000)
        expect(mobile.locator("#rag-sources article")).to_have_count(0)
        screenshot(mobile, "mobile-abstention")
        result["keyboard_submit"] = True
        result["isolated_tabs"] = True
        result["local_requests"] = len(requests)
        result["external_requests"] = external
        result["page_errors"] = errors
        assert not external and not errors, (external, errors)
        browser.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--chromium", default="/usr/bin/chromium")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(inspect_ui(args.port, args.chromium, args.output_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
