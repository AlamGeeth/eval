"""Interactive Playwright DOM inspector for live Mentimeter reconnaissance.

Run while hosting a test session from your phone:
    python scripts/inspect_menti.py --code 12345678

Each time you press Enter in the terminal, the script saves:
- A JSON snapshot of visible text, buttons, inputs, roles, aria-* and data-testid attrs
- A full-page PNG screenshot in artifacts/dom_snapshots/

This lets us verify exact selectors for every Mentimeter participant screen:
JOIN, WAITING, MCQ, SHORT TEXT, SUBMITTED, and ENDED.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "dom_snapshots"

SNAPSHOT_JS = """
() => {
  const isVisible = (el) => {
    const r = el.getBoundingClientRect();
    const style = window.getComputedStyle(el);
    return r.width > 0 && r.height > 0 && style.visibility !== 'hidden' && style.display !== 'none';
  };

  const pickAttrs = (el) => {
    const out = {};
    for (const attr of el.attributes) {
      if (['id', 'name', 'type', 'role', 'placeholder', 'maxlength', 'aria-label', 'aria-checked', 'aria-pressed', 'data-testid', 'disabled'].includes(attr.name)) {
        out[attr.name] = attr.value;
      }
    }
    return out;
  };

  const buttons = [...document.querySelectorAll('button, [role="button"], [role="radio"], [role="checkbox"], label')]
    .filter(isVisible)
    .map((el) => ({
      tag: el.tagName.toLowerCase(),
      text: (el.innerText || '').trim().slice(0, 200),
      attrs: pickAttrs(el),
      classes: (el.className || '').toString().slice(0, 120),
    }));

  const inputs = [...document.querySelectorAll('input, textarea')]
    .filter(isVisible)
    .map((el) => ({
      tag: el.tagName.toLowerCase(),
      value: (el.value || '').slice(0, 120),
      attrs: pickAttrs(el),
      classes: (el.className || '').toString().slice(0, 120),
    }));

  const headings = [...document.querySelectorAll('h1, h2, h3, [role="heading"], legend')]
    .filter(isVisible)
    .map((el) => ({
      tag: el.tagName.toLowerCase(),
      text: (el.innerText || '').trim().slice(0, 300),
      attrs: pickAttrs(el),
    }));

  return {
    url: location.href,
    title: document.title,
    body_text: (document.body.innerText || '').trim().slice(0, 2000),
    headings,
    buttons,
    inputs,
  };
}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect live Mentimeter participant DOM.")
    parser.add_argument("--code", required=True, help="Mentimeter join code")
    parser.add_argument("--url", default="https://www.menti.com", help="Base URL")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Snapshots will be saved to: {OUT_DIR}")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.goto(args.url, wait_until="domcontentloaded")
        print(f"Opened {args.url}. Code to enter: {args.code}")

        idx = 1
        while True:
            label = input(
                f"\n[{idx}] Enter a screen label (e.g. join, waiting, mcq, text, submitted, ended) or 'q' to quit: "
            ).strip()
            if label.lower() == "q":
                break
            if not label:
                label = f"screen_{idx}"
            safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
            ts = int(time.time())
            snap = page.evaluate(SNAPSHOT_JS)
            json_path = OUT_DIR / f"{idx:02d}_{safe_label}_{ts}.json"
            png_path = OUT_DIR / f"{idx:02d}_{safe_label}_{ts}.png"
            json_path.write_text(json.dumps(snap, indent=2, ensure_ascii=False), encoding="utf-8")
            page.screenshot(path=str(png_path), full_page=True)
            print(f"Saved {json_path.name} and {png_path.name}")
            print(f"  Headings: {len(snap['headings'])} | Buttons: {len(snap['buttons'])} | Inputs: {len(snap['inputs'])}")
            idx += 1

        browser.close()


if __name__ == "__main__":
    main()
