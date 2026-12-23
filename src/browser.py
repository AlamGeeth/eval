"""Playwright browser driver for Mentimeter's participant interface.

Selectors use resilient semantic/accessibility heuristics (roles, labels, inputs,
visible text cues) so they survive minor CSS class hash changes. After running
`scripts/inspect_menti.py` against a live session, adjust SELECTORS below if needed.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from enum import Enum

from playwright.sync_api import Browser, Page, Playwright, TimeoutError as PWTimeout, sync_playwright


class ScreenState(str, Enum):
    JOIN = "join"
    NAME = "name"
    WAITING = "waiting"
    QUESTION_MCQ = "question_mcq"
    QUESTION_TEXT = "question_text"
    SUBMITTED = "submitted"
    ENDED = "ended"
    UNKNOWN = "unknown"


@dataclass
class QuizItem:
    item_type: str  # "mcq" | "text"
    question_text: str
    options: list[str] = field(default_factory=list)
    remaining_seconds: float | None = None
    fingerprint: str = ""

    def compute_fingerprint(self) -> str:
        norm_q = re.sub(r"\s+", " ", self.question_text.strip().lower())
        norm_opts = "|".join(re.sub(r"\s+", " ", o.strip().lower()) for o in self.options)
        raw = f"{self.item_type}::{norm_q}::{norm_opts}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def compute_item_fingerprint(item_type: str, question_text: str, options: list[str]) -> str:
    item = QuizItem(item_type=item_type, question_text=question_text, options=options)
    return item.compute_fingerprint()


# UI chrome strings to ignore when extracting question text / MCQ options
_IGNORED_BUTTON_TEXTS = {
    "submit",
    "send",
    "next",
    "skip",
    "join",
    "continue",
    "accept all",
    "reject all",
    "cookie settings",
    "open menu",
    "menu",
    "close",
    "help",
    "got it",
    "dismiss",
    "go to menti.com",
    "show instructions",
    "open q&a",
    "share code",
    "change appearance",
    "finish",
    "reactions",
    "more",
    "leave",
    "settings",
    "leaderboard",
    "ask a question",
}

_NON_QUESTION_HEADINGS = (
    "get ready to play",
    "respond quickly to get more points",
    "let's see your results",
    "let’s see your results",
    "all correct responses give max points",
    "loading result",
    "correct",
    "incorrect",
    "time is up",
    "time's up",
    "wait for the presenter",
    "waiting for the presenter",
    "you got it right",
    "better luck next time",
    "almost there",
    "fastest finger",
    "current leaderboard",
    "final leaderboard",
)

_WAITING_PATTERNS = (
    "wait for the presenter",
    "waiting for the presenter",
    "get ready",
    "look at your screen",
    "prepare to answer",
    "presenter to show the next slide",
    "watch the screen",
)

_SUBMITTED_PATTERNS = (
    "you have already voted",
    "thanks for participating",
    "thank you for participating",
    "your answer has been submitted",
    "answer submitted",
    "time is up",
    "time's up",
    "voting is closed",
    "results are in",
    "response recorded",
)

_ENDED_PATTERNS = (
    "the presentation has ended",
    "presentation has ended",
    "thanks for joining",
    "thank you for joining",
    "create your own mentimeter",
    "quiz has ended",
)

_TIMER_RE = re.compile(r"\b(\d{1,3})\s*(?:s|sec|secs|seconds?)?\b", re.IGNORECASE)


class MentimeterDriver:
    def __init__(self, url: str = "https://www.menti.com", headless: bool = False) -> None:
        self.url = url
        self.headless = headless
        self._pw: Playwright | None = None
        self._browser: Browser | None = None
        self.page: Page | None = None

    def start(self) -> None:
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=self.headless)
        self.page = self._browser.new_page(viewport={"width": 1280, "height": 820})
        self.page.set_default_timeout(10000)

    def close(self) -> None:
        try:
            if self._browser:
                self._browser.close()
        finally:
            if self._pw:
                self._pw.stop()
            self._browser = None
            self._pw = None
            self.page = None

    def _dismiss_cookie_banner(self) -> None:
        assert self.page is not None
        for label in ("Accept all", "Reject all", "Accept", "Got it"):
            try:
                btn = self.page.get_by_role("button", name=re.compile(f"^{re.escape(label)}$", re.I))
                if btn.count() > 0 and btn.first.is_visible():
                    btn.first.click(timeout=1500)
                    return
            except Exception:
                continue

    def join_session(self, code: str, max_retries: int = 3) -> bool:
        """Join a Mentimeter session by code with retries on slow loads or failures."""
        assert self.page is not None
        clean_code = re.sub(r"\s+", "", code)

        for attempt in range(1, max_retries + 1):
            try:
                self.page.goto(self.url, wait_until="domcontentloaded", timeout=20000)
                self.page.wait_for_timeout(1200)
                self._dismiss_cookie_banner()

                code_input = self.page.locator(
                    'input[inputmode="numeric"], input[name*="code" i], input[placeholder*="code" i], input[type="tel"], input[type="text"]'
                ).first
                code_input.wait_for(state="visible", timeout=10000)
                code_input.fill(clean_code)

                join_btn = self.page.get_by_role(
                    "button", name=re.compile(r"(join|submit|enter)", re.I)
                ).first
                if join_btn.is_visible():
                    join_btn.click(timeout=5000)
                else:
                    code_input.press("Enter")

                # Wait for URL or screen transition away from join screen
                for _ in range(16):
                    self.page.wait_for_timeout(500)
                    self._dismiss_cookie_banner()
                    state = self.detect_screen_state()
                    if state != ScreenState.JOIN:
                        return True
                    # Check explicit invalid code error
                    body_low = (self.page.locator("body").inner_text(timeout=2000) or "").lower()
                    if "not found" in body_low or "invalid code" in body_low or "couldn't find" in body_low:
                        break
            except Exception:
                if attempt == max_retries:
                    return False
                time.sleep(min(1.5 * attempt, 4.0))
        return False

    def _read_dom_probe(self) -> dict:
        assert self.page is not None
        return self.page.evaluate(
            """
            () => {
              const isVisible = (el) => {
                const r = el.getBoundingClientRect();
                const s = window.getComputedStyle(el);
                return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none';
              };
              const bodyText = (document.body.innerText || '').trim();
              const headings = [...document.querySelectorAll('h1, h2, h3, [role="heading"], legend')]
                .filter(isVisible)
                .map(el => (el.innerText || '').trim())
                .filter(Boolean);

              const optionEls = [...document.querySelectorAll(
                'button, [role="radio"], [role="option"], label[for], [role="checkbox"]'
              )].filter(isVisible).map(el => ({
                tag: el.tagName.toLowerCase(),
                role: el.getAttribute('role') || '',
                text: (el.innerText || '').trim(),
                disabled: el.hasAttribute('disabled') || el.getAttribute('aria-disabled') === 'true',
              }));

              const inputs = [...document.querySelectorAll('textarea, input[type="text"], input:not([type])')]
                .filter(isVisible)
                .map(el => ({
                  tag: el.tagName.toLowerCase(),
                  placeholder: el.getAttribute('placeholder') || '',
                  maxlength: el.getAttribute('maxlength') || '',
                  ariaLabel: el.getAttribute('aria-label') || '',
                  disabled: el.hasAttribute('disabled'),
                }));

              const timerCandidates = [...document.querySelectorAll('[data-testid*="timer" i], [aria-label*="time" i], [class*="timer" i], [class*="countdown" i]')]
                .filter(isVisible)
                .map(el => (el.innerText || '').trim())
                .filter(Boolean);

              return {
                url: location.href,
                bodyText: bodyText.slice(0, 3000),
                headings,
                optionEls,
                inputs,
                timerCandidates,
              };
            }
            """
        )

    def _filter_options(self, option_els: list[dict]) -> list[str]:
        seen: set[str] = set()
        opts: list[str] = []
        for el in option_els:
            if el.get("disabled"):
                continue
            txt = re.sub(r"\s+", " ", (el.get("text") or "")).strip()
            if not txt or len(txt) > 220:
                continue
            if txt.lower() in _IGNORED_BUTTON_TEXTS:
                continue
            if txt.lower().startswith("submit") and len(txt) < 20:
                continue
            if txt in seen:
                continue
            seen.add(txt)
            opts.append(txt)
        return opts

    def detect_screen_state(self) -> ScreenState:
        assert self.page is not None
        try:
            probe = self._read_dom_probe()
        except Exception:
            return ScreenState.UNKNOWN

        url_low = (probe.get("url") or "").lower()
        body_low = (probe.get("bodyText") or "").lower()

        if any(p in body_low for p in _ENDED_PATTERNS):
            return ScreenState.ENDED

        headings = [h.strip() for h in (probe.get("headings") or []) if h.strip()]
        if headings:
            h_low = headings[0].lower().rstrip(".!…")
            if h_low in _NON_QUESTION_HEADINGS or any(
                h_low.startswith(p) for p in (
                    "get ready to play",
                    "respond quickly",
                    "let's see your results",
                    "let’s see your results",
                    "all correct responses",
                    "loading result",
                )
            ):
                return ScreenState.WAITING

        # Join page heuristic
        if ("enter the code" in body_low or "join a presentation" in body_low) and probe.get("inputs"):
            if "menti.com" in url_low and "/al" not in url_low:
                return ScreenState.JOIN

        if any(p in body_low for p in _SUBMITTED_PATTERNS):
            return ScreenState.SUBMITTED

        inputs = [i for i in probe.get("inputs", []) if not i.get("disabled")]
        if inputs:
            meta = " ".join(
                (i.get("placeholder", "") + " " + i.get("ariaLabel", "")).lower()
                for i in inputs
            )
            if "name" in meta or "nickname" in meta or "enter your name" in body_low:
                return ScreenState.NAME
            # Exclude join-code inputs just in case
            if "code" not in meta:
                return ScreenState.QUESTION_TEXT

        options = self._filter_options(probe.get("optionEls", []))
        if len(options) >= 2 and probe.get("headings"):
            return ScreenState.QUESTION_MCQ

        if any(p in body_low for p in _WAITING_PATTERNS):
            return ScreenState.WAITING

        return ScreenState.UNKNOWN

    def detect_feedback_result(self) -> bool | None:
        """Read Mentimeter's post-question feedback heading ('Correct' / 'Incorrect')."""
        assert self.page is not None
        try:
            probe = self._read_dom_probe()
        except Exception:
            return None
        headings = [h.strip() for h in (probe.get("headings") or []) if h.strip()]
        if not headings:
            return None
        h_low = headings[0].lower().rstrip(".!…")
        if h_low == "correct" or h_low.startswith("you got it right"):
            return True
        if h_low == "incorrect" or h_low.startswith("better luck next time"):
            return False
        return None

    def extract_item(self) -> QuizItem | None:
        """Read the current active question item from the DOM."""
        assert self.page is not None
        try:
            probe = self._read_dom_probe()
        except Exception:
            return None

        headings = probe.get("headings") or []
        question_text = headings[0] if headings else ""
        if not question_text:
            return None

        # Parse remaining timer if visible
        remaining: float | None = None
        for cand in probe.get("timerCandidates") or []:
            m = _TIMER_RE.search(cand)
            if m:
                val = float(m.group(1))
                if 1 <= val <= 300:
                    remaining = val
                    break

        inputs = [i for i in probe.get("inputs", []) if not i.get("disabled")]
        if inputs:
            item = QuizItem(
                item_type="text",
                question_text=question_text,
                options=[],
                remaining_seconds=remaining,
            )
            item.fingerprint = item.compute_fingerprint()
            return item

        options = self._filter_options(probe.get("optionEls", []))
        if len(options) >= 2:
            item = QuizItem(
                item_type="mcq",
                question_text=question_text,
                options=options,
                remaining_seconds=remaining,
            )
            item.fingerprint = item.compute_fingerprint()
            return item

        return None

    def submit_mcq(self, option_text: str) -> bool:
        """Select the MCQ option matching option_text and click Submit if present."""
        assert self.page is not None
        needle = option_text.strip()
        pattern = re.compile(re.escape(needle), re.I)

        strategies = [
            lambda: self.page.get_by_role("radio", name=pattern).first,
            lambda: self.page.get_by_role("button", name=pattern).first,
            lambda: self.page.get_by_role("option", name=pattern).first,
            lambda: self.page.get_by_role("checkbox", name=pattern).first,
            lambda: self.page.locator("label, button").filter(has_text=pattern).first,
            lambda: self.page.get_by_text(needle, exact=False).first,
        ]

        clicked = False
        for get_loc in strategies:
            try:
                loc = get_loc()
                if loc.count() == 0 or not loc.is_visible():
                    continue
                loc.scroll_into_view_if_needed(timeout=1500)
                try:
                    loc.click(timeout=2500)
                except Exception:
                    # Fallback if an animation overlay briefly intercepts pointer events
                    loc.click(timeout=2500, force=True)
                clicked = True
                break
            except Exception:
                continue

        if not clicked:
            return False

        self.page.wait_for_timeout(250)

        # Click Submit if a separate submit button exists
        try:
            submit_btn = self.page.get_by_role(
                "button", name=re.compile(r"^(submit|send|vote|confirm)$", re.I)
            )
            if submit_btn.count() > 0 and submit_btn.first.is_visible() and submit_btn.first.is_enabled():
                submit_btn.first.click(timeout=5000)
                self.page.wait_for_timeout(400)
        except Exception:
            pass
        return True

    def submit_name(self, player_name: str = "NovaAgent") -> bool:
        """Auto-fill Mentimeter's 'Enter your name' screen and join the quiz."""
        assert self.page is not None
        try:
            field = self.page.locator('input[type="text"], input:not([type])').first
            field.wait_for(state="visible", timeout=5000)
            field.fill(player_name)
            self.page.wait_for_timeout(150)

            join_btn = self.page.get_by_role(
                "button", name=re.compile(r"(join|start|continue|enter|submit|go)", re.I)
            )
            if join_btn.count() > 0 and join_btn.first.is_visible() and join_btn.first.is_enabled():
                join_btn.first.click(timeout=5000)
            else:
                field.press("Enter")
            self.page.wait_for_timeout(500)
            return True
        except Exception:
            return False

    def submit_text(self, answer: str) -> bool:
        """Type answer into the active text input/textarea and click Submit."""
        assert self.page is not None
        try:
            field = self.page.locator('textarea, input[type="text"], input:not([type])').first
            field.wait_for(state="visible", timeout=5000)
            max_len_attr = field.get_attribute("maxlength")
            payload = answer.strip()
            if max_len_attr and max_len_attr.isdigit():
                payload = payload[: int(max_len_attr)]

            field.fill(payload)
            self.page.wait_for_timeout(150)

            submit_btn = self.page.get_by_role(
                "button", name=re.compile(r"^(submit|send|enter|confirm)$", re.I)
            )
            if submit_btn.count() > 0 and submit_btn.first.is_visible() and submit_btn.first.is_enabled():
                submit_btn.first.click(timeout=5000)
            else:
                field.press("Enter")

            self.page.wait_for_timeout(400)
            return True
        except PWTimeout:
            return False
        except Exception:
            return False
