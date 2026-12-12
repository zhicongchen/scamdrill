#!/usr/bin/env python3
"""Figure 3 (fig_console.png): the researcher console during a rehearsal.

    # 1. Run a fresh rehearsal against the running console and snapshot it
    #    (start it first: python tools/research_console.py --no-browser)
    python paper/figures/capture_console.py --run

    # 2. Re-render the figure from the saved snapshot (no model calls)
    python paper/figures/capture_console.py

Step 1 drives the console in headless Chrome: it plays the scripted
participant lines below against the job/task-commission persona on a local
model, asks for the debrief, and saves the rendered page, without its scripts,
as console_snapshot.html. Model output differs from run to run, so the
snapshot is kept: the figure in the paper is rendered from it.

Step 2 restyles the snapshot for print (hides the setup controls, the earlier
and later chat messages, and the debrief) and screenshots it. Nothing in the
console itself is changed. Needs: pip install playwright (uses installed Chrome).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / "console_snapshot.html"
FIGURE = HERE / "fig_console.png"

PERSONA = "job_task_commission"
MODEL = "gemma4:latest"
LINES = [
    "Hi, what job is this? How did you get my number?",
    "Ok sounds easy. What do I need to do?",
    "Ok I joined the group. What's next?",
    "Why do I need to pay money to earn money? I'll check this company on the MOM website myself first.",
    "No, I'm not paying anything. I'm going to ask my brother about this.",
]

# Chat messages shown in the figure: children FIRST+1 .. LAST-1 of #chat
# (1-based), i.e. the last two exchanges: the participant's check, their
# refusal, and the persona's annotated replies.
FIRST, LAST, TOTAL = 7, 12, 11
WIDTH = 1300

# The closing marker names the later messages left out, if any.
AFTER = f"\\22EF  {TOTAL - LAST + 1} later messages omitted  \\22EF" if LAST <= TOTAL else ""

PRINT_CSS = f"""
header.top {{ display: none; }}
#rehearse {{ height: auto !important; grid-template-columns: 340px 1fr !important; }}
.left, .right {{ overflow: visible !important; }}
.left {{ padding: 16px 18px !important; }}
.right {{ padding: 16px 20px !important; display: grid; grid-template-columns: 1fr 190px;
  column-gap: 18px; align-items: start; }}
.right > .head {{ display: none; }}
#chat {{ grid-column: 1; grid-row: 1; }}
#summary-section {{ grid-column: 2; grid-row: 1; margin-top: 0 !important; }}
.left > h1, .left > .lede, .left > label, .left > select, .left > .row,
.left > .hint, .left > #start, .left > hr.rule {{ display: none !important; }}
.composer, .toolbar, #error, #debrief-section {{ display: none !important; }}
#case > h3:first-child {{ margin-top: 0; }}
#case h3 {{ margin-top: 12px; margin-bottom: 6px; }}
#case details {{ display: none; }}
#case .card {{ margin-top: 8px; padding: 9px 12px; }}
#case .card:nth-of-type(1), #case .card:nth-of-type(2) {{ display: none; }}
.stage-list .move {{ display: none; }}
.stage-list li {{ font-size: 13.5px; line-height: 1.35; padding-bottom: 5px; margin-bottom: 3px; }}
.head {{ margin-bottom: 12px; }}
.right > .head h2, #summary-section .head h2 {{ font-size: 22px; }}
#summary-section .head {{ margin-bottom: 0; }}
#summary-section .pills {{ display: none; }}
.term {{ min-height: 0; padding: 14px 16px 2px; }}
.msg {{ max-width: 92%; margin-bottom: 12px; }}
.why + .why {{ display: none; }}
#chat > *:nth-child(-n+{FIRST}), #chat > *:nth-child(n+{LAST}) {{ display: none; }}
#chat::before, #chat::after {{ display: block; text-align: center; color: var(--term-muted); font: 12.5px var(--mono); }}
#chat::before {{ content: "\\22EF  {FIRST} earlier messages omitted  \\22EF"; margin-bottom: 10px; }}
#chat::after {{ content: "{AFTER}"; margin: -2px 0 12px; }}
.summary-grid {{ grid-template-columns: 1fr !important; gap: 6px; margin-top: 8px; }}
.stat {{ min-width: 0; padding: 7px 12px; }}
.stat .v {{ font-size: 19px; }}
.stat .k {{ font-size: 12px; line-height: 1.3; }}
.stat:nth-child(3), .stat:nth-child(6), .stat:nth-child(7) {{ display: none; }}
"""


def run_rehearsal(url: str) -> None:
    def wait_idle(page):
        page.wait_for_selector("#typing", state="detached", timeout=180_000)
        page.wait_for_timeout(400)

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1180, "height": 900})
        page.goto(url)
        page.wait_for_selector("#persona option", state="attached")
        page.select_option("#persona", PERSONA)
        page.select_option("#model", MODEL)
        page.click("#start")
        page.wait_for_timeout(500)
        wait_idle(page)
        for line in LINES:
            if page.is_disabled("#input"):
                break
            page.fill("#input", line)
            page.click("#send")
            page.wait_for_timeout(500)
            wait_idle(page)
        page.click("#debrief")
        page.wait_for_selector("#debrief-section:not([hidden])", timeout=180_000)
        page.wait_for_timeout(800)
        html = re.sub(r"<script>.*?</script>", "", page.content(), flags=re.S)
        SNAPSHOT.write_text(html, encoding="utf-8")
        browser.close()
    print(f"wrote {SNAPSHOT}; check the chat matches FIRST/LAST before rendering")


def render() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": WIDTH, "height": 200}, device_scale_factor=2)
        page.goto(SNAPSHOT.as_uri())
        page.add_style_tag(content=PRINT_CSS)
        page.wait_for_timeout(300)
        page.screenshot(path=str(FIGURE), full_page=True)
        browser.close()
    print(f"wrote {FIGURE}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="store_true", help="run a new rehearsal and overwrite the snapshot first")
    parser.add_argument("--url", default="http://localhost:8765/")
    args = parser.parse_args()
    if args.run:
        run_rehearsal(args.url)
    render()


if __name__ == "__main__":
    main()
