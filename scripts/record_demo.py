"""Record the running Streamlit app to media/demo.mp4 (needs Microsoft Edge and ffmpeg).

Start the app first:  streamlit run app.py --server.headless true
Then run:             python scripts/record_demo.py "question 1" "question 2"
"""

import subprocess
import sys
import tempfile
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://localhost:8501"
SIZE = {"width": 1280, "height": 720}
OUTPUT = Path(__file__).resolve().parent.parent / "media"


def record(questions: list[str]) -> None:
    OUTPUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        # Load the models in a first page so the video starts on a ready app.
        warmup = browser.new_page()
        warmup.goto(URL)
        warmup.get_by_label("Question").wait_for(timeout=300_000)
        warmup.close()

        context = browser.new_context(
            viewport=SIZE, record_video_dir=folder, record_video_size=SIZE
        )
        page = context.new_page()
        started = time.perf_counter()
        page.goto(URL)
        box = page.get_by_label("Question")
        box.wait_for(timeout=60_000)
        blank = time.perf_counter() - started  # cut the loading screen from the video
        page.wait_for_timeout(1500)
        for n, question in enumerate(questions, start=1):
            box.fill("")
            box.press_sequentially(question, delay=55)
            box.press("Enter")
            page.wait_for_timeout(1000)
            page.locator("[data-testid=stStatusWidget]").wait_for(state="hidden")
            page.locator(".hit").first.wait_for(timeout=60_000)
            page.wait_for_timeout(4500)
            page.screenshot(path=OUTPUT / f"demo-{n}.png")
            page.mouse.move(640, 500)
            for _ in range(8):
                page.mouse.wheel(0, 50)
                page.wait_for_timeout(150)
            page.wait_for_timeout(2500)
            page.mouse.wheel(0, -2000)
            page.wait_for_timeout(600)
        video = page.video.path()
        context.close()
        browser.close()
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{blank:.2f}", "-i", video]
            + ["-c:v", "libx264"]
            + ["-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
            + [str(OUTPUT / "demo.mp4")],
            check=True,
        )


if __name__ == "__main__":
    record(sys.argv[1:])
