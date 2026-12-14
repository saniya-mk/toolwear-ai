"""Phase 9 end-to-end Playwright smoke test across all 9 dashboard pages at 1440x900 and 390px."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Page, sync_playwright

from toolwear.config import REPO_ROOT

PAGES_ORDER: tuple[tuple[str, str, str], ...] = (
    ("Overview", "Real-time CNC milling flank wear estimation", "01_overview_desktop.png"),
    ("Analyzer", "Wear Analyzer", "02_analyzer_upload_desktop.png"),
    ("Batch Analysis", "Batch Tool-Life Analysis", "03_batch_analysis_desktop.png"),
    ("Tool Life Simulation", "Tool Life Simulation", "04_simulation_desktop.png"),
    ("Pipeline Explorer", "Pipeline Explorer", "05_pipeline_explorer_desktop.png"),
    ("Model Performance", "Model Performance (3-Fold LOCO)", "06_model_performance_desktop.png"),
    ("Test Lab", "Test Lab", "07_test_lab_desktop.png"),
    ("Live Rig", "ESP32 Live Rig Monitor", "08_live_rig_desktop.png"),
    ("About", "About ToolWearAI", "09_about_desktop.png"),
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _launch_browser(pw: object) -> Browser:
    """Launch installed Chromium or system Microsoft Edge/Chrome cleanly."""
    chromium = pw.chromium  # type: ignore[attr-defined]
    for kwargs in ({"headless": True}, {"channel": "msedge", "headless": True}, {"channel": "chrome", "headless": True}):
        try:
            return chromium.launch(**kwargs)
        except Exception:
            continue
    raise RuntimeError("Could not launch Chromium, Edge, or Chrome via Playwright.")


def _wait_streamlit_idle(page: Page, expected_heading: str | None = None) -> None:
    """Wait until Streamlit finishes running scripts and optional heading is visible."""
    if expected_heading:
        page.get_by_text(expected_heading, exact=False).first.wait_for(state="visible", timeout=25000)
    page.wait_for_timeout(700)
    # Wait for running indicator if present.
    status_loc = page.locator('[data-testid="stStatusWidget"]')
    if status_loc.count() > 0:
        try:
            status_loc.first.wait_for(state="hidden", timeout=20000)
        except Exception:
            pass
    page.wait_for_timeout(400)


def _assert_clean_page(page: Page, label: str, console_errors: list[str], page_errors: list[str]) -> None:
    """Fail immediately on any Streamlit exception, Python traceback, or browser error."""
    exc_count = page.locator('[data-testid="stException"]').count()
    assert exc_count == 0, f"Streamlit stException found on {label}"
    body_text = page.locator("body").inner_text()
    assert "Traceback (most recent call last)" not in body_text, f"Python traceback visible on {label}"
    assert not page_errors, f"Uncaught JS page errors on {label}: {page_errors}"
    assert not console_errors, f"Browser console errors on {label}: {console_errors}"


def test_playwright_nine_pages_desktop_mobile_and_screenshots(tmp_path: Path) -> None:
    """Open all 9 pages at 1440x900 and 390x844, verify sidebar reopen, and save screenshots."""
    screenshots_dir = REPO_ROOT / "docs" / "screenshots"
    screenshots_dir.mkdir(parents=True, exist_ok=True)

    port = _find_free_port()
    st_home = tmp_path / "st_home"
    (st_home / ".streamlit").mkdir(parents=True, exist_ok=True)
    (st_home / ".streamlit" / "credentials.toml").write_text('[general]\nemail = ""\n', encoding="utf-8")

    env = os.environ.copy()
    env["HOME"] = str(st_home)
    env["USERPROFILE"] = str(st_home)

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app/main.py",
            "--server.headless",
            "true",
            "--server.port",
            str(port),
            "--server.address",
            "127.0.0.1",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        health_url = f"http://127.0.0.1:{port}/_stcore/health"
        deadline = time.monotonic() + 30.0
        healthy = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise AssertionError(f"Streamlit exited early ({proc.returncode}):\n{out}")
            try:
                with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                    if resp.status == 200 and resp.read().decode("utf-8").strip() == "ok":
                        healthy = True
                        break
            except (urllib.error.URLError, OSError):
                time.sleep(0.4)
        assert healthy, "Streamlit did not become healthy within 30s."

        console_errors: list[str] = []
        page_errors: list[str] = []

        with sync_playwright() as pw:
            browser = _launch_browser(pw)
            try:
                context = browser.new_context(viewport={"width": 1440, "height": 900})
                page = context.new_page()
                page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
                page.on("pageerror", lambda err: page_errors.append(str(err)))

                page.goto(f"http://127.0.0.1:{port}/", wait_until="domcontentloaded")
                _wait_streamlit_idle(page, "Real-time CNC milling flank wear estimation")

                # 1. Desktop 1440x900 pass across all 9 pages + screenshots
                for page_name, heading, shot_name in PAGES_ORDER:
                    if page_name != "Overview":
                        page.locator('[data-testid="stSidebar"] label').filter(has_text=page_name).first.click()
                    _wait_streamlit_idle(page, heading)
                    _assert_clean_page(page, f"Desktop {page_name}", console_errors, page_errors)
                    page.screenshot(path=str(screenshots_dir / shot_name), full_page=False)

                # 2. Verify desktop sidebar collapse (<<) -> expand button visible -> reopen works
                collapse_btn = page.locator('[data-testid="stSidebarCollapseButton"] button, button[data-testid="stSidebarCollapseButton"]').first
                collapse_btn.wait_for(state="visible", timeout=5000)
                collapse_btn.click()
                page.wait_for_timeout(500)
                expand_btn = page.locator('button[data-testid="stExpandSidebarButton"], [data-testid="stExpandSidebarButton"] button').first
                expand_btn.wait_for(state="visible", timeout=5000)
                assert expand_btn.is_visible()
                expand_btn.click()
                page.wait_for_timeout(500)
                assert page.locator('[data-testid="stSidebar"] label').filter(has_text="Overview").first.is_visible()

                # 3. Mobile 390x844 pass: verify MENU expand button opens sidebar and all 9 pages load cleanly
                page.set_viewport_size({"width": 390, "height": 844})
                page.wait_for_timeout(600)

                expand_mobile = page.locator('button[data-testid="stExpandSidebarButton"], [data-testid="stExpandSidebarButton"] button').first
                expand_mobile.wait_for(state="visible", timeout=5000)
                assert expand_mobile.is_visible()
                page.screenshot(path=str(screenshots_dir / "10_mobile_sidebar_menu.png"), full_page=False)

                for page_name, heading, _ in PAGES_ORDER:
                    if expand_mobile.is_visible():
                        expand_mobile.click()
                        page.wait_for_timeout(350)
                    page.locator('[data-testid="stSidebar"] label').filter(has_text=page_name).first.click()
                    _wait_streamlit_idle(page, heading)
                    _assert_clean_page(page, f"Mobile 390px {page_name}", console_errors, page_errors)

                context.close()
            finally:
                browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
