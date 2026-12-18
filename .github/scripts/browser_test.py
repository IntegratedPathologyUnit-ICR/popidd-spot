"""End-to-end test of the in-browser build of SPOT (web/build.py) in headless Chromium.

    python browser_test.py SITE_DIR SAMPLE_CSV [OUT_DIR]

Serves SITE_DIR on localhost and, as a user would: waits for Pyodide to start SPOT, uploads SAMPLE_CSV, loads it,
checks that every plot on every tab draws (pixels inside the plot frame, not only axes), runs the clustering and
downloads both exports. Needs playwright and its Chromium (`playwright install chromium`). Screenshots and a log go
to OUT_DIR (default: browser-test/). Any Python error in the page fails the test at once.
"""

import csv
import functools
import http.server
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

# Every Bokeh plot on screen: its title, how many data rows its renderers hold, and how many pixels inside its frame
# (the area within the axes) the data renderers paint, found by comparing the frame with them shown and hidden. A
# plot with data but no painted pixels did not draw: under Pyodide that happened with Bokeh's WebGL backend, which
# drew the axes and colour bars but no glyphs.
PLOTS_JS = """async () => {
  const seen = new Set(), plots = [];
  const walk = (v) => {
    if (!v || seen.has(v)) return;
    seen.add(v);
    if (v.frame && typeof v.export === 'function' && v.model?.renderers) plots.push(v);
    try { for (const c of v.children()) walk(c); } catch (e) {}
  };
  (Bokeh.index instanceof Map ? [...Bokeh.index.values()] : Object.values(Bokeh.index)).forEach(walk);
  const shown = plots.filter((v) => v.el.checkVisibility({visibilityProperty: true}));
  const frame = (v) => {
    const {x, y, width, height} = v.frame.bbox;
    return v.export('png', false).canvas.getContext('2d').getImageData(x, y, width, height).data;
  };
  const changed = (a, b) => {
    let n = 0;
    for (let i = 0; i < a.length; i += 4)
      if (a[i] !== b[i] || a[i + 1] !== b[i + 1] || a[i + 2] !== b[i + 2] || a[i + 3] !== b[i + 3]) n++;
    return n;
  };
  const pause = () => new Promise((resolve) => setTimeout(resolve, 1500));
  const data = (v) => v.model.renderers.filter((r) => r.data_source && r.visible);
  const withData = shown.map((v) => frame(v));
  const hidden = shown.map((v) => data(v));
  hidden.flat().forEach((r) => { r.visible = false; });
  await pause();
  const without = shown.map((v) => frame(v));
  hidden.flat().forEach((r) => { r.visible = true; });
  await pause();
  return shown.map((v, i) => ({
    title: v.model.title?.text || '(untitled)',
    rows: hidden[i].reduce((n, r) => n + r.data_source.get_length(), 0),
    painted: changed(withData[i], without[i]),
  }));
}"""

TABS = ["Summary", "QC Metrics", "Pseudo-IF"]  # IF Phenotypes is checked after running the clustering


class PageError(RuntimeError):
    pass


def main() -> None:
    site, sample = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    out = Path(sys.argv[3] if len(sys.argv) > 3 else "browser-test").resolve()
    out.mkdir(parents=True, exist_ok=True)
    with sample.open(newline="") as f:
        n_cells = sum(1 for _ in csv.reader(f)) - 1

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site))
    handler.log_message = lambda *args: None
    server = http.server.ThreadingHTTPServer(("localhost", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    log = (out / "log.txt").open("w", buffering=1)
    t0, errors, failures = time.monotonic(), [], []

    def say(message: str) -> None:
        line = f"[{time.monotonic() - t0:6.1f}s] {message}"
        print(line, flush=True)
        log.write(line + "\n")

    def on_console(message) -> None:
        log.write(f"console.{message.type}: {message.text}\n")
        if message.type == "error" and "Traceback" in message.text:
            say(f"Python error in the page:\n{message.text}")
            errors.append(message.text)

    def on_pageerror(error) -> None:
        say(f"JavaScript error in the page: {error}")
        errors.append(str(error))

    def wait_for(what: str, condition, timeout: float) -> None:
        deadline, next_note = time.monotonic() + timeout, time.monotonic() + 30
        while not condition():
            if errors:
                raise PageError(f"error in the page while waiting for {what}")
            if time.monotonic() > deadline:
                raise TimeoutError(f"gave up waiting for {what} after {timeout:.0f} s")
            if time.monotonic() > next_note:
                say(f"still waiting for {what}")
                next_note += 30
            time.sleep(0.5)
        say(f"ok: {what}")

    def check_plots(where: str) -> None:
        time.sleep(3)  # let Bokeh finish laying out and painting
        page.screenshot(path=out / f"{where.replace(' ', '_')}.png")
        plots = page.evaluate(PLOTS_JS)
        if not plots:
            failures.append(f"{where}: no plots on screen")
        for plot in plots:
            ok = plot["rows"] == 0 or plot["painted"] > 0
            say(f"{'ok' if ok else 'FAIL'}: {where} / {plot['title']}: {plot['rows']} rows, "
                f"{plot['painted']} pixels painted")
            if not ok:
                failures.append(f"{where} / {plot['title']}: has data but draws nothing")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1600, "height": 1000}, accept_downloads=True)
        page.on("console", on_console)
        page.on("pageerror", on_pageerror)
        page.set_default_timeout(60_000)
        try:
            page.goto(f"http://localhost:{server.server_address[1]}/index.html")
            # The page shows a pre-rendered copy under a loading overlay until Pyodide has started SPOT.
            wait_for("SPOT to start in Pyodide",
                     lambda: page.evaluate("() => document.querySelectorAll('.pn-loading').length") == 0, 900)
            page.locator("#sidebar-button, .navbar-toggler").first.click()
            wait_for("the upload prompt", page.get_by_text("Upload a CSV in the sidebar").first.is_visible, 60)

            page.locator("input[type=file]").first.set_input_files(str(sample))
            load = page.get_by_role("button", name="Load selected dataset")
            wait_for("the upload to reach Python", load.is_enabled, 300)
            load.click()
            wait_for("the dataset to load", page.get_by_text("successfully").first.is_visible, 600)
            wait_for(f"the cell count ({n_cells:,})", page.get_by_text(f"{n_cells:,}", exact=True).first.is_visible, 60)

            for tab in TABS:
                page.locator(".bk-tab", has_text=tab).first.click()
                check_plots(tab)
            page.locator(".bk-tab", has_text="IF Phenotypes").first.click()
            page.get_by_role("button", name="Apply Clustering").click()
            wait_for("the clustering", page.get_by_text("Clustering complete").first.is_visible, 600)
            check_plots("IF Phenotypes")

            for button, prefix in [("Export HTML Report", "SPOTqc-report_"), ("Export Data (CSV)", "SPOTqc-data_")]:
                with page.expect_download(timeout=300_000) as download:
                    page.get_by_role("button", name=button).click()
                name = download.value.suggested_filename
                target = out / name
                download.value.save_as(target)
                size = target.stat().st_size
                say(f"{button}: downloaded {name} ({size / 1e6:.1f} MB)")
                if not name.startswith(prefix) or size == 0:
                    failures.append(f"{button}: unexpected download {name} ({size} bytes)")
                if name.endswith(".csv"):
                    with target.open(newline="") as f:
                        reader = csv.reader(f)
                        header, rows = next(reader), sum(1 for _ in reader)
                    if rows != n_cells or "qc_flagged_cell" not in header:
                        failures.append(f"{name}: {rows} rows (expected {n_cells}), qc_flagged_cell column "
                                        f"{'present' if 'qc_flagged_cell' in header else 'missing'}")
            if errors:
                raise PageError("error in the page")
        except Exception as exc:  # report, keep the screenshot, and fail below
            failures.append(f"{type(exc).__name__}: {exc}")
            page.screenshot(path=out / "failure.png")
        finally:
            browser.close()
            server.shutdown()

    if failures:
        say("FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    say("browser test passed")


if __name__ == "__main__":
    main()
