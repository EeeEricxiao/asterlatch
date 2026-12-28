"""Exercise the packaged lab, including real downloads, with external traffic blocked."""

from __future__ import annotations

import argparse
import csv
import json
import re
import tempfile
import threading
from collections import Counter
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from playwright.sync_api import expect, sync_playwright

from survey import sky
from survey.cli_audit import chart, close, require

from . import assets


def files(page, folder, raw):
    loc = page.locator
    loc('[data-tab="files"]').click()
    for k, name in (
        ("0", "input.hdr"),
        ("2", "science.fits"),
        ("ties", "ties.csv"),
        ("sources", "sources.csv"),
        ("summary", "summary.json"),
    ):
        with page.expect_download() as download:
            loc(f'[data-product="{k}"]').click()
        require(download.value.suggested_filename == name, "wrong download name")
        download.value.save_as(folder / name)

    report = json.loads((folder / "summary.json").read_bytes())
    require(report["template"] == 6 and report["method"] == "hybrid", "wrong detector or method")
    require(report["count"] == 202 and len(report["coefficients"]) == 42, "wrong report shape")
    grid = sky.grid(33)
    with fits.open(folder / "science.fits", memmap=False, checksum=True) as hdus:
        hdus.verify("exception")
        image = hdus[0]
        require(image.verify_checksum() == 1 and image.verify_datasum() == 1, "bad FITS checksum")
        require(image.data.astype("<f4").tobytes() == raw, "changed input bits")
        mapping = WCS(image.header, fix=False)
        close(chart(mapping, np.array([[1023.5, 1023.5]])), sky.direction(report["center_deg"]))
        raw_header = (folder / "input.hdr").read_text(encoding="ascii")
        hdr = WCS(fits.Header.fromstring(raw_header, sep="\n"), fix=False)
        close(chart(hdr, grid), chart(mapping, grid))
        for filename, total, prefix in (("ties.csv", 202, "measured_"), ("sources.csv", 8514, "")):
            with (folder / filename).open(encoding="ascii", newline="") as stream:
                rows = list(csv.DictReader(stream))
            require(len(rows) == total, "detection count")
            if prefix:
                require(
                    all(int(r["hip"]) % 5 != 4 for r in rows), "reserved star used for alignment"
                )
            xy = np.array([[r["x"], r["y"]] for r in rows], float)
            skypos = np.array([[r[prefix + "ra_deg"], r[prefix + "dec_deg"]] for r in rows], float)
            close(chart(mapping, xy), sky.direction(skypos))
    loc('[data-tab="solution"]').click()


def layouts(page):
    loc = page.locator
    for lang in ("en", "zh-CN"):
        expect(loc("html")).to_have_attribute("lang", lang)
        for w in (320, 390, 720, 800, 960, 1024, 1280, 1520):
            page.set_viewport_size({"width": w, "height": 900})
            width = page.evaluate("document.documentElement.scrollWidth")
            require(width <= w, f"{lang} layout overflow {width} > {w}")
            if w == 320:
                page.evaluate("document.documentElement.style.fontFamily='Verdana, sans-serif'")
                right = loc("#open").evaluate("el=>el.getBoundingClientRect().right")
                require(right <= w, "file button overflows with a wide system font")
                page.evaluate("document.documentElement.style.removeProperty('font-family')")
        loc("#lang").click()
    page.set_viewport_size({"width": 1440, "height": 945})


def inspect_image(page):
    loc = page.locator
    expect(loc("#target")).to_have_text("HIP 39688")
    loc("#next").click()
    expect(loc("#target")).not_to_have_text("HIP 39688")
    loc("#prev").click()
    loc("#units").click()
    expect(loc("#ra")).to_contain_text("08h")
    loc("#units").click()
    loc("#locate").click()
    loc("#queryType").select_option("hip")
    loc("#first").fill("1")
    submit = loc("#lookupForm button[type=submit]")
    submit.click()
    expect(loc("#queryError")).to_contain_text("No such HIP")
    loc("#first").fill("39688")
    submit.click()
    expect(loc("#zoom")).to_have_text("6.0×")
    loc("#grid").check()
    loc("#arrows").check()
    loc("#ties").uncheck()
    expect(loc("#arrows")).not_to_be_checked()
    loc("#ties").check()
    loc("#locate").click()
    loc("#queryType").select_option("pixel")
    loc("#first").fill("1023.5")
    loc("#second").fill("1023.5")
    submit.click()
    expect(loc("#targetSky")).to_contain_text("121.02905")
    loc("#locate").click()
    loc("#queryType").select_option("sky")
    loc("#second").fill("-91")
    submit.click()
    expect(loc("#queryError")).to_contain_text("Outside")
    loc("#second").fill("-15.96965")
    submit.click()
    expect(loc("#targetSky")).to_contain_text("-15.96965")
    loc("#field").press("Home")
    expect(loc("#zoom")).to_have_text("1.0×")
    loc("#field").press("=")
    expect(loc("#zoom")).to_have_text("1.5×")
    loc("#fit").click()
    loc("#faint").check()
    expect(loc("#faintCount")).to_have_text("8,514")
    loc("#sensorLink").click()
    expect(loc("#scores div")).to_have_count(16)
    loc('[data-count="1"]').click()
    expect(loc("#budgetNumber")).to_have_text("1 / 512")
    loc("#shuffle").click()
    loc('[data-count="512"]').click()
    expect(loc("#scores .top strong")).to_have_text("C2.3")
    loc('[data-tab="solution"]').click()
    for i in [1, 2, 3, 4, 5, 6, 0]:
        loc("#method").select_option(str(i))
        expect(loc("#run")).to_be_enabled()
        expect(loc("#state")).to_have_attribute("data-status", "solved")
        expect(loc("#faint")).not_to_be_checked()
        require(loc("#faint").is_disabled() == (i == 6), "unexpected pooled model support")
    loc("#run").click()
    expect(loc("#run")).to_be_enabled()


def explore(page):
    loc = page.locator
    expect(loc("#matrix button")).to_have_count(208)
    expect(loc("#matrix button.miss")).to_have_count(1)
    loc("#metric").select_option("star")
    loc("#difference").click()
    expect(loc("#headline")).to_contain_text("-0.264")
    loc("#compareMethod").select_option("5")
    expect(loc("#difference")).to_be_disabled()
    loc("#compareMethod").select_option("6")
    expect(loc("#headline")).to_contain_text("181 / 208")
    expect(loc("#matrix button.miss")).to_have_count(27)
    loc("#matrix button").first.focus()
    page.keyboard.press("ArrowRight")
    expect(loc("#cellInfo")).to_contain_text("s0014-1-2")
    loc("#onlyMiss").click()
    expect(loc("#archiveStats")).to_contain_text("174")
    expect(loc("#archiveText")).to_contain_text("88.46″")
    loc("#largest").click()
    expect(loc("#archiveStats")).to_contain_text("101")
    expect(loc("#archiveText")).to_contain_text("482.69″")
    loc("#archive").press("ArrowDown")
    expect(loc("#archiveText")).not_to_contain_text("482.69″")
    loc("#archive").press("Home")
    expect(loc("#archiveText")).to_contain_text("482.69″")
    loc("#atlasFrame").select_option("0")
    expect(loc("#archiveStats")).to_contain_text("did not trigger")


def imports(page, folder, prefix, raw):
    loc = page.locator

    def state(status):
        expect(loc("#state")).to_have_attribute("data-status", status)
        expect(loc("#open")).to_be_enabled()

    loc("#file").set_input_files(prefix)
    state("solved")
    expect(loc("#fileMeta")).to_contain_text("2136 × 2078")
    expect(loc("#fileMeta")).to_contain_text("Verified")
    expect(loc("#ra")).to_have_text("121.029055°")
    loc('[data-tab="files"]').click()
    with page.expect_download() as response:
        loc('[data-product="0"]').click()
    response.value.save_as(folder / "full.hdr")

    def read(name):
        return WCS(fits.Header.fromstring((folder / name).read_text("ascii"), sep="\n"), fix=False)

    grid = sky.grid(33)
    close(chart(read("full.hdr"), grid + [44, 0]), chart(read("input.hdr"), grid))

    loc("#file").set_input_files(folder / "science.fits")
    state("solved")
    expect(loc("#fileMeta")).to_contain_text("2048 × 2048")
    expect(loc("#support")).to_have_text("202 / 202")
    plane = folder / "pixels.f32"
    plane.write_bytes(raw)
    loc("#file").set_input_files(plane)
    state("solved")
    expect(loc("#ra")).to_have_text("121.029055°")
    plane.write_bytes(bytes(len(raw)))
    loc("#file").set_input_files(plane)
    state("failed")
    expect(loc("#context")).to_contain_text("Too few compact stars")
    loc("#lang").click()
    expect(loc("#context")).to_contain_text("紧凑星点过少")
    loc("#lang").click()
    expect(loc("#ra")).to_have_text("—")
    expect(loc("#locate")).to_be_disabled()
    loc('[data-tab="files"]').click()
    expect(loc("[data-product]:disabled")).to_have_count(5)
    broken = bytearray(prefix.read_bytes())
    broken[43000] ^= 1
    bad = folder / "invalid.fits"
    bad.write_bytes(broken)
    loc("#file").set_input_files(bad)
    state("error")
    expect(loc("#loadDetail")).to_contain_text(re.compile("CHECKSUM|DATASUM"))
    expect(loc("#run")).to_be_disabled()
    page.evaluate("""() => {
      const dt=new DataTransfer();
      dt.items.add(new File(["no"], "x".repeat(80)+"<img>.f32"));
      window.dispatchEvent(new DragEvent("dragover",{dataTransfer:dt}));
      window.dispatchEvent(new DragEvent("drop",{dataTransfer:dt}));
    }""")
    expect(loc("#loadDetail")).to_contain_text("16 MiB")
    expect(loc("#fileTitle img")).to_have_count(0)
    expect(loc("#fileTitle")).to_contain_text("<img>")
    page.set_viewport_size({"width": 320, "height": 790})
    require(page.evaluate("document.documentElement.scrollWidth") <= 320, "filename overflow")
    loc("#restore").click()
    state("solved")
    expect(loc("#target")).to_have_text("HIP 39688")


def local_first(browser, url, prefix):
    """Skip, fail, stall and cancel a sample before restoring the real one."""
    context = browser.new_context(
        locale="zh-CN", viewport={"width": 320, "height": 850}, reduced_motion="reduce"
    )
    page = context.new_page()
    own = url + "?lang=zh&sample=0"
    sample = urljoin(url, "science.alz")
    expected = [own, urljoin(url, "plate.wasm"), urljoin(url, "stars.acat")]
    seen, errors, pending = [], [], []

    def guard(route):
        req = route.request
        seen.append(req.url)
        if req.method != "GET" or req.url not in [*expected, sample]:
            errors.append("unexpected traffic " + req.url)
            route.abort()
        elif req.url == sample and seen.count(sample) == 1:
            route.fulfill(status=503, body="try later")
        elif req.url == sample and seen.count(sample) == 2:
            pending.append(route)
        else:
            route.continue_()

    context.route(re.compile(r"^https?://"), guard)
    page.on("pageerror", lambda error: errors.append(str(error)))
    loc = page.locator

    def state(value):
        expect(loc("#state")).to_have_attribute("data-status", value)
        expect(loc("#open")).to_be_enabled()

    try:
        page.goto(own, wait_until="domcontentloaded")
        state("idle")
        expect(loc("#sampleButton")).to_be_visible()
        expect(loc("#phase")).to_contain_text("图像")
        expect(loc("#run")).to_be_disabled()
        require(Counter(seen) == Counter(expected), "unwanted sample download")
        loc("#file").set_input_files(prefix)
        state("solved")
        expect(loc("#support")).to_have_text("202 / 202")
        require(Counter(seen) == Counter(expected), "unexpected file traffic")
        loc("#restore").click()
        state("error")
        expect(loc("#loadDetail")).to_contain_text("503")
        expect(loc("#preview")).to_be_hidden()
        with page.expect_request(sample):
            loc("#sampleButton").click()
        state("waiting")
        expect(loc("#preview")).to_be_visible()
        expect(loc("#phase")).to_contain_text("全分辨率")
        loc("#lang").click()
        expect(loc("#phase")).to_contain_text("Loading full resolution")
        require(len(pending) == 1, "expected stalled sample")
        loc("#file").set_input_files(prefix)
        state("solved")
        expect(loc("#preview")).to_be_hidden()
        pending.pop().abort()
        expect(loc("#fileTitle")).to_have_text(prefix.name)
        expect(loc("#support")).to_have_text("202 / 202")
        loc("#restore").click()
        state("solved")
        expect(loc("#fileTitle")).to_have_text("TESS · Sector 07")
        expect(loc("#support")).to_have_text("202 / 202")
        require(Counter(seen) == Counter(expected + [sample] * 3), seen)
        require(not errors, errors)
    finally:
        context.close()


def check(browser, url, prefix, folder, hosted, preview, *, startup_ms=20000):
    context = browser.new_context(
        locale="en-US",
        viewport={"width": 1440, "height": 945},
        accept_downloads=True,
        reduced_motion="reduce",
    )
    page = context.new_page()
    errors = []
    traffic = []
    permitted = (
        [urljoin(url, k) for k in ("index.html", "plate.wasm", "stars.acat", "science.alz")]
        if hosted
        else []
    )

    def guard(route):
        req = route.request
        traffic.append(req.url)
        if req.method == "GET" and req.url in permitted:
            route.continue_()
        else:
            errors.append(f"unexpected remote request {req.method} {req.url}")
            route.abort()

    context.route(re.compile(r"^https?://"), guard)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.set_default_timeout(15000)
    page.goto(url, wait_until="domcontentloaded")
    try:
        expect(page.locator("#state")).to_have_attribute(
            "data-status", "solved", timeout=startup_ms
        )
        expect(page.locator("#support")).to_have_text("202 / 202")
        expect(page.locator("#ra")).to_have_text("121.029055°")
        if preview:
            page.screenshot(path=preview, animations="disabled")
        raw = assets.unpack(assets.get(prefix))
        layouts(page)
        inspect_image(page)
        files(page, folder, raw)
        imports(page, folder, prefix, raw)
        explore(page)
        require(not errors, errors)
        require(Counter(permitted) == Counter(traffic), traffic)
    except Exception:
        print("Console", errors, "network", traffic, flush=True)
        for item in ("state", "loadDetail", "notice", "context"):
            print(item, page.locator("#" + item).text_content(timeout=1200), flush=True)
        raise
    finally:
        context.close()


@contextmanager
def sites(html, local_site):
    jobs = [(False, html.resolve(strict=True).as_uri())]
    if not local_site:
        yield jobs
        return
    paths = {
        "/index.html": "text/html; charset=utf-8",
        "/plate.wasm": "application/wasm",
        "/stars.acat": "application/octet-stream",
        "/science.alz": "application/octet-stream",
    }
    payload = {k: (html.parent / "site" / k[1:]).read_bytes() for k in paths}

    class Static(BaseHTTPRequestHandler):
        def do_GET(self):
            key = self.path.partition("?")[0]
            if key not in paths:
                self.send_error(404)
                return
            raw = payload[key]
            self.send_response(200)
            self.send_header("Content-Type", paths[key])
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Static) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            port = server.server_address[1]
            jobs.append((True, f"http://127.0.0.1:{port}/index.html"))
            yield jobs
        finally:
            server.shutdown()
            worker.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path, help="built offline AsterLatch.html")
    parser.add_argument("prefix", type=Path, help="original pinned s0007-2-3.fits-prefix")
    parser.add_argument(
        "--engine", choices=("chromium", "chrome", "firefox", "webkit"), action="append"
    )
    parser.add_argument(
        "--local-site",
        action="store_true",
        help="also test the split assets from a loopback server",
    )
    parser.add_argument("--preview", type=Path, help="save the first local viewport")
    args = parser.parse_args()
    expect.set_options(timeout=12000)
    with sync_playwright() as pw, sites(args.html, args.local_site) as jobs:
        for name in args.engine or ["chromium", "firefox", "webkit"]:
            options = {"headless": True}
            if name in ("chrome", "chromium"):
                options["args"] = ["--disable-background-networking", "--disable-gpu"]
            if name == "chrome":
                options["channel"] = "chrome"
            engine = getattr(pw, "chromium" if name == "chrome" else name)
            browser = engine.launch(**options)
            try:
                for hosted, url in jobs:
                    print(name, browser.version, "site" if hosted else "offline", flush=True)
                    with tempfile.TemporaryDirectory() as folder:
                        check(browser, url, args.prefix, Path(folder), hosted, args.preview)
                    print(
                        "Passed layout, solving, FITS, download, rejection and atlas checks",
                        flush=True,
                    )
                    args.preview = None
                    if hosted:
                        local_first(browser, url, args.prefix)
                        print("Passed sample bypass, outage, cancellation and retry checks")
            finally:
                browser.close()


if __name__ == "__main__":
    main()
