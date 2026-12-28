"use strict";
(() => {
  const by = (id) => document.getElementById(id);
  const all = (sel) => [...document.querySelectorAll(sel)];
  const put = (id, value) => {
    by(id).textContent = value;
  };
  const raw = new Map(all("[data-zh]").map((el) => [el, el.textContent]));
  const initial = new URLSearchParams(location.search).get("lang");
  let zh = initial
    ? initial === "zh"
    : navigator.language.toLowerCase().startsWith("zh");
  const t = (en, cn) => (zh ? cn : en);
  const num = (x) => x.toLocaleString(zh ? "zh-CN" : "en-US");
  const pad = (x) => String(x).padStart(2, "0");
  const fieldTest = FieldTest(t);
  let busy = true,
    ready = false,
    serial = 0,
    time = 0,
    tab = "solution",
    sexagesimal = false;
  let local = false,
    info = null,
    result = null,
    transfer = null,
    pendingFile = null,
    loaded = false,
    selection = null;
  let filespec = "",
    frameID = 0,
    probes = null,
    budget = 16,
    status = "waiting",
    message = "",
    prefix = 0;
  let noticeTimer = 0;
  const wait = new Map();
  const workerURL = URL.createObjectURL(
    new Blob([by("worker").textContent], { type: "text/javascript" }),
  );
  const thread = new Worker(workerURL);
  URL.revokeObjectURL(workerURL);
  thread.onmessage = ({ data }) => {
    const cb = wait.get(data.id);
    if (!cb) return;
    wait.delete(data.id);
    if (data.error) cb.reject(Error(data.error));
    else cb.resolve(data);
  };
  thread.onerror = () => {
    for (const cb of wait.values()) cb.reject(Error("worker"));
    wait.clear();
    ready = false;
    info = result = probes = null;
    clearSources();
    view.load(null);
    inspect(null);
    status = "error";
    message = t("Reload to restart the engine.", "请刷新页面重启求解引擎。");
    overlay(true, t("Worker stopped", "计算模块已停止"), message, false);
    sync();
    toast(t("Reload to restart the engine.", "请刷新页面重启求解引擎。"));
  };
  function call(type, data = {}, transfer = []) {
    const id = ++serial;
    return new Promise((resolve, reject) => {
      wait.set(id, { resolve, reject });
      try {
        thread.postMessage({ id, type, ...data }, transfer);
      } catch (e) {
        wait.delete(id);
        reject(e);
      }
    });
  }
  const view = new StarView(by("field"), pick, cursor);
  view.onDraw = (z) => put("zoom", z.toFixed(1) + "×");

  function toast(text) {
    clearTimeout(noticeTimer);
    by("notice").hidden = false;
    put("notice", text);
    noticeTimer = setTimeout(() => (by("notice").hidden = true), 5300);
  }
  function sex(v, hours) {
    const sign = hours ? "" : v < 0 ? "−" : "+";
    let q = Math.round((Math.abs(v) / (hours ? 15 : 1)) * 360000);
    if (hours) q %= 24 * 360000;
    const a = Math.floor(q / 360000),
      b = Math.floor(q / 6000) % 60,
      c = ((q % 6000) / 100).toFixed(2);
    return (
      sign +
      pad(a) +
      (hours ? "h " : "° ") +
      pad(b) +
      (hours ? "m " : "′ ") +
      c.padStart(5, "0") +
      (hours ? "s" : "″")
    );
  }
  function direction(pair) {
    return pair[0].toFixed(5) + "°, " + pair[1].toFixed(5) + "°";
  }
  function camera(i) {
    return i >= 16
      ? t("Pooled optics", "共用光学模型")
      : t("CAM ", "相机 ") +
          pad(1 + Math.floor(i / 4)) +
          "   ·   CCD " +
          pad(1 + (i % 4));
  }
  function cursor(point) {
    const p = point || (view.selection && [view.selection.x, view.selection.y]);
    put(
      "cursorPos",
      p ? "X " + p[0].toFixed(1) + "   Y " + p[1].toFixed(1) : "X —  Y —",
    );
    if (p && view.map) {
      const [a, b] = view.map.world(...p);
      put("cursorSky", "α " + a.toFixed(5) + "°   δ " + b.toFixed(5) + "°");
    } else put("cursorSky", "α —  δ —");
  }
  function plotStamp(x, y) {
    const c = by("stamp"),
      g = c.getContext("2d");
    const ax = Math.round(x),
      ay = Math.round(y);
    let max = -Infinity,
      min = Infinity;
    const patch = [];
    for (let j = 4; j >= -4; j--)
      for (let i = -4; i <= 4; i++) {
        const u = ax + i,
          v = ay + j;
        const a =
          u < 0 || v < 0 || u > 2047 || v > 2047
            ? null
            : view.pixels[v * 2048 + u];
        if (a != null) {
          max = Math.max(max, a);
          min = Math.min(min, a);
        }
        patch.push(a);
      }
    g.fillStyle = "#08131d";
    g.fillRect(0, 0, c.width, c.height);
    patch.forEach((value, i) => {
      if (value == null) return;
      const z = Math.sqrt(Math.max(0, (value - min) / Math.max(1, max - min)));
      g.fillStyle =
        "rgb(" +
        (15 + 231 * z ** 1.8) +
        "," +
        (32 + 211 * z) +
        "," +
        (48 + 181 * z) +
        ")";
      g.fillRect(2 + (i % 9) * 12, 2 + Math.floor(i / 9) * 12, 11, 11);
    });
    g.strokeStyle = "#ffae5b";
    g.lineWidth = 1.65;
    g.beginPath();
    g.arc(55.5 + (x - ax) * 12, 55.5 - (y - ay) * 12, 5.2, 0, Math.PI * 2);
    g.stroke();
  }
  function pointOf(sel) {
    const { i, kind } = sel;
    if (kind === "tie") {
      const k = i * 13,
        d = result.ties;
      return {
        x: d[k + 1],
        y: d[k + 2],
        label: "HIP " + d[k],
        metric: t("Residual ", "角残差 ") + d[k + 10].toFixed(3) + "″",
      };
    }
    if (kind === "faint") {
      const k = i * 9,
        d = view.faint;
      return {
        x: d[k],
        y: d[k + 1],
        label: t("Faint #", "暗星 #") + (i + 1),
        metric: t("Model scale ", "模型尺度 ") + d[k + 8].toFixed(4) + " px",
      };
    }
    return {
      x: sel.x,
      y: sel.y,
      label: t("Pixel", "像素"),
      metric:
        num(
          Math.round(view.pixels[Math.round(sel.y) * 2048 + Math.round(sel.x)]),
        ) + " e⁻/s",
    };
  }
  function inspect(sel) {
    selection = sel;
    if (!sel || !view.frame) {
      view.selection = null;
      by("stamp").getContext("2d").clearRect(0, 0, 111, 111);
      for (const k of ["target", "targetSky", "targetMetric"]) put(k, "—");
    } else {
      const q = pointOf(sel);
      view.selection = q;
      put("target", q.label);
      put(
        "targetSky",
        view.map
          ? direction(view.map.world(q.x, q.y))
          : "X " + q.x.toFixed(1) + " · Y " + q.y.toFixed(1),
      );
      put("targetMetric", q.metric);
      plotStamp(q.x, q.y);
    }
    by("inspectZoom").disabled = !view.selection;
    by("prev").disabled = by("next").disabled = !result?.ok;
    view.schedule();
    cursor(null);
  }
  function pick(x, y, r) {
    let choice = { kind: "pixel", x, y },
      best = r;
    function scan(values, stride, first, kind) {
      for (let i = 0; i < values.length; i += stride) {
        const d = Math.hypot(x - values[i + first], y - values[i + first + 1]);
        if (d < best) {
          best = d;
          choice = { kind, i: i / stride };
        }
      }
    }
    if (result?.ok && view.options.ties) scan(result.ties, 13, 1, "tie");
    if (view.options.faint && view.faint) scan(view.faint, 9, 0, "faint");
    inspect(choice);
    if (tab !== "solution") changeTab("solution");
  }
  function autoSelect() {
    if (!result?.ok) {
      inspect(null);
      return;
    }
    let best = Infinity,
      k = 0;
    const d = result.ties;
    for (let j = 0; j < d.length; j += 13) {
      if (!d[j + 12]) continue;
      const dist = Math.hypot(d[j + 1] - 910, d[j + 2] - 1190);
      if (dist < best) {
        k = j / 13;
        best = dist;
      }
    }
    inspect({ kind: "tie", i: k });
  }
  function step(dir) {
    if (!result?.ok) return;
    const kind = selection?.kind === "faint" ? "faint" : "tie";
    const length = kind === "faint" ? view.faint.length / 9 : result.count;
    const from = selection?.kind === kind ? selection.i : 0;
    inspect({ kind, i: (from + dir + length) % length });
    if (view.zoom > 1)
      view.focus([view.selection.x, view.selection.y], view.zoom);
  }
  function histogram() {
    const box = by("hist");
    box.replaceChildren();
    if (!result?.ok) return;
    const a = [];
    for (let i = 10; i < result.ties.length; i += 13) a.push(result.ties[i]);
    const counts = Array(25).fill(0);
    for (const x of a) counts[Math.min(24, Math.floor(x * 2))]++;
    const max = Math.max(...counts);
    counts.forEach((n, i) => {
      const b = document.createElement("i");
      b.style.height = n ? Math.max(6, (100 * n) / max) + "%" : "1px";
      b.title = (i === 24 ? "≥12" : i / 2 + "–" + (i + 1) / 2) + "″ · " + n;
      box.append(b);
    });
    a.sort((x, y) => x - y);
    put(
      "residual",
      (
        (a[Math.floor((a.length - 1) / 2)] + a[Math.floor(a.length / 2)]) /
        2
      ).toFixed(2) + "″",
    );
  }

  function controls() {
    const ok = result?.ok;
    by("open").disabled = !ready || (busy && !transfer);
    by("sampleButton").hidden =
      busy || !ready || local || (status !== "idle" && status !== "error");
    by("restore").disabled = !ready || busy;
    by("run").disabled = by("method").disabled = !info || !ready || busy;
    by("locate").disabled = busy || !ok;
    by("copy").disabled = by("units").disabled = !ok;
    by("faint").disabled = !ok || result.template >= 16 || busy;
    by("ties").disabled = by("arrows").disabled = by("grid").disabled = !ok;
    by("gain").disabled = !info;
    by("shuffle").disabled = by("budget").disabled = busy || !probes?.length;
    all("[data-count]").forEach((b) => (b.disabled = by("budget").disabled));
    all("[data-product]").forEach(
      (b) =>
        (b.disabled =
          !ok ||
          busy ||
          (b.dataset.product === "sources" && result.template >= 16)),
    );
    by("restore").hidden = !local;
    by("demo").hidden = local || status === "idle";
    by("solutionInfo").hidden = !ok;
  }
  function coords() {
    put("units", sexagesimal ? t("Degrees", "角度") : "hms");
    if (!result?.ok) {
      for (const k of [
        "ra",
        "dec",
        "support",
        "sensor",
        "coverage",
        "residual",
      ])
        put(k, "—");
      by("hist").replaceChildren();
      return;
    }
    const [a, b] = result.center;
    put("ra", sexagesimal ? sex(a, true) : a.toFixed(6) + "°");
    put(
      "dec",
      sexagesimal ? sex(b, false) : (b >= 0 ? "+" : "") + b.toFixed(6) + "°",
    );
    put("sensor", camera(result.template));
    put("support", result.inliers + " / " + result.count);
    put("coverage", result.cells + "/16 " + t("cells", "分区"));
  }
  function sync() {
    controls();
    coords();
    const ok = result?.ok;
    put(
      "fileTitle",
      local
        ? filespec
        : status === "idle"
          ? t("Local file", "本地图像")
          : t("TESS · Sector 07", "TESS · 第 07 扇区"),
    );
    put(
      "fileMeta",
      info
        ? (info.full ? "2136 × 2078" : "2048 × 2048") +
            " · " +
            (info.checked ? t("Verified", "校验通过") : t("Float32", "浮点图"))
        : "",
    );
    const labels = {
      idle: t("Ready", "准备就绪"),
      waiting: t("Waiting for pixels", "等待读取像素"),
      solving: t("Solving…", "求解中…"),
      solved: t("Plate solved", "已解算"),
      failed: t("No solution", "未解算"),
      error: t("File unavailable", "无法读取"),
    };
    put("state", labels[status]);
    put("time", result ? time.toFixed(1) + " ms" : "");
    by("state").dataset.status = status;
    by("dot").classList.toggle("on", !!ok);
    by("angle").hidden = !view.options.arrows || !ok;
    put(
      "angle",
      t("Vector scale 80 screen px / px", "向量比例 80 屏幕像素 / 像素"),
    );
    put(
      "screenTag",
      local || status === "idle"
        ? t("LOCAL FILE", "本地文件")
        : t("TESS / 07", "TESS / 07"),
    );
    if (ok) {
      put(
        "context",
        num(result.stars) +
          t(" stars   ·   ", " 颗星   ·   ") +
          num(result.pairs) +
          t(
            " indexed pairs   ·   Click a point to inspect",
            " 对星间距索引   ·   点选查看像素",
          ),
      );
    } else
      put(
        "context",
        message || t("Pixels stay on your device.", "观测像素只在本机处理。"),
      );
  }
  function language() {
    document.documentElement.lang = zh ? "zh-CN" : "en";
    for (const [el, en] of raw) el.textContent = zh ? el.dataset.zh : en;
    put("lang", zh ? "EN" : "中文");
    by("lang").lang = zh ? "en" : "zh-CN";
    for (const [s, en, cn] of [
      ["field", "TESS image", "TESS 星图"],
      ["minus", "Zoom out", "缩小"],
      ["fit", "Fit field", "复位"],
      ["plus", "Zoom in", "放大"],
      ["copy", "Copy center", "复制中心坐标"],
      ["prev", "Previous peak", "上一颗"],
      ["next", "Next peak", "下一颗"],
      ["method", "Plate solver", "求解方法"],
      ["hist", "Tie residuals", "配准残差分布"],
      ["stamp", "Local patch", "局部星点"],
      ["matrix", "Northern fields", "北天观测"],
      ["dismiss", "Close", "关闭"],
      ["queryType", "Coordinate system", "坐标类型"],
    ]) {
      by(s).setAttribute("aria-label", t(en, cn));
    }
    if (status === "idle") localPrompt();
    if (transfer)
      put("phase", t("Loading full resolution", "正在下载全分辨率图像"));
    if (status === "failed") message = failureText();
    if (status === "error")
      put(
        "phase",
        ready
          ? t("Could not load this image", "图像无法打开")
          : t("Engine could not start", "求解引擎无法启动"),
      );
    if (view.faint) put("faintCount", num(view.faint.length / 9));
    sync();
    inspect(selection);
    if (probes) showBudget();
    fieldTest();
  }

  function shuffle() {
    const order = Array.from({ length: probes.length / 20 }, (_, i) => i);
    for (let i = order.length - 1; i > 0; i--) {
      const k = Math.floor(Math.random() * (i + 1));
      [order[i], order[k]] = [order[k], order[i]];
    }
    view.order = order;
    showBudget();
  }
  function showBudget() {
    const container = by("scores");
    container.replaceChildren();
    const n = probes.length / 20;
    by("budget").max = Math.max(1, n);
    budget = Math.max(0, Math.min(budget, n));
    by("budget").value = budget;
    put("budgetNumber", budget + " / " + n);
    view.showProbes = budget;
    view.schedule();
    controls();
    all("[data-count]").forEach((b) =>
      b.setAttribute("aria-pressed", String(+b.dataset.count === budget)),
    );
    if (!budget) {
      put("best", t("No probes", "未检出探测星点"));
      put("margin", "");
      return;
    }
    const logits = Array(16).fill(0);
    for (let i = 0; i < budget; i++)
      for (let j = 0; j < 16; j++)
        logits[j] += probes[view.order[i] * 20 + 4 + j];
    const rank = Array.from(logits.keys()).sort(
      (a, b) => logits[b] - logits[a],
    );
    const hi = logits[rank[0]],
      lo = logits[rank[15]];
    for (let j = 0; j < 16; j++) {
      const cell = document.createElement("div");
      const q = (logits[j] - lo) / Math.max(hi - lo, 1e-8);
      cell.style.setProperty("--strength", String(0.055 + 0.6 * q ** 2));
      cell.className = j === rank[0] ? "top" : "";
      const h = document.createElement("strong");
      h.textContent = "C" + (1 + Math.floor(j / 4)) + "." + ((j % 4) + 1);
      const v = document.createElement("span");
      v.textContent = (logits[j] / budget).toFixed(2);
      cell.append(h, v);
      container.append(cell);
    }
    put("best", camera(rank[0]));
    put(
      "margin",
      t("TOP TWO MARGIN   ", "前两名分差   ") +
        ((hi - logits[rank[1]]) / budget).toFixed(3),
    );
  }
  async function loadBudget() {
    const token = frameID;
    if (probes === null && info) {
      const answer = await call("probes");
      if (frameID !== token) return;
      probes = view.points = answer.values;
      budget = 16;
      shuffle();
    }
  }
  function changeTab(k) {
    tab = k;
    for (const b of all("[data-tab]")) {
      const on = b.dataset.tab === k;
      by(b.dataset.tab).hidden = !on;
      b.setAttribute("aria-pressed", String(on));
    }
    view.options.probes = k === "probes";
    if (k === "probes") loadBudget().catch((error) => toast(error.message));
    view.schedule();
  }
  function clearSources() {
    view.faint = null;
    view.options.faint = false;
    by("faint").checked = false;
    put("faintCount", "");
  }
  async function sourceList() {
    if (view.faint) return view.faint;
    const response = await call("sources");
    view.faint = response.values;
    put("faintCount", num(view.faint.length / 9));
    view.schedule();
    return view.faint;
  }

  function localPrompt() {
    overlay(
      true,
      t("Open a calibrated TESS image", "请打开校准后的 TESS 图像"),
      t("Drop a FITS or .f32 file here.", "也可以在此拖放 FITS 或 .f32 文件。"),
      false,
    );
  }
  function preview() {
    const canvas = by("preview");
    const values = atob(canvas.dataset.pixels);
    if (values.length !== 256 * 256) return;
    const ctx = canvas.getContext("2d");
    const image = ctx.createImageData(256, 256);
    for (let i = 0; i < values.length; i++) {
      const v = values.charCodeAt(i);
      image.data[i * 4] = 6 + v;
      image.data[i * 4 + 1] = 13 + v * 1.04;
      image.data[i * 4 + 2] = 23 + v * 1.08;
      image.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
    canvas.hidden = false;
  }
  function overlay(visible, heading = "", detail = "", loading = true) {
    by("preview").hidden = true;
    by("loader").hidden = !visible;
    put("phase", heading);
    put("loadDetail", detail);
    by("progress").hidden = !loading;
    if (loading) by("progress").removeAttribute("value");
  }
  function failureText() {
    const msgs = [
      "",
      t("Invalid plane", "无效图像"),
      t("Too few compact stars", "紧凑星点过少"),
      t("Insufficient detector probes", "探测器样本不足"),
      t("No consistent orientation", "未找到一致指向"),
      t("Insufficient field support", "匹配点分布不足"),
    ];
    return msgs[result.failure] || t("No solution", "未解算");
  }
  async function solve() {
    if (!info) return;
    overlay(false);
    status = "solving";
    result = null;
    message = "";
    clearSources();
    view.solve(null);
    inspect(null);
    sync();
    const task = await call("solve", { method: +by("method").value });
    result = task.report;
    time = task.ms;
    if (result.ok) {
      view.solve(result);
      status = "solved";
      histogram();
      autoSelect();
    } else {
      status = "failed";
      message = failureText();
      toast(message);
    }
    sync();
  }
  async function run(fn) {
    if (busy) return;
    busy = true;
    controls();
    try {
      await fn();
    } catch (e) {
      if (!result?.ok) {
        status = "error";
        message = e.message;
        overlay(true, t("Unable to solve", "未能求解"), message, false);
      }
      toast(e.message);
    } finally {
      busy = false;
      sync();
    }
  }
  async function open(file) {
    by("notice").hidden = true;
    if (by("lookup").open) by("lookup").close();
    frameID++;
    info = null;
    result = null;
    message = "";
    status = "waiting";
    probes = null;
    by("scores").replaceChildren();
    put("best", "");
    put("margin", "");
    put("budgetNumber", "—");
    clearSources();
    view.load(null);
    inspect(null);
    local = !!file;
    filespec = file ? file.name : "";
    by("gain").value = 100;
    by("method").value = "0";
    changeTab("solution");
    sync();
    overlay(true, t("Reading science pixels", "正在读取科学像素"));
    try {
      let data;
      if (file) {
        const raw = file.name.toLowerCase().endsWith(".f32");
        if (raw && file.size !== 16777216)
          throw Error(
            t("Expected a 16 MiB science plane.", "需要 16 MiB 的裁切图像。"),
          );
        const input = await file.slice(0, prefix).arrayBuffer();
        data = await call("file", { input, raw }, [input]);
      } else {
        if (!loaded) {
          let example;
          transfer = new AbortController();
          try {
            if (!by("asset-example").textContent.length) {
              preview();
              put(
                "loadDetail",
                "0.0 / " +
                  (+by("asset-example").dataset.size / 1e6).toFixed(1) +
                  " MB",
              );
              put(
                "phase",
                t("Loading full resolution", "正在下载全分辨率图像"),
              );
            }
            controls();
            example = await asset("example", transfer.signal);
          } catch (e) {
            if (!pendingFile) throw e;
          } finally {
            transfer = null;
            controls();
          }
          // Only one open operation owns the worker, even if the user changes
          // files while a fetch, body read or digest is still in flight.
          if (pendingFile) {
            const next = pendingFile;
            pendingFile = null;
            return open(next);
          }
          data = await call("sample", { example }, [example]);
          loaded = true;
        } else data = await call("sample");
      }
      view.load(data.pixels);
      info = { checked: data.checked, full: data.full };
      overlay(false);
      await solve();
      if (tab === "probes") await loadBudget();
    } catch (e) {
      const brief = t(
        "Expected an uncompressed TESS FFI or trimmed image.",
        "请使用未压缩的 TESS 全帧或裁切图像。",
      );
      message = e.message === "input_size" ? brief : e.message;
      info = null;
      result = null;
      status = "error";
      view.load(null);
      overlay(
        true,
        t("Could not load this image", "图像无法打开"),
        message,
        false,
      );
      sync();
    }
  }
  function save(data, type, name) {
    const url = URL.createObjectURL(new Blob([data], { type }));
    const link = document.createElement("a");
    link.href = url;
    link.download = name;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }
  async function download(kind) {
    if (!result?.ok) return;
    if (kind === "summary") {
      const { axes, coeff, initial, ties, logits, ...report } = result;
      report.method = [
        "hybrid",
        "neural",
        "fixed",
        "log",
        "moment",
        "geometric",
        "pooled",
      ][result.method];
      report.center_deg = report.center;
      delete report.center;
      report.image = info;
      report.coefficients = Array.from(coeff);
      report.axes = Array.from(axes);
      report.logits = report.margin < 0 ? null : Array.from(logits);
      return save(
        JSON.stringify(report, null, 2) + "\n",
        "application/json",
        "summary.json",
      );
    }
    if (kind === "ties") {
      const rows = [
        "hip,x,y,measured_ra_deg,measured_dec_deg,weight,residual_nominal_px,inlier",
      ];
      const d = result.ties;
      for (let i = 0; i < d.length; i += 13)
        rows.push([0, 1, 2, 5, 6, 11, 9, 12].map((j) => d[i + j]).join(","));
      return save(rows.join("\n") + "\n", "text/csv", "ties.csv");
    }
    if (kind === "sources") {
      const d = await sourceList();
      const rows = [
        "x,y,ra_deg,dec_deg,peak_e_s,aperture_e_s,background_e_s,edge_ratio,model_scale_px",
      ];
      for (let i = 0; i < d.length; i += 9)
        rows.push(d.subarray(i, i + 9).join(","));
      return save(rows.join("\n") + "\n", "text/csv", "sources.csv");
    }
    const data = await call("download", { kind: +kind });
    save(
      data.values,
      kind === "2" ? "application/fits" : "text/plain",
      kind === "2" ? "science.fits" : "input.hdr",
    );
  }

  by("run").onclick = () => run(solve);
  by("method").onchange = () => run(solve);
  by("sensorLink").onclick = () => changeTab("probes");
  by("budget").oninput = (e) => {
    budget = +e.target.value;
    showBudget();
  };
  by("shuffle").onclick = shuffle;
  for (const b of all("[data-tab]")) b.onclick = () => changeTab(b.dataset.tab);
  for (const b of all("[data-count]"))
    b.onclick = () => {
      budget = +b.dataset.count;
      showBudget();
    };
  for (const b of all("[data-product]"))
    b.onclick = () => run(() => download(b.dataset.product));
  by("gain").oninput = (e) => view.stretch(+e.target.value / 100);
  by("fit").onclick = () => view.fit();
  by("plus").onclick = () => view.magnify(1.7);
  by("minus").onclick = () => view.magnify(1 / 1.7);
  by("prev").onclick = () => step(-1);
  by("next").onclick = () => step(1);
  by("inspectZoom").onclick = () => {
    if (view.selection)
      view.focus([view.selection.x, view.selection.y], Math.max(20, view.zoom));
  };
  by("units").onclick = () => {
    sexagesimal = !sexagesimal;
    coords();
  };
  by("copy").onclick = async () => {
    if (!result?.ok) return;
    const text = result.center.map((x) => x.toFixed(9)).join(", ");
    try {
      await navigator.clipboard.writeText(text);
      toast(t("Center copied", "已复制视场中心"));
    } catch {
      toast(text);
    }
  };
  for (const key of ["ties", "grid", "arrows", "faint"])
    by(key).onchange = () => {
      for (const k of ["ties", "grid", "arrows", "faint"])
        view.options[k] = by(k).checked;
      if (key === "arrows" && view.options.arrows)
        view.options.ties = by("ties").checked = true;
      if (!view.options.ties)
        view.options.arrows = by("arrows").checked = false;
      if (key === "faint" && view.options.faint && !view.faint)
        run(async () => {
          try {
            await sourceList();
          } catch (e) {
            clearSources();
            throw e;
          }
        });
      if (!view.options.faint && selection?.kind === "faint") autoSelect();
      sync();
      view.schedule();
    };
  function chooseFile(file) {
    if (!file || !ready) return;
    if (transfer) {
      pendingFile = file;
      transfer.abort();
    } else run(() => open(file));
  }
  by("sampleButton").onclick = () => run(() => open(null));
  by("open").onclick = () => by("file").click();
  by("file").onchange = (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    chooseFile(file);
  };
  by("restore").onclick = () => run(() => open(null));
  window.addEventListener("dragover", (e) => {
    e.preventDefault();
    if ((!busy || transfer) && ready) by("fileDrop").hidden = false;
  });
  window.addEventListener("dragleave", (e) => {
    if (!e.relatedTarget) by("fileDrop").hidden = true;
  });
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    by("fileDrop").hidden = true;
    chooseFile(e.dataTransfer.files[0]);
  });
  by("lang").onclick = () => {
    zh = !zh;
    const url = new URL(location.href);
    url.searchParams.set("lang", zh ? "zh" : "en");
    try {
      history.replaceState(null, "", url);
    } catch {}
    language();
  };
  function queryFields() {
    const active = by("queryType").value;
    const p = view.selection || { x: 1023.5, y: 1023.5 };
    const pos = view.map.world(p.x, p.y);
    const hip =
      selection?.kind === "tie"
        ? result.ties[selection.i * 13]
        : result.ties[0];
    const fields = {
      sky: [
        "α",
        "δ",
        pos[0].toFixed(9),
        pos[1].toFixed(9),
        t(
          "Decimal degrees in ICRS. Use 0 ≤ α < 360 and −90 ≤ δ ≤ 90.",
          "输入 ICRS 十进制度数。范围为 0 ≤ α < 360，−90 ≤ δ ≤ 90。",
        ),
      ],
      pixel: [
        "X",
        "Y",
        p.x.toFixed(5),
        p.y.toFixed(5),
        t(
          "0 to 2047 in each direction, including fractional positions.",
          "每个方向均从 0 到 2047，可输入小数。",
        ),
      ],
      hip: [
        "HIP",
        "",
        hip,
        "",
        t(
          "Search the current list of registration ties.",
          "在本次配准星列表内搜索。",
        ),
      ],
    };
    const [a, b, x, y, s] = fields[active];
    put("labelFirst", a);
    put("labelSecond", b);
    put("queryHint", s);
    put("queryError", "");
    by("first").value = x;
    by("second").value = y;
    by("secondBox").hidden = by("second").disabled = active === "hip";
  }
  by("queryType").onchange = queryFields;
  by("locate").onclick = () => {
    if (!view.map) return;
    queryFields();
    by("lookup").showModal();
    by("first").select();
  };
  by("dismiss").onclick = () => by("lookup").close();
  by("lookupForm").onsubmit = (e) => {
    e.preventDefault();
    if (!view.map) return;
    const a = by("first").valueAsNumber,
      b = by("second").valueAsNumber;
    const mode = by("queryType").value;
    if (mode === "hip") {
      let i = 0;
      while (i < result.count && result.ties[i * 13] !== a) i++;
      if (i === result.count) {
        put(
          "queryError",
          t("No such HIP number in this fit.", "配准表中没有该 HIP 编号。"),
        );
        return;
      }
      inspect({ kind: "tie", i });
    } else {
      const p =
        mode === "pixel"
          ? [a, b]
          : a >= 0 && a < 360 && Math.abs(b) <= 90
            ? view.map.pixel(a, b)
            : null;
      if (
        !p ||
        p.some((x) => !Number.isFinite(x) || x < -1e-6 || x > 2047.000001)
      ) {
        put(
          "queryError",
          t(
            "Outside this image or invalid coordinates.",
            "输入无效，或超出这张图的范围。",
          ),
        );
        return;
      }
      const [x, y] = p.map((v) => Math.max(0, Math.min(2047, v)));
      inspect({ kind: "pixel", x, y });
    }
    view.focus([view.selection.x, view.selection.y], Math.max(6, view.zoom));
    changeTab("solution");
    by("lookup").close();
  };
  function nav() {
    const here = location.hash || "#top";
    all("nav a").forEach((a) => {
      if (a.hash === here) a.setAttribute("aria-current", "location");
      else a.removeAttribute("aria-current");
    });
  }
  window.addEventListener("hashchange", nav);
  nav();

  async function asset(name, signal) {
    const el = by("asset-" + name),
      size = +el.dataset.size;
    let buf;
    if (el.textContent.length) {
      const s = atob(el.textContent);
      if (s.length !== size) throw Error("asset_size");
      const arr = new Uint8Array(size);
      for (let i = 0; i < s.length; i++) arr[i] = s.charCodeAt(i);
      buf = arr.buffer;
    } else {
      const res = await fetch(el.dataset.file, {
        signal,
        credentials: "omit",
        referrerPolicy: "no-referrer",
      });
      if (!res.ok) throw Error(name + " HTTP " + res.status);
      if (!res.body) buf = await res.arrayBuffer();
      else {
        const r = res.body.getReader(),
          a = new Uint8Array(size);
        let offset = 0;
        for (;;) {
          const { done, value } = await r.read();
          if (done) break;
          a.set(value, offset);
          offset += value.length;
          if (name === "example") {
            by("progress").max = size;
            by("progress").value = offset;
            put(
              "loadDetail",
              (offset / 1e6).toFixed(1) +
                " / " +
                (size / 1e6).toFixed(1) +
                " MB",
            );
          }
        }
        if (offset !== size) throw Error("incomplete " + name);
        buf = a.buffer;
      }
    }
    if (buf.byteLength !== size) throw Error("wrong " + name + " length");
    if (globalThis.crypto?.subtle) {
      const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", buf));
      if (
        Array.from(digest, (k) => k.toString(16).padStart(2, "0")).join("") !==
        el.dataset.digest
      )
        throw Error(name + " checksum");
    }
    return buf;
  }
  async function start() {
    language();
    try {
      const [module, catalog] = await Promise.all([
        asset("module"),
        asset("catalog"),
      ]);
      const r = await call("init", { module, catalog }, [module, catalog]);
      ready = true;
      prefix = r.max;
      if (new URLSearchParams(location.search).get("sample") === "0") {
        status = "idle";
        localPrompt();
      } else await open(null);
    } catch (e) {
      status = "error";
      message = e.message;
      overlay(
        true,
        t("Engine could not start", "求解引擎无法启动"),
        message,
        false,
      );
    } finally {
      busy = false;
      sync();
    }
  }
  start();
})();
