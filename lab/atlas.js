/* A separate view of hybrid-to-reference angular residuals for every test field. */
"use strict";
globalThis.ArchiveView = function ArchiveView(t, field, select) {
  const el = (id) => document.getElementById(id);
  const u8 = Uint8Array.from(atob(atlas.maps), (c) => c.charCodeAt(0));
  const stream = new DataView(u8.buffer);
  const canvas = el("archive"),
    ctx = canvas.getContext("2d");
  const bg = document.createElement("canvas");
  bg.width = bg.height = 660;
  const g = bg.getContext("2d"),
    menu = el("atlasFrame");
  const { checks } = atlas;
  const values = new Array(1089);
  const limits = [0, 1, 2, 4, 8, 21, 50, 100];
  const colors = [
    "#183453",
    "#186177",
    "#188779",
    "#7eba92",
    "#d6d782",
    "#e99c51",
    "#cf542b",
    "#892540",
  ];
  const last = observations[0].map((r) => r[3]);
  const worst = last.indexOf(Math.max(...last));
  const failed = observations[0].findIndex((r) => !r[5]);
  let col = 16,
    row = 16,
    peak = 0;
  const cell = (tag, value) => {
    const n = document.createElement(tag);
    n.textContent = String(value);
    return n;
  };
  for (const [i, r] of observations[0].entries()) {
    const o = new Option(
      field(i) + (checks[i] ? "  •" : "") + (r[5] ? "" : "  ✕"),
      String(i),
    );
    menu.add(o);
  }
  for (const [i, v] of limits.entries()) {
    const a = cell("span", v + "″");
    a.style.borderColor = colors[i];
    el("archiveScale").append(a);
  }
  menu.onchange = () => select(+menu.value);
  el("onlyMiss").onclick = () => select(failed);
  el("largest").onclick = () => select(worst);
  function display(i, j) {
    col = Math.min(32, Math.max(0, i));
    row = Math.min(32, Math.max(0, j));
    ctx.drawImage(bg, 0, 0);
    const x = col * 20,
      y = (32 - row) * 20;
    ctx.strokeStyle = "#102832";
    ctx.lineWidth = 7;
    ctx.strokeRect(x + 4, y + 4, 12, 12);
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 3;
    ctx.strokeRect(x + 4, y + 4, 12, 12);
    const pixel = (k) => ((2047 * k) / 32).toFixed(1);
    el("archiveText").textContent =
      "X " +
      pixel(col) +
      "   Y " +
      pixel(row) +
      "   ·   " +
      (values[row * 33 + col] / 100).toFixed(2) +
      "″";
  }
  function focusMax() {
    display(peak % 33, Math.floor(peak / 33));
  }
  function point(e) {
    const r = canvas.getBoundingClientRect();
    display(
      Math.floor((33 * (e.clientX - r.left)) / r.width),
      32 - Math.floor((33 * (e.clientY - r.top)) / r.height),
    );
  }
  canvas.onpointerdown = point;
  canvas.onpointermove = (e) => {
    if (e.pointerType === "mouse") point(e);
  };
  canvas.onkeydown = (e) => {
    const d = {
      ArrowUp: [0, 1],
      ArrowDown: [0, -1],
      ArrowLeft: [-1, 0],
      ArrowRight: [1, 0],
    }[e.key];
    if (e.key === "Home") focusMax();
    else if (d) display(col + d[0], row + d[1]);
    else return;
    e.preventDefault();
  };
  function stats(i, check) {
    const root = el("archiveStats");
    root.replaceChildren();
    const r = observations[0][i];
    const text = cell(
      "strong",
      t("Hybrid ", "混合解 ") +
        (r[5] ? t("passed", "通过") : t("missed", "未通过")) +
        "   ·   P95 " +
        r[0].toFixed(2) +
        "″   ·   Max " +
        r[3].toFixed(2) +
        "″",
    );
    root.append(text);
    if (!check) {
      root.append(
        cell(
          "p",
          t(
            "Maximum within 21″. This field did not trigger a Gaia follow-up.",
            "最大差距未超过 21 角秒。该图未触发 Gaia 复核。",
          ),
        ),
      );
      return;
    }
    const table = document.createElement("table");
    const h = document.createElement("tr");
    for (const s of [
      t("Gaia DR3", "盖亚 DR3"),
      t("Peaks", "星点"),
      t("Hybrid", "混合解"),
      t("Archive", "档案坐标"),
    ]) {
      h.append(cell("th", s));
    }
    table.append(h);
    for (const [offset, txt] of [
      [4, t("Full square", "方框内")],
      [7, t("Gap > 21″", "差距 > 21″")],
    ]) {
      const n = check[offset];
      const tr = document.createElement("tr");
      tr.append(
        cell("th", txt),
        cell("td", n),
        cell("td", n ? check[offset + 1] : "—"),
        cell("td", n ? check[offset + 2] : "—"),
      );
      table.append(tr);
    }
    root.append(table);
  }
  return (i) => {
    menu.value = String(i);
    canvas.setAttribute(
      "aria-label",
      field(i) + t(" hybrid grid, arcseconds", " 混合解与档案差距，角秒"),
    );
    menu.setAttribute("aria-label", t("Test field", "测试图像"));
    const check = checks[i];
    for (let j = 0; j < 1089; j++) {
      const q = (values[j] = stream.getUint16(2 * (i * 1089 + j), true));
      const level = limits.findLastIndex((v) => q >= v * 100);
      g.fillStyle = colors[level];
      g.fillRect((j % 33) * 20, (32 - Math.floor(j / 33)) * 20, 20, 20);
    }
    peak = values.indexOf(Math.max(...values));
    if (check) {
      const [x, y, m, n] = check;
      peak = n * 33 + m;
      g.save();
      const u = 10 + (x * 640) / 2047,
        v = 650 - ((y + 511) * 640) / 2047;
      const w = (511 * 640) / 2047;
      g.strokeStyle = "#172436";
      g.lineWidth = 6;
      g.strokeRect(u, v, w, w);
      g.setLineDash([12, 6]);
      g.lineWidth = 3;
      g.strokeStyle = "#fafdfa";
      g.strokeRect(u, v, w, w);
      g.restore();
    }
    stats(i, check);
    focusMax();
  };
};
