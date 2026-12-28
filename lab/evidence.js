/* One cell per observation. Values come from the archived test records. */
"use strict";
globalThis.FieldTest = function FieldTest(t) {
  const el = (id) => document.getElementById(id);
  const matrix = el("matrix"),
    method = el("compareMethod"),
    metric = el("metric"),
    diff = el("difference");
  const data = globalThis.observations;
  let delta = false,
    active = (24 - 14) * 16 + 1,
    buttons = [];
  const unit = (v) => (Number.isFinite(v) ? v.toFixed(3) + "″" : "—");
  const med = (xs) => {
    const a = xs.filter(Number.isFinite).sort((a, b) => a - b);
    return a.length ? (a[(a.length - 1) >> 1] + a[a.length >> 1]) / 2 : null;
  };
  const add = (parent, tag, text = "", cls = "") => {
    const node = document.createElement(tag);
    node.textContent = text;
    if (cls) node.className = cls;
    parent.append(node);
    return node;
  };
  function value(row, k, j) {
    const x = row[k],
      y = data[5][j][k];
    return delta ? (x == null || y == null ? null : x - y) : x;
  }
  function field(i) {
    return (
      "s00" +
      (14 + Math.floor(i / 16)) +
      "-" +
      (1 + Math.floor((i % 16) / 4)) +
      "-" +
      ((i % 4) + 1)
    );
  }
  const archive = ArchiveView(t, field, show);
  function show(j) {
    if (buttons[active]) {
      buttons[active].setAttribute("aria-pressed", "false");
      buttons[active].tabIndex = -1;
    }
    active = j;
    archive(j);
    buttons[active].tabIndex = 0;
    buttons[active].setAttribute("aria-pressed", "true");
    const wrap = el("cellInfo");
    wrap.replaceChildren();
    const [grid, stars, center, worst, n, pass, flag] =
      data[+method.value][active];
    const heading = add(wrap, "div");
    add(heading, "strong", field(active));
    add(
      heading,
      "span",
      grid == null
        ? t("No solution", "无坐标解")
        : pass
          ? t("Passed", "通过")
          : t("Outside limit", "超出阈值"),
      pass ? "passed" : "failed",
    );
    for (const [v, l] of [
      [unit(center), t("Center", "视场中心")],
      [unit(grid), t("Field p95", "全图 P95")],
      [unit(worst), t("Worst point", "最大差异")],
      [unit(stars), t("Star median", "单星中位数")],
      [n ?? "—", t("Reserved", "预留恒星")],
      [flag, "DQUALITY"],
    ]) {
      const cell = add(wrap, "div");
      add(cell, "strong", v);
      add(cell, "span", l);
    }
  }
  function redraw() {
    const code = +method.value,
      rows = data[code];
    if (code === 5) delta = false;
    diff.disabled = code === 5;
    diff.setAttribute("aria-pressed", String(delta));
    const k = { grid: 0, star: 1, center: 2 }[metric.value];
    const limit = (delta ? [0.25, 0.5, 0.25] : [5, 3, 1.5])[k];
    const total = rows.reduce((a, r) => a + r[5], 0),
      returned = rows.filter((r) => r[0] != null).length;
    const maximum = Math.max(...rows.map((r) => r[3] ?? 0));
    const v = rows.map((r, j) => value(r, k, j));
    const head = el("headline");
    head.replaceChildren();
    for (const [a, b] of [
      [total + " / 208", t("Plate passes", "通过图像")],
      [returned + " / 208", t("Returned solutions", "返回坐标解")],
      [
        unit(med(v)),
        delta
          ? t("Paired median difference", "配对差中位数")
          : t("Median of selected measure", "所选指标中位数"),
      ],
      [unit(maximum), t("Worst single grid point", "全组最大网格差异")],
    ]) {
      const item = add(head, "div");
      add(item, "span", b);
      add(item, "strong", a);
    }

    const colors = delta
      ? [
          [0, 113, 102],
          [238, 234, 220],
          [200, 77, 40],
        ]
      : [
          [215, 237, 226],
          [56, 158, 147],
          [18, 55, 82],
        ];
    function shade(x) {
      if (x === null)
        return "repeating-linear-gradient(135deg,#dde1df 0 2px,#858e91 2px 4px)";
      const p = Math.min(
        2,
        Math.max(0, delta ? 1 + x / limit : (2 * x) / limit),
      );
      const a = p > 1 ? 1 : 0,
        q = p - a;
      return (
        "rgb(" +
        colors[a]
          .map((s, j) => Math.round(s + (colors[a + 1][j] - s) * q))
          .join(",") +
        ")"
      );
    }
    el("bar").style.background =
      "linear-gradient(90deg," +
      colors.map((v) => "rgb(" + v.join(",") + ")").join(",") +
      ")";
    el("low").textContent = delta ? "≤ −" + limit + "″" : "0″";
    el("high").textContent = "≥ " + limit + "″";
    el("deltaDesc").textContent = delta
      ? t("Negative favors selected method", "负值表示所选方法误差较小")
      : t("Outlined cells missed the threshold", "带框单元未通过阈值");
    matrix.replaceChildren();
    buttons = [];
    add(matrix, "div", t("CCD", "芯片"), "axis");
    for (let i = 0; i < 16; i++)
      add(matrix, "div", Math.floor(i / 4) + 1 + "." + ((i % 4) + 1), "axis");
    v.forEach((x, i) => {
      if (i % 16 === 0)
        add(matrix, "div", "S" + (14 + Math.floor(i / 16)), "axis sector");
      const cell = add(matrix, "button");
      const label = field(i) + " · " + unit(x);
      cell.title = label;
      cell.tabIndex = -1;
      cell.setAttribute("aria-label", label);
      cell.style.background = shade(x);
      cell.classList.toggle("miss", !rows[i][5]);
      cell.setAttribute("aria-pressed", "false");
      cell.onclick = () => show(i);
      cell.onfocus = () => show(i);
      cell.onpointerenter = (e) => {
        if (
          e.pointerType === "mouse" &&
          !matrix.contains(document.activeElement)
        )
          show(i);
      };
      cell.onkeydown = (e) => {
        const d = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -16, ArrowDown: 16 }[
          e.key
        ];
        if (d) {
          e.preventDefault();
          buttons[i + d]?.focus();
        }
      };
      buttons.push(cell);
    });
    show(active);
  }
  diff.onclick = () => {
    delta = !delta;
    redraw();
  };
  method.onchange = metric.onchange = redraw;
  return function localized() {
    const selected = method.value || "0";
    method.replaceChildren(
      ...Array.from(el("method").options, (o) => {
        const node = document.createElement("option");
        node.value = o.value;
        node.textContent = o.textContent;
        return node;
      }),
    );
    method.value = selected;
    redraw();
  };
};
