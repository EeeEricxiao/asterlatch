/* Local intensity rendering and image interactions. The display stretch never
 * changes the vector passed to the solver. Row zero is at the bottom. */
"use strict";
globalThis.StarView = (() => {
  const n = 2048,
    amber = "#ffb86b";
  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
  const font = '10px "Cascadia Mono",Consolas,monospace';

  function canvas(w) {
    const c = document.createElement("canvas");
    c.width = c.height = w;
    return c;
  }

  function ramp(k) {
    const q = clamp(k, 0, 1);
    return [6 + 249 * q ** 1.15, 13 + 242 * q ** 1.05, 23 + 232 * q ** 0.9];
  }

  function film(pixels) {
    // Sample the global sky without using a fitted detector or a reference WCS.
    const a = new Float32Array(16384);
    for (let i = 0; i < a.length; i++) a[i] = pixels[(i * 65713) % (n * n)];
    a.sort();
    const median = a[a.length / 2],
      b = a[Math.floor(a.length * 0.28)];
    const width = clamp(8 * (median - b), 160, 480);
    const lut = new Uint8Array(8192);
    for (let j = 0; j < lut.length; j++)
      lut[j] = Math.round(255 * Math.min(1, Math.asinh(j / 32) / 5.7));
    const gray = new Uint8Array(n * n);
    for (let i = 0; i < gray.length; i++) {
      const level = ((pixels[i] - median) * 32) / width;
      gray[i] = lut[Math.min(8191, Math.max(0, level | 0))];
    }
    return { gray, median, width, base: canvas(n), small: canvas(n / 2) };
  }

  function refresh(f, gain) {
    const table = new Uint8ClampedArray(256 * 4);
    for (let k = 0; k < 256; k++)
      table.set([...ramp((k * gain) / 255), 255], k * 4);
    const lut = new Uint32Array(table.buffer);
    const { gray, base, small } = f;
    const large = base.getContext("2d"),
      half = small.getContext("2d");
    const a = large.createImageData(n, n),
      b = half.createImageData(n / 2, n / 2);
    const x = new Uint32Array(a.data.buffer),
      y = new Uint32Array(b.data.buffer);
    for (let j = 0; j < n; j++) {
      let at = (n - 1 - j) * n;
      for (let i = 0; i < n; i++) x[at++] = lut[gray[j * n + i]];
    }
    // Preserve compact stars at overview scales. Use original samples above 1:2.
    for (let j = 0; j < n; j += 2) {
      let at = ((n / 2 - 1 - j / 2) * n) / 2;
      for (let i = 0; i < n; i += 2) {
        const p = j * n + i;
        const l = gray[p],
          r = gray[p + 1],
          u = gray[p + n],
          v = gray[p + n + 1];
        y[at++] =
          lut[
            Math.round(0.65 * Math.max(l, r, u, v) + 0.0875 * (l + r + u + v))
          ];
      }
    }
    large.putImageData(a, 0, 0);
    half.putImageData(b, 0, 0);
  }

  return class StarView {
    constructor(c, onPick, onCursor) {
      this.canvas = c;
      this.onPick = onPick;
      this.onCursor = onCursor;
      this.ctx = c.getContext("2d", { alpha: false });
      this.cx = this.cy = 1023.5;
      this.zoom = 1;
      this.gain = 1;
      this.options = {
        ties: true,
        grid: false,
        arrows: false,
        faint: false,
        probes: false,
      };
      this.pointers = new Map();
      this.resizeObserver = new ResizeObserver(() => this.schedule());
      this.resizeObserver.observe(c);
      c.addEventListener("pointerdown", (e) => this.start(e));
      c.addEventListener("pointermove", (e) => this.move(e));
      c.addEventListener("pointerup", (e) => this.end(e, true));
      c.addEventListener("pointercancel", (e) => this.end(e, false));
      c.addEventListener("pointerleave", () => {
        if (!this.pointers.size) this.onCursor(null);
      });
      c.addEventListener("dblclick", (e) => {
        this.magnify(2, ...this.relative(e));
      });
      c.addEventListener(
        "wheel",
        (e) => {
          if (!this.frame || (!e.ctrlKey && !e.metaKey && !c.matches(":focus")))
            return;
          e.preventDefault();
          this.magnify(
            Math.exp(clamp(-e.deltaY * 0.0018, -0.65, 0.65)),
            ...this.relative(e),
          );
        },
        { passive: false },
      );
      c.addEventListener("keydown", (e) => {
        if (e.key === "+" || e.key === "=") this.magnify(1.5);
        else if (e.key === "-") this.magnify(1 / 1.5);
        else if (e.key === "0" || e.key === "Home") this.fit();
        else if (e.key.startsWith("Arrow")) {
          const d = 80 / this.scale;
          this.cx +=
            e.key === "ArrowLeft" ? -d : e.key === "ArrowRight" ? d : 0;
          this.cy += e.key === "ArrowDown" ? -d : e.key === "ArrowUp" ? d : 0;
          this.schedule();
        } else return;
        e.preventDefault();
      });
    }

    load(values) {
      this.pixels = values;
      this.frame = values ? film(values) : null;
      this.selection = null;
      this.map = null;
      this.report = null;
      this.faint = null;
      this.points = null;
      this.gain = 1;
      if (this.frame) refresh(this.frame, this.gain);
      this.fit();
    }

    solve(s) {
      this.report = s && s.ok ? s : null;
      this.map = this.report ? AsterSky.transform(s) : null;
      this.lines = null;
      this.selection = null;
      this.faint = null;
      this.schedule();
    }

    stretch(x) {
      this.gain = x;
      if (this.frame) refresh(this.frame, x);
      this.schedule();
    }

    fit() {
      this.cx = this.cy = 1023.5;
      this.zoom = 1;
      this.schedule();
    }

    relative(e) {
      const r = this.canvas.getBoundingClientRect();
      return [e.clientX - r.left, e.clientY - r.top];
    }
    screen(x, y) {
      return [
        this.w / 2 + (x - this.cx) * this.scale,
        this.h / 2 - (y - this.cy) * this.scale,
      ];
    }
    image(x, y) {
      return [
        this.cx + (x - this.w / 2) / this.scale,
        this.cy - (y - this.h / 2) / this.scale,
      ];
    }

    magnify(f, x = this.w / 2, y = this.h / 2) {
      if (!this.frame || !this.scale) return;
      this.focus(this.image(x, y), this.zoom * f, x, y);
    }
    focus([u, v], zoom, x = this.w / 2, y = this.h / 2) {
      this.zoom = clamp(zoom, 1, 90);
      const s = this.base * this.zoom;
      this.cx = u - (x - this.w / 2) / s;
      this.cy = v + (y - this.h / 2) / s;
      this.schedule();
    }
    gesture() {
      const [a, b] = this.pointers.values();
      return [
        (a[0] + b[0]) / 2,
        (a[1] + b[1]) / 2,
        Math.max(1, Math.hypot(a[0] - b[0], a[1] - b[1])),
      ];
    }
    start(e) {
      if (!this.frame || e.button !== 0) return;
      this.canvas.setPointerCapture(e.pointerId);
      const p = this.relative(e);
      this.pointers.set(e.pointerId, p);
      if (this.pointers.size === 1) {
        this.drag = {
          p,
          origin: this.image(...p),
          zoom: this.zoom,
          skip: false,
        };
      } else if (this.pointers.size === 2) {
        const [x, y, d] = this.gesture();
        this.drag = {
          p: [x, y],
          origin: this.image(x, y),
          zoom: this.zoom,
          d,
          skip: true,
        };
      }
    }
    move(e) {
      if (!this.frame) return;
      const p = this.relative(e);
      if (this.pointers.has(e.pointerId)) {
        this.pointers.set(e.pointerId, p);
        const drag = this.drag;
        if (this.pointers.size >= 2) {
          const [x, y, d] = this.gesture();
          this.focus(drag.origin, (drag.zoom * d) / drag.d, x, y);
        } else {
          if (Math.hypot(p[0] - drag.p[0], p[1] - drag.p[1]) > 4)
            drag.skip = true;
          if (drag.skip) this.focus(drag.origin, drag.zoom, ...p);
        }
        return;
      }
      const [x, y] = this.image(...p);
      this.onCursor(this.inside(x, y) ? [x, y] : null);
    }
    inside(x, y) {
      return x >= -0.5 && x < n - 0.5 && y >= -0.5 && y < n - 0.5;
    }
    end(e, click) {
      if (!this.pointers.delete(e.pointerId)) return;
      if (this.pointers.size === 1) {
        const p = this.pointers.values().next().value;
        this.drag = {
          origin: this.image(...p),
          p,
          zoom: this.zoom,
          skip: true,
        };
      } else if (!this.pointers.size && click && !this.drag.skip) {
        const [x, y] = this.image(...this.relative(e));
        if (this.inside(x, y)) this.onPick(x, y, 12 / this.scale);
      }
    }
    schedule() {
      if (this.raf) return;
      this.raf = requestAnimationFrame(() => {
        this.raf = 0;
        this.draw();
      });
    }
    drawGrid(g) {
      const window = [this.cx, this.cy, this.w, this.h, this.scale];
      if (!this.lines || window.some((x, i) => x !== this.gridWindow[i])) {
        this.lines = AsterSky.grid(this.map, ...window);
        this.gridWindow = window;
      }
      g.save();
      g.strokeStyle = "rgba(169,193,252,.5)";
      g.fillStyle = "#bdd0ff";
      g.font = font;
      g.lineWidth = 1;
      g.setLineDash([3, 5]);
      const positions = [];
      for (const line of this.lines) {
        let label;
        g.beginPath();
        for (const [x, y] of line.points) {
          const [a, b] = this.screen(x, y);
          g.lineTo(a, b);
          if (
            !label &&
            a > 10 &&
            a < this.w - 65 &&
            b > 22 &&
            b < this.h - 42 &&
            this.inside(x, y)
          )
            label = [a, b];
        }
        g.stroke();
        if (
          label &&
          !positions.some(
            ([x, y]) =>
              Math.abs(x - label[0]) < 58 && Math.abs(y - label[1]) < 24,
          )
        ) {
          positions.push(label);
          g.fillText(line.label, label[0] + 2, label[1] - 4);
        }
      }
      g.restore();
    }
    drawTies(g) {
      const data = this.report.ties;
      const r = clamp(2.4 + 0.9 * Math.sqrt(this.zoom), 3, 9);
      g.lineWidth = 1;
      for (let k = 0; k < data.length; k += 13) {
        const [x, y] = this.screen(data[k + 1], data[k + 2]);
        if (x < -12 || y < -12 || x > this.w + 12 || y > this.h + 12) continue;
        g.strokeStyle = data[k + 12] ? "rgba(95,234,213,.8)" : "#ff8866";
        g.beginPath();
        g.arc(x, y, r, 0, 2 * Math.PI);
        g.stroke();
        if (this.options.arrows) {
          // Deliberately magnify the miss vector to show its direction.
          const dx = data[k + 3] - data[k + 1],
            dy = data[k + 4] - data[k + 2];
          const scale = 80;
          g.strokeStyle = amber;
          g.beginPath();
          g.moveTo(x, y);
          g.lineTo(x + dx * scale, y - dy * scale);
          g.stroke();
          g.fillStyle = amber;
          g.fillRect(x + dx * scale - 1, y - dy * scale - 1, 2, 2);
        }
      }
    }
    drawFaint(g) {
      const t = this.faint;
      g.strokeStyle = "#d2b4ff";
      const size = clamp(5 * this.scale, 1.15, 2);
      g.fillStyle = this.scale < 0.25 ? "#c395ff83" : "#c395ffb0";
      for (let k = 0; k < t.length; k += 9) {
        const [x, y] = this.screen(t[k], t[k + 1]);
        if (x < -8 || y < -8 || x > this.w + 8 || y > this.h + 8) continue;
        if (this.scale < 0.94)
          g.fillRect(x - size / 2, y - size / 2, size, size);
        else g.strokeRect(x - 2, y - 2, 4, 4);
      }
    }
    drawProbes(g) {
      g.strokeStyle = amber;
      for (let i = 0; i < this.showProbes; i++) {
        const k = this.order[i] * 20;
        const [x, y] = this.screen(this.points[k], this.points[k + 1]);
        g.strokeRect(x - 3.5, y - 3.5, 7, 7);
      }
    }
    reference(g, left) {
      if (!this.map) return;
      // Local north and east are projected at the view center. At a pole
      // longitude follows the convention chosen by the solved sky chart.
      const map = this.map;
      const center = map.world(this.cx, this.cy);
      const pos = AsterSky.vector(center);
      const lon = (center[0] * Math.PI) / 180,
        lat = (center[1] * Math.PI) / 180;
      const east = [-Math.sin(lon), Math.cos(lon), 0];
      const north = [
        -Math.cos(lon) * Math.sin(lat),
        -Math.sin(lon) * Math.sin(lat),
        Math.cos(lat),
      ];
      const mini = this.w < 550;
      const ox = this.w - (mini ? 35 : 58),
        oy = mini ? 37 : 60,
        r = mini ? 14 : 23;
      g.save();
      g.font = font;
      g.textAlign = "center";
      g.textBaseline = "middle";
      g.lineWidth = 1;
      g.fillStyle = "rgba(6,15,24,.62)";
      g.beginPath();
      g.arc(ox, oy, r + 16, 0, 2 * Math.PI);
      g.fill();
      for (const [label, step] of [
        ["N", north],
        ["E", east],
      ]) {
        const q = pos.map((v, i) => v + 1e-4 * step[i]);
        const p = map.pixel(...AsterSky.angles(q));
        if (!p) continue;
        const theta = Math.atan2(this.cy - p[1], p[0] - this.cx);
        const dx = Math.cos(theta),
          dy = Math.sin(theta);
        g.strokeStyle = g.fillStyle = label === "N" ? "#78e3d0" : "#d4e0ed";
        const x = ox + r * dx,
          y = oy + r * dy;
        g.beginPath();
        g.moveTo(ox, oy);
        g.lineTo(x, y);
        g.stroke();
        g.beginPath();
        g.moveTo(x, y);
        g.lineTo(x - 5 * dx + 2.5 * dy, y - 5 * dy - 2.5 * dx);
        g.lineTo(x - 5 * dx - 2.5 * dy, y - 5 * dy + 2.5 * dx);
        g.fill();
        g.fillText(label, x + dx * 9, y + dy * 9);
      }
      if (!this.options.arrows) {
        const arc = AsterSky.distance(
          map.world(this.cx - 0.5, this.cy),
          map.world(this.cx + 0.5, this.cy),
        );
        const span =
          [5, 10, 15, 30, 60, 120, 300, 600, 1200, 1800, 3600, 7200, 18000]
            .filter((a) => (a * this.scale) / arc <= 82)
            .at(-1) || 5;
        const width = (span * this.scale) / arc,
          x = this.w - 23 - width,
          y = this.h - 24;
        const unit =
          span >= 3600
            ? span / 3600 + "°"
            : span >= 60
              ? span / 60 + "′"
              : span + "″";
        g.fillStyle = "rgba(6,15,24,.7)";
        g.fillRect(x - 9, y - 23, width + 18, 31);
        g.strokeStyle = g.fillStyle = "#cee0ea";
        g.lineWidth = 1.4;
        g.beginPath();
        g.moveTo(x, y - 5);
        g.lineTo(x, y);
        g.lineTo(x + width, y);
        g.lineTo(x + width, y - 5);
        g.stroke();
        g.fillText(unit, x + width / 2, y - 13);
      }
      if (left > 64) {
        const step = 2 ** Math.round(Math.log2(80 / this.scale));
        g.lineWidth = 1;
        g.fillStyle = "#92a7bb";
        g.strokeStyle = "#4b6173";
        g.textAlign = "right";
        for (let p = step; p < n; p += step) {
          const y = this.screen(0, p)[1];
          if (y < 55 || y > this.h - 65) continue;
          g.beginPath();
          g.moveTo(left - 8, y + 0.5);
          g.lineTo(left, y + 0.5);
          g.stroke();
          g.fillText(p, left - 13, y);
        }
      }
      g.restore();
    }
    mark(g) {
      const [x, y] = this.screen(this.selection.x, this.selection.y);
      if (x < 0 || x > this.w || y < 0 || y > this.h) return;
      g.save();
      g.strokeStyle = amber;
      g.lineWidth = 1.5;
      g.beginPath();
      g.arc(x, y, 10, 0, 2 * Math.PI);
      for (let i = 0; i < 4; i++) {
        const dx = Math.cos((i * Math.PI) / 2),
          dy = Math.sin((i * Math.PI) / 2);
        g.moveTo(x + dx * 7, y + dy * 7);
        g.lineTo(x + dx * 17, y + dy * 17);
      }
      g.stroke();
      const text = this.selection.label;
      if (text) {
        g.font = 'bold 11px "Cascadia Mono",Consolas,monospace';
        const w = g.measureText(text).width + 16;
        const dx = x + w + 26 > this.w ? -1 : 1,
          dy = y < 44 ? 1 : -1;
        g.lineWidth = 1;
        g.beginPath();
        g.moveTo(x + 8 * dx, y + 8 * dy);
        g.lineTo(x + 22 * dx, y + 22 * dy);
        g.stroke();
        const a = x + 22 * dx + (dx < 0 ? -w : 0),
          b = y + 22 * dy - 10;
        g.fillStyle = amber;
        g.fillRect(a, b, w, 20);
        g.fillStyle = "#111820";
        g.fillText(text, a + 8, b + 14);
      }
      g.restore();
    }
    draw() {
      const c = this.canvas,
        g = this.ctx;
      const w = (this.w = c.clientWidth),
        h = (this.h = c.clientHeight);
      if (!w || !h) return;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
        c.width = Math.round(w * dpr);
        c.height = Math.round(h * dpr);
      }
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.base = Math.min(w, h) / n;
      const s = (this.scale = this.base * this.zoom);
      const clip = (center, extent) => {
        const half = Math.min(n / 2, extent / 2 / s);
        return clamp(center, half - 0.5, n - 0.5 - half);
      };
      this.cx = clip(this.cx, w);
      this.cy = clip(this.cy, h);
      g.fillStyle = "#070f18";
      g.fillRect(0, 0, w, h);
      const [left, top] = this.screen(-0.5, n - 0.5),
        a = s * n;
      if (!this.frame) return;
      g.save();
      g.beginPath();
      g.rect(left, top, a, a);
      g.clip();
      g.imageSmoothingEnabled = s < 3;
      g.imageSmoothingQuality = "high";
      g.drawImage(
        s * dpr < 0.5 ? this.frame.small : this.frame.base,
        left,
        top,
        a,
        a,
      );
      if (this.options.grid && this.map) this.drawGrid(g);
      if (this.options.faint && this.faint) this.drawFaint(g);
      if (this.options.ties && this.report) this.drawTies(g);
      if (this.options.probes && this.points) this.drawProbes(g);
      g.restore();
      this.reference(g, left);
      if (this.selection) this.mark(g);
      this.onDraw?.(this.zoom);
    }
  };
})();
