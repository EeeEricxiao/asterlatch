/* Forward and inverse projections for the cursor and sky grid. All image
 * coordinates in this file are zero-based pixel centers, increasing with FITS row. */
"use strict";
globalThis.AsterSky = (() => {
  const rad = Math.PI / 180,
    sec = 3600 / rad,
    focal = sec / 21;
  const wrap = (x) => ((x % 360) + 360) % 360;
  const vector = ([ra, dec]) => [
    Math.cos(ra * rad) * Math.cos(dec * rad),
    Math.sin(ra * rad) * Math.cos(dec * rad),
    Math.sin(dec * rad),
  ];
  const angles = ([x, y, z]) => [
    wrap(Math.atan2(y, x) / rad),
    Math.atan2(z, Math.hypot(x, y)) / rad,
  ];
  function distance(p, q) {
    const a = vector(p),
      b = vector(q);
    return (
      2 *
      sec *
      Math.atan2(
        Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]),
        Math.hypot(a[0] + b[0], a[1] + b[1], a[2] + b[2]),
      )
    );
  }

  function transform({ axes, coeff }) {
    const t = new Float64Array(21);
    function field(x, y, jac) {
      const u = (x - 1023.5) / 1024,
        v = (y - 1023.5) / 1024;
      t[0] = 1;
      let k = 1,
        a = coeff[0],
        b = coeff[1],
        xx = 0,
        xy = 0,
        yx = 0,
        yy = 0;
      for (let d = 1; d <= 5; d++) {
        for (let j = 0; j <= d; j++, k++) {
          t[k] = j === d ? t[k - d - 1] * v : t[k - d] * u;
          a += coeff[2 * k] * t[k];
          b += coeff[2 * k + 1] * t[k];
          if (jac) {
            const du = j === d ? 0 : (t[k - d] * (d - j)) / 1024;
            const dv = j === 0 ? 0 : (t[k - d - 1] * j) / 1024;
            xx += coeff[2 * k] * du;
            xy += coeff[2 * k] * dv;
            yx += coeff[2 * k + 1] * du;
            yy += coeff[2 * k + 1] * dv;
          }
        }
      }
      return jac ? [a, b, xx, xy, yx, yy] : [a, b];
    }
    function world(x, y) {
      const [u, v] = field(x, y, false);
      const axis = (i) => u * axes[i] + v * axes[i + 3] + focal * axes[i + 6];
      return angles([axis(0), axis(1), axis(2)]);
    }

    function pixel(ra, dec) {
      const p = vector([ra, dec]);
      const dot = (i) =>
        axes[i] * p[0] + axes[i + 1] * p[1] + axes[i + 2] * p[2];
      const z = dot(6);
      if (!(z > 0)) return null;
      const u = (focal * dot(0)) / z,
        v = (focal * dot(3)) / z;
      let x = u + 1023.5,
        y = v + 1023.5;
      for (let i = 0; i < 8; i++) {
        if (!(x >= -512 && x <= 2559 && y >= -512 && y <= 2559)) return null;
        const [r, s, a, b, c, d] = field(x, y, true),
          dx = r - u,
          dy = s - v;
        if (Math.max(Math.abs(dx), Math.abs(dy)) < 1e-8) return [x, y];
        const det = a * d - b * c;
        if (Math.abs(det) < 1e-8) return null;
        x -= (d * dx - b * dy) / det;
        y -= (a * dy - c * dx) / det;
      }
      return null;
    }
    return { world, pixel };
  }
  // Bound longitudes by a spherical cap. Sampling an unwrapped interval also
  // covers fields crossing zero hour. When a pole enters the view we trace
  // full parallels and avoid crowding meridians by widening their spacing.
  function grid(map, x, y, width, height, scale) {
    const [ra, dec] = map.world(x, y);
    const radius = Math.min(
      18,
      (14 * Math.hypot(width, height)) / (3600 * scale),
    );
    const lo = Math.max(-90, dec - radius);
    const hi = Math.min(90, dec + radius);
    const cos = Math.cos(rad * dec);
    const arc = Math.sin(rad * radius);
    const limit = cos <= arc ? 180 : Math.asin(arc / cos) / rad;
    const steps = [
      0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 3, 5, 10, 15, 20, 30,
      45, 60, 90,
    ];
    const pitch = (21 * 100) / (scale * 3600);
    const nearest = (v) => steps.find((q) => q >= 0.8 * v) ?? 90;
    const lines = [];
    for (const lat of [false, true]) {
      const step = nearest(lat ? pitch : pitch / Math.max(cos, arc * 0.6));
      const min = lat ? lo : ra - limit,
        max = lat ? hi : ra + limit;
      // If the cap includes a pole, the first and last line can coincide.
      const seen = new Set();
      for (let i = Math.ceil(min / step); i <= Math.floor(max / step); i++) {
        const v = +(lat ? i * step : wrap(i * step)).toFixed(3);
        if (seen.has(v) || (lat && Math.abs(v) >= 90)) continue;
        seen.add(v);
        const label = (lat ? "δ " : "α ") + v + "°";
        let points = [];
        const flush = () => {
          if (points.length > 1) lines.push({ points, label });
          points = [];
        };
        const pieces = lat ? Math.max(72, Math.ceil(limit * 2)) : 72;
        for (let j = 0; j <= pieces; j++) {
          const p = lat
            ? map.pixel(ra + ((2 * j) / pieces - 1) * limit, v)
            : map.pixel(v, lo + ((hi - lo) * j) / pieces);
          if (!p || p.some((t) => t < -96 || t > 2144)) {
            flush();
            continue;
          }
          points.push(p);
        }
        flush();
      }
    }
    return lines;
  }
  return { wrap, vector, angles, distance, transform, grid };
})();
