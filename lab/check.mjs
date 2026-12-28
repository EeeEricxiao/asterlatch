/* Execute the browser worker's actual module and compare it with a native release. */
import { strict as assert } from "node:assert";
import { readFileSync, mkdtempSync, realpathSync, rmSync } from "node:fs";
import { join, dirname, basename } from "node:path";
import { tmpdir } from "node:os";
import { execFileSync } from "node:child_process";
import "./engine.js";
import "./sky.js";

const [wasm, cat, exe, ...files] = process.argv.slice(2);
assert(files.length, "expected WASM CATALOG NATIVE FFI...");
const sky = globalThis.AsterSky;
const engine = await AsterEngine.create(readFileSync(wasm), readFileSync(cat));
const close = (a, b, tol) =>
  assert(Number.isFinite(a) && Math.abs(a - b) <= tol, [a, b, tol].join(" "));
function read(file) {
  return readFileSync(file, "ascii")
    .trim()
    .split(/\r?\n/)
    .slice(1)
    .map((line) => line.split(",").map(Number));
}

function verifyGrid() {
  const coeff = new Float64Array(42);
  coeff[2] = coeff[5] = 1024;
  for (const dec of [0, 45, 85, 89.99, 90, -90, -86]) {
    const [x, , z] = sky.vector([0, dec]);
    const skyMap = sky.transform({ axes: [0, 1, 0, -z, 0, x, x, 0, z], coeff });
    for (const zoom of [1, 2, 7, 40, 90]) {
      const scale = (zoom * 704) / 2048;
      const lines = sky.grid(skyMap, 1023.5, 1023.5, 1040, 704, scale);
      assert(lines.length > 1 && lines.length < 180);
      const seen = new Set();
      for (const { points, label } of lines) {
        for (const [u, v] of points) {
          const dir = skyMap.world(u, v);
          const lon = label.startsWith("α");
          const a = Number(label.slice(2, -1));
          // Longitude is undefined at the pole.
          if (lon && Math.abs(dir[1]) > 89.99999) continue;
          close(lon ? sky.wrap(dir[0] - a + 180) - 180 : dir[1] - a, 0, 1e-6);
          if (Math.hypot(u - 1023.5, v - 1023.5) * scale < 352) seen.add(label);
        }
      }
      assert(seen.size >= 3, JSON.stringify({ dec, zoom, seen: [...seen] }));
    }
  }
}
verifyGrid();

function verifyGeometry(s) {
  const lens = sky.transform(s);
  assert(sky.distance(s.center, lens.world(1023.5, 1023.5)) < 1e-6);
  assert.equal(lens.pixel(s.center[0] + 180, -s.center[1]), null);
  let inverse = 0,
    distance = 0;
  for (let i = 0; i <= 32; i++) {
    for (let j = 0; j <= 32; j++) {
      const x = (i * 2047) / 32,
        y = (j * 2047) / 32;
      const [a, b] = lens.pixel(...lens.world(x, y));
      inverse = Math.max(inverse, Math.abs(a - x), Math.abs(b - y));
    }
  }
  for (let i = 0; i < s.ties.length; i += 13) {
    const [, x, y, u, v, a, b, c, d, , arc] = s.ties.subarray(i, i + 13);
    const [x2, y2] = lens.pixel(c, d);
    inverse = Math.max(inverse, Math.abs(x2 - u), Math.abs(y2 - v));
    distance = Math.max(
      distance,
      sky.distance([a, b], lens.world(x, y)),
      Math.abs(sky.distance([a, b], [c, d]) - arc),
    );
  }
  assert(inverse < 1e-6 && distance < 1e-6);
  return { inverse, distance };
}

for (const file of files) {
  const bytes = readFileSync(file);
  const image = engine.load(bytes.subarray(0, engine.max));
  assert(image.full && image.checked);
  const parent = realpathSync(tmpdir());
  const folder = mkdtempSync(join(parent, "asterlatch-test-"));
  const names = [
    "hybrid",
    "neural",
    "fixed",
    "log",
    "moment",
    "geometric",
    "pooled",
  ];
  const probes = engine.probes();
  try {
    for (const [method, m] of names.entries()) {
      const dir = join(folder, m);
      const args = [
        "solve",
        "--method",
        m,
        "--catalog",
        cat,
        file,
        "--out",
        dir,
      ];
      if (!method) args.push("--sources", "--fits");
      const ref = JSON.parse(execFileSync(exe, args, { encoding: "utf8" }));
      const s = engine.solve(method);
      assert(s.ok);
      for (const key of [
        "peaks",
        "probes",
        "anchors",
        "template",
        "cells",
        "inliers",
      ])
        assert.equal(s[key], ref[key]);
      assert.equal(ref.ties, s.count);
      assert(sky.distance(ref.center_deg, s.center) < 0.001);
      const errors = verifyGeometry(s);
      const records = read(join(dir, "ties.csv"));
      let worst = 0;
      for (const [i, row] of records.entries()) {
        const t = s.ties.subarray(i * 13, i * 13 + 13);
        assert.equal(t[0], row[0]);
        assert.equal(t[12], row[7]);
        close(t[11], row[5], 1e-5);
        close(t[9], row[6], 1e-5);
        worst = Math.max(
          worst,
          sky.distance(t.subarray(5, 7), row.slice(3, 5)),
        );
      }
      assert(worst < 0.001);
      if (method) continue;
      assert.equal(probes.length, 20 * s.probes);
      for (let j = 0; j < 16; j++) {
        let sum = 0;
        for (let i = 0; i < s.probes; i++) sum += probes[i * 20 + 4 + j];
        close(sum / s.probes, s.logits[j], 1e-12);
      }
      const small = engine.sources();
      const csv = read(join(dir, "sources.csv"));
      assert.equal(small.length, 9 * csv.length);
      assert.equal(csv.length, ref.faint_count);
      for (const [i, line] of csv.entries()) {
        for (const j of [0, 1, 2, 3, 4, 5, 6, 7, 8]) {
          const expected = line[j];
          close(small[i * 9 + j], expected, j >= 4 && j < 7 ? 0.003 : 0.00001);
        }
        worst = Math.max(
          worst,
          sky.distance(small.subarray(i * 9 + 2, i * 9 + 4), line.slice(2, 4)),
        );
      }
      assert(worst < 0.001);
      const input = new TextDecoder().decode(engine.download(0));
      assert.equal(input.trimEnd().split("\n").length, 53);
      assert.match(input, /CRPIX1  =\s*1\.0685/);
      const science = engine.download(2);
      const recovered = engine.load(science);
      assert(!recovered.full && recovered.checked);
      assert(
        Buffer.from(image.pixels.buffer).equals(
          Buffer.from(recovered.pixels.buffer),
        ),
      );
      assert.deepEqual(engine.solve(method), s);
      assert.deepEqual(
        engine.load(image.pixels.buffer, true).pixels,
        image.pixels,
      );
      assert.deepEqual(engine.solve(method), s);
      engine.load(bytes.subarray(0, engine.max));
      console.log({
        center: s.center,
        pairs: s.pairs,
        ties: s.count,
        faint: csv.length,
        worst,
        ...errors,
      });
    }
    const bad = new Uint8Array(bytes.subarray(0, engine.max));
    bad[27000] ^= 1;
    assert.throws(() => engine.load(bad), /CHECKSUM|DATASUM/);
    assert.throws(() => engine.solve(0));
    assert.throws(() => engine.download(2));
    assert.throws(() => engine.stage(new Uint8Array(0)));
    assert.throws(() => engine.stage(new Uint8Array(engine.max + 1)));
    engine.load(new Uint8Array(2048 * 2048 * 4), true);
    assert.equal(engine.solve(0).failure, 2);
    assert.throws(() => engine.sources());
  } finally {
    assert.equal(dirname(realpathSync(folder)), parent);
    assert.match(basename(folder), /^asterlatch-test-[0-9a-z]+$/i);
    rmSync(folder, { recursive: true });
  }
}
console.log("Native and Wasm agree on all seven methods.");
