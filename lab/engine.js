/* Shared by the isolated browser worker and the Node interoperability check. */
"use strict";

globalThis.AsterEngine = class AsterEngine {
  static async create(wasm, catalog) {
    const { instance } = await WebAssembly.instantiate(wasm, {});
    const engine = new AsterEngine(instance.exports);
    engine.stage(catalog);
    engine.check(engine.w.open_sky());
    return engine;
  }

  constructor(wasm) {
    this.w = wasm;
    this.max = wasm.max_prefix();
  }

  stage(bytes) {
    const p = this.w.stage(bytes.byteLength);
    if (!p) throw Error("input_size");
    const data = new Uint8Array(this.w.memory.buffer, p, bytes.byteLength);
    data.set(bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes));
  }

  bytes() {
    const w = this.w;
    return new Uint8Array(w.memory.buffer, w.product(), w.byte_count()).slice();
  }

  check(code) {
    if (code < 0) throw Error(new TextDecoder().decode(this.bytes()));
    return code;
  }

  values() {
    const w = this.w;
    return new Float64Array(
      w.memory.buffer,
      w.values(),
      w.value_count(),
    ).slice();
  }

  load(bytes, raw = false) {
    this.stage(bytes);
    const flags = this.check(this.w.load_image(+raw));
    const pixels = new Float32Array(
      this.w.memory.buffer,
      this.w.pixels(),
      2048 * 2048,
    ).slice();
    return { full: !!(flags & 1), checked: !!(flags & 2), pixels };
  }

  solve(method) {
    if (!Number.isInteger(method) || method < 0 || method > 6)
      throw Error("bad_method");
    const result = this.check(this.w.solve(method));
    if (result) return { ok: false, failure: result, method };
    const a = this.values();
    if (a[0] !== 1 || a.length !== 96 + 13 * a[8] || !a.every(Number.isFinite))
      throw Error("bad_solution");
    return {
      ok: true,
      method,
      template: a[1],
      peaks: a[2],
      probes: a[3],
      anchors: a[4],
      proposals: a[5],
      trials: a[6],
      coarse: a[7],
      count: a[8],
      inliers: a[9],
      cells: a[10],
      margin: a[11],
      center: [a[12], a[13]],
      pairs: a[14],
      stars: a[15],
      logits: a.slice(16, 32),
      axes: a.slice(32, 41),
      coeff: a.slice(41, 83),
      initial: a.slice(83, 92),
      ties: a.slice(96),
    };
  }

  probes() {
    const n = this.check(this.w.probes());
    const a = this.values();
    if (a.length !== 20 * n) throw Error("bad_probes");
    return a;
  }

  sources() {
    const n = this.check(this.w.sources());
    const a = this.values();
    if (a.length !== 9 * n) throw Error("bad_sources");
    return a;
  }

  download(kind) {
    this.check(this.w.export_file(kind));
    return this.bytes();
  }
};
