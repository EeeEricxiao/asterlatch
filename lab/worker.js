/* One worker owns the Wasm instance. All decoded local files stay here or on
 * the canvas thread. Closed-over catalog and sample never come from a user upload. */
"use strict";
let engine, sample;
let queue = Promise.resolve();

async function unbundle(bytes) {
  const n = 2048 * 2048;
  // Stream directly from memory. Some file-scheme WebKit workers cannot
  // read a Blob URL or back a Blob stream with temporary storage.
  const src = new Uint8Array(bytes);
  let pos = 0;
  const input = new ReadableStream({
    pull(control) {
      if (pos >= src.length) {
        control.close();
        return;
      }
      control.enqueue(src.subarray(pos, pos + 65536));
      pos += 65536;
    },
  });
  const reader = input.pipeThrough(new DecompressionStream("gzip")).getReader();
  const p = new Uint8Array(n * 4);
  let size = 0;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    if (size + value.length > p.length) {
      await reader.cancel();
      throw Error("sample_size");
    }
    p.set(value, size);
    size += value.length;
  }
  if (size !== p.length) throw Error("sample_size");
  const out = new Uint8Array(p.length);
  for (let j = 0; j < 4; j++) {
    const base = j * n;
    for (let i = 0; i < n; i++) out[4 * i + j] = p[base + i];
  }
  return out;
}

function emit(reply, values = []) {
  self.postMessage(
    reply,
    values.map((a) => a.buffer),
  );
}

async function processTask(task) {
  const { type, id } = task;
  const answer = (data) => ({ type, id, ...data });
  const start = performance.now();
  if (type === "init") {
    engine = await AsterEngine.create(task.module, task.catalog);
    emit(answer({ ms: performance.now() - start, max: engine.max }));
    return;
  }
  if (!engine) throw Error("missing_engine");
  if (type === "sample" || type === "file") {
    if (type === "sample" && !sample) sample = await unbundle(task.example);
    const bytes = type === "sample" ? sample : new Uint8Array(task.input);
    const image = engine.load(bytes, type === "sample" || task.raw);
    emit(answer(image), [image.pixels]);
    return;
  }
  if (type === "solve") {
    const report = engine.solve(task.method);
    emit(
      answer({ report, ms: performance.now() - start }),
      report.ok ? [report.ties] : [],
    );
    return;
  }
  if (type === "probes" || type === "sources") {
    const values = type === "sources" ? engine.sources() : engine.probes();
    emit(answer({ values, ms: performance.now() - start }), [values]);
    return;
  }
  if (type === "download") {
    const values = engine.download(task.kind);
    emit(answer({ values, kind: task.kind }), [values]);
    return;
  }
  throw Error("unknown_request");
}
self.onmessage = ({ data }) => {
  queue = queue
    .then(() => processTask(data))
    .catch((e) => {
      emit({ id: data.id, type: data.type, error: String(e.message || e) });
    });
};
