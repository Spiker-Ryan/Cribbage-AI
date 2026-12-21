// The exported nets: plain multilayer perceptrons, ReLU between layers.
// Weights arrive as float32 in PyTorch's (out, in) layout; the first layer
// is also kept transposed, because inputs are mostly zeros and adding up
// the columns of the few that are not is far cheaper than multiplying.

export class Net {
  constructor(name, layers, buffer) {
    this.name = name;
    const all = new Float32Array(buffer);
    this.layers = layers.map((l) => ({
      in: l.in,
      out: l.out,
      w: all.subarray(l.weight, l.weight + l.in * l.out),
      b: all.subarray(l.bias, l.bias + l.out),
    }));
    const first = this.layers[0];
    this.width = first.in;
    this.firstT = new Float32Array(first.in * first.out);
    for (let o = 0; o < first.out; o++)
      for (let i = 0; i < first.in; i++) this.firstT[i * first.out + o] = first.w[o * first.in + i];
    // later layers input-major too: after a ReLU most inputs are zero, and
    // only the columns of the rest need adding
    for (const l of this.layers.slice(1)) {
      l.wT = new Float32Array(l.in * l.out);
      for (let o = 0; o < l.out; o++)
        for (let i = 0; i < l.in; i++) l.wT[i * l.out + o] = l.w[o * l.in + i];
    }
    this.scratch = this.layers.map((l) => new Float64Array(l.out));
  }

  // first layer before its ReLU, from a sparse input: indices and values
  firstLayer(idx, val, n, into) {
    const { out, b } = this.layers[0];
    for (let o = 0; o < out; o++) into[o] = b[o];
    for (let j = 0; j < n; j++) {
      const v = val[j], at = idx[j] * out;
      for (let o = 0; o < out; o++) into[o] += v * this.firstT[at + o];
    }
    return into;
  }

  // the rest of the net from the first layer's pre-activations. capture
  // collects every layer after its ReLU.
  rest(pre, capture) {
    let h = this.scratch[0];
    for (let o = 0; o < h.length; o++) h[o] = pre[o] > 0 ? pre[o] : 0;
    if (capture) capture.push(Float32Array.from(h));
    for (let l = 1; l < this.layers.length; l++) {
      const { in: n, out, wT, b } = this.layers[l];
      const next = this.scratch[l];
      for (let o = 0; o < out; o++) next[o] = b[o];
      for (let i = 0; i < n; i++) {
        const v = h[i];
        if (v === 0) continue;
        const at = i * out;
        for (let o = 0; o < out; o++) next[o] += v * wT[at + o];
      }
      if (l < this.layers.length - 1) for (let o = 0; o < out; o++) if (next[o] < 0) next[o] = 0;
      h = next;
      if (capture) capture.push(Float32Array.from(h));
    }
    return h;
  }

  // a dense input vector -> outputs
  forward(x, capture) {
    const idx = [], val = [];
    for (let i = 0; i < x.length; i++) if (x[i] !== 0) { idx.push(i); val.push(x[i]); }
    const pre = this.firstLayer(idx, val, idx.length, new Float64Array(this.layers[0].out));
    return Array.from(this.rest(pre, capture));
  }
}

// models/manifest.json and the files it names. read(file) -> ArrayBuffer.
export async function loadModels(read) {
  const manifest = JSON.parse(new TextDecoder().decode(await read('manifest.json')));
  const nets = {};
  for (const [name, spec] of Object.entries(manifest.nets))
    nets[name] = new Net(name, spec.layers, await read(spec.file));
  const table = new Float32Array(await read(manifest.table.file));
  return { manifest, nets, table, size: manifest.table.size };
}
