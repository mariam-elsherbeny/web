// The same CNN as model.py, written by hand: conv, ReLU, max-pool, dense, softmax.
const W = {};
for (const [k, v] of Object.entries(MODEL.weights)) {
  const bytes = Uint8Array.from(atob(v.data), c => c.charCodeAt(0));
  W[k] = new Float32Array(bytes.buffer);
}

function convReluPool(x, size, inC, outC, w, b) {
  const half = size / 2, out = new Float32Array(outC * half * half);
  for (let o = 0; o < outC; o++)
    for (let r = 0; r < size; r++)
      for (let c = 0; c < size; c++) {
        let s = b[o];
        for (let i = 0; i < inC; i++)
          for (let dr = -1; dr <= 1; dr++)
            for (let dc = -1; dc <= 1; dc++) {
              const y = r + dr, z = c + dc;
              if (y >= 0 && y < size && z >= 0 && z < size)
                s += x[(i * size + y) * size + z] * w[((o * inC + i) * 3 + dr + 1) * 3 + dc + 1];
            }
        const j = (o * half + (r >> 1)) * half + (c >> 1);  // ReLU output is >= 0,
        if (s > out[j]) out[j] = s;                          // so this is ReLU + max-pool
      }
  return out;
}

function dense(x, w, b) {
  return Array.from(b, (bias, o) => x.reduce((s, v, i) => s + v * w[o * x.length + i], bias));
}

function predict(pixels) {  // 784 values between 0 and 1
  let x = convReluPool(pixels, 28, 1, 32, W["0.weight"], W["0.bias"]);
  x = convReluPool(x, 14, 32, 64, W["3.weight"], W["3.bias"]);
  const h = dense(x, W["8.weight"], W["8.bias"]).map(v => Math.max(0, v));
  const z = dense(h, W["10.weight"], W["10.bias"]);
  const max = Math.max(...z), e = z.map(v => Math.exp(v - max));
  const sum = e.reduce((a, v) => a + v);
  return e.map(v => v / sum);
}
