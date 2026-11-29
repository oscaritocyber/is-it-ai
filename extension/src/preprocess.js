// Exact port of training/views.py inference_views, including Pillow's antialiased bicubic resampling.
// The browser's own resize gives different pixels, and the thresholds would no longer hold.
// An image is {data: Uint8Array of RGB triples, width, height}.

export const SIZE = 256;
const PRECISION = 22;

// Python's round(): halves go to the even neighbour
export function pyRound(x) {
  const low = Math.floor(x);
  const rest = x - low;
  if (rest > 0.5) return low + 1;
  if (rest < 0.5) return low;
  return low % 2 === 0 ? low : low + 1;
}

function bicubic(x) {
  const a = -0.5;
  x = Math.abs(x);
  if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
  return 0;
}

// Pillow precompute_coeffs + normalize_coeffs_8bpc
function coefficients(inSize, in0, in1, outSize) {
  const scale = (in1 - in0) / outSize;
  const filterScale = Math.max(scale, 1);
  const support = 2 * filterScale;
  const width = Math.ceil(support) * 2 + 1;
  const first = new Int32Array(outSize);
  const count = new Int32Array(outSize);
  const weights = new Int32Array(outSize * width);
  const raw = new Float64Array(width);
  for (let o = 0; o < outSize; o++) {
    const center = in0 + (o + 0.5) * scale;
    const begin = Math.max(0, Math.trunc(center - support + 0.5));
    const length = Math.min(inSize, Math.trunc(center + support + 0.5)) - begin;
    let total = 0;
    for (let i = 0; i < length; i++) {
      raw[i] = bicubic((i + begin - center + 0.5) * (1 / filterScale));
      total += raw[i];
    }
    for (let i = 0; i < length; i++) {
      const w = (total !== 0 ? raw[i] / total : raw[i]) * (1 << PRECISION);
      weights[o * width + i] = Math.trunc(w < 0 ? w - 0.5 : w + 0.5);
    }
    first[o] = begin;
    count[o] = length;
  }
  return { first, count, weights, width };
}

const clip8 = (v) => {
  const x = v >> PRECISION;
  return x < 0 ? 0 : x > 255 ? 255 : x;
};

// image.resize((outW, outH), BICUBIC, box=[x0, y0, x1, y1])
export function resize(image, outW, outH, box = [0, 0, image.width, image.height]) {
  const { data, width } = image;
  const h = coefficients(image.width, box[0], box[2], outW);
  const v = coefficients(image.height, box[1], box[3], outH);
  const top = v.first[0];
  const rows = v.first[outH - 1] + v.count[outH - 1] - top;
  const half = 1 << (PRECISION - 1);

  const mid = new Uint8Array(rows * outW * 3);
  for (let y = 0; y < rows; y++) {
    const line = (y + top) * width * 3;
    for (let x = 0; x < outW; x++) {
      let r = half, g = half, b = half;
      const start = line + h.first[x] * 3;
      for (let i = 0; i < h.count[x]; i++) {
        const w = h.weights[x * h.width + i];
        r += data[start + i * 3] * w;
        g += data[start + i * 3 + 1] * w;
        b += data[start + i * 3 + 2] * w;
      }
      const to = (y * outW + x) * 3;
      mid[to] = clip8(r);
      mid[to + 1] = clip8(g);
      mid[to + 2] = clip8(b);
    }
  }

  const out = new Uint8Array(outW * outH * 3);
  const stride = outW * 3;
  for (let y = 0; y < outH; y++) {
    const begin = (v.first[y] - top) * stride;
    for (let k = 0; k < stride; k++) {
      let sum = half;
      for (let i = 0; i < v.count[y]; i++) sum += mid[begin + i * stride + k] * v.weights[y * v.width + i];
      out[y * stride + k] = clip8(sum);
    }
  }
  return { data: out, width: outW, height: outH };
}

function crop(image, x, y) {
  const out = new Uint8Array(SIZE * SIZE * 3);
  for (let row = 0; row < SIZE; row++) {
    const start = ((y + row) * image.width + x) * 3;
    out.set(image.data.subarray(start, start + SIZE * 3), row * SIZE * 3);
  }
  return out;
}

function atLeast(image) {
  const { width: w, height: h } = image;
  if (Math.min(w, h) >= SIZE) return image;
  const scale = SIZE / Math.min(w, h);
  return resize(image, Math.max(SIZE, pyRound(w * scale)), Math.max(SIZE, pyRound(h * scale)));
}

// -> {data: Uint8Array (n, 256, 256, 3), count: n}
export function inferenceViews(original) {
  const image = atLeast(original);
  const { width: w, height: h } = image;
  const side = Math.min(w, h);
  const long = Math.max(w, h);
  const squares = Math.max(1, Math.min(3, Math.ceil(long / side - 0.15)));
  const views = [];
  for (let i = 0; i < squares; i++) {
    const offset = pyRound((long - side) * (squares > 1 ? i / (squares - 1) : 0.5));
    const [x, y] = w >= h ? [offset, 0] : [0, offset];
    views.push(resize(image, SIZE, SIZE, [x, y, x + side, y + side]).data);
  }
  if (side >= 384) {
    for (const [fx, fy] of [[0.3, 0.3], [0.7, 0.3], [0.3, 0.7], [0.7, 0.7]]) {
      views.push(crop(image, pyRound((w - SIZE) * fx), pyRound((h - SIZE) * fy)));
    }
  }
  const data = new Uint8Array(views.length * SIZE * SIZE * 3);
  views.forEach((view, i) => data.set(view, i * SIZE * SIZE * 3));
  return { data, count: views.length };
}
