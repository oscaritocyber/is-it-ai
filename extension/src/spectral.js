// Port of spectral.peak_strength. Only the two Nyquist peaks and their 5x5 neighbourhoods are needed, so those
// few DFT bins are computed directly (the total power follows from Parseval) instead of a full 2D FFT.

const N = 512;
const HALF = N / 2;
const CROPS = [[0.25, 0.25], [0.25, 0.75], [0.75, 0.25], [0.75, 0.75]];   // (fy, fx)

const KERNEL = (() => {
  const k = Array.from({ length: 9 }, (_, i) => Math.exp(-((i - 4) ** 2) / 2));
  const total = k.reduce((a, b) => a + b, 0);
  return Float64Array.from(k, (v) => v / total);
})();
const HANN = Float64Array.from({ length: N }, (_, n) => 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / (N - 1)));
const COS = Float64Array.from({ length: N }, (_, n) => Math.cos((-2 * Math.PI * n) / N));
const SIN = Float64Array.from({ length: N }, (_, n) => Math.sin((-2 * Math.PI * n) / N));

const reflect = (i) => (i < 0 ? -i : i >= N ? 2 * N - 2 - i : i);          // cv2 BORDER_REFLECT_101

// windowed, clipped high-pass of one crop of the grey image
function residual(gray, width, x0, y0) {
  const crop = new Float32Array(N * N);
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) crop[y * N + x] = gray[(y0 + y) * width + x0 + x];
  }
  const mid = new Float32Array(N * N);
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      let sum = 0;
      for (let k = 0; k < 9; k++) sum += KERNEL[k] * crop[y * N + reflect(x + k - 4)];
      mid[y * N + x] = sum;
    }
  }
  const out = new Float64Array(N * N);
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      let blur = 0;
      for (let k = 0; k < 9; k++) blur += KERNEL[k] * mid[reflect(y + k - 4) * N + x];
      const high = Math.max(-12, Math.min(12, crop[y * N + x] - Math.fround(blur)));
      out[y * N + x] = high * HANN[y] * HANN[x];
    }
  }
  return out;
}

// |DFT|^2 of the (rows fy, columns fx) bins -> Float64Array [fy][fx]
function bins(r, fys, fxs) {
  const out = new Float64Array(fys.length * fxs.length);
  const re = new Float64Array(N);
  const im = new Float64Array(N);
  fxs.forEach((fx, j) => {
    for (let y = 0; y < N; y++) {
      let a = 0, b = 0;
      for (let x = 0; x < N; x++) {
        const t = (fx * x) % N;
        a += r[y * N + x] * COS[t];
        b += r[y * N + x] * SIN[t];
      }
      re[y] = a;
      im[y] = b;
    }
    fys.forEach((fy, i) => {
      let a = 0, b = 0;
      for (let y = 0; y < N; y++) {
        const t = (fy * y) % N;
        a += re[y] * COS[t] - im[y] * SIN[t];
        b += re[y] * SIN[t] + im[y] * COS[t];
      }
      out[i * fxs.length + j] = a * a + b * b;
    });
  });
  return out;
}

// image -> number, or null if smaller than 512 px or flat
export function peakStrength(image) {
  const { data, width, height } = image;
  if (Math.min(width, height) < N) return null;
  const gray = new Uint8Array(width * height);                              // PIL convert('L')
  for (let i = 0; i < gray.length; i++) {
    gray[i] = (data[i * 3] * 19595 + data[i * 3 + 1] * 38470 + data[i * 3 + 2] * 7471 + 0x8000) >> 16;
  }

  // positions in the fftshift-ed spectrum: the 5x5 median replicates its border, as cv2.medianBlur does
  const clamp = (i) => Math.max(0, Math.min(N - 1, i));
  const unshift = (i) => (i + HALF) % N;
  const around = [-2, -1, 0, 1, 2];
  const points = [[HALF, 0], [0, HALF]].map(([row, col]) => ({
    rows: around.map((d) => unshift(clamp(row + d))),
    cols: around.map((d) => unshift(clamp(col + d))),
  }));

  const sums = points.map(() => new Float64Array(25));
  for (const [fy, fx] of CROPS) {
    const y0 = Math.floor(Math.trunc((height - N) * fy) / 16) * 16;
    const x0 = Math.floor(Math.trunc((width - N) * fx) / 16) * 16;
    const r = residual(gray, width, x0, y0);
    let energy = 0;
    for (let i = 0; i < r.length; i++) energy += r[i] * r[i];
    if (!(energy > 0)) return null;
    const total = energy * N * N;
    points.forEach((p, k) => {
      const rows = [...new Set(p.rows)];
      const cols = [...new Set(p.cols)];
      const power = bins(r, rows, cols);
      p.rows.forEach((row, i) => p.cols.forEach((col, j) => {
        sums[k][i * 5 + j] += power[rows.indexOf(row) * cols.length + cols.indexOf(col)] / total;
      }));
    });
  }

  let excess = 0;
  for (const sum of sums) {
    const values = Array.from(sum, (v) => Math.fround(Math.log(v / CROPS.length + 1e-20)));
    const median = [...values].sort((a, b) => a - b)[12];
    excess += values[12] - median;
  }
  return excess / 2;
}
