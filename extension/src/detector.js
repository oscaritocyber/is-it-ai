// Decode -> views -> ONNX model -> decision. Everything runs on the user's machine.
import * as ort from '../ort/ort.webgpu.min.mjs';
import { inferenceViews, SIZE } from './preprocess.js';
import { peakStrength } from './spectral.js';

ort.env.wasm.wasmPaths = new URL('../ort/', import.meta.url).href;
ort.env.logLevel = 'error';                               // its placement warnings are harmless noise
// threads need a cross-origin isolated page (see manifest.json); half the logical cores, at most 8
const THREADS = globalThis.crossOriginIsolated
  ? Math.min(8, Math.max(1, Math.floor((navigator.hardwareConcurrency || 2) / 2))) : 1;
ort.env.wasm.numThreads = THREADS;

let loading = null;

// -> name of a real GPU usable through WebGPU, or null (no WebGPU, or only a software emulation)
async function gpuName() {
  try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) return null;
    const info = adapter.info ?? {};
    if (info.isFallbackAdapter ?? adapter.isFallbackAdapter) return null;
    return info.description || [info.vendor, info.architecture].filter(Boolean).join(' ') || 'unknown GPU';
  } catch (error) {
    console.warn('WebGPU probe failed', error);
    return null;
  }
}

async function useCpu(state) {
  state.session = await ort.InferenceSession.create(state.model.slice(0), { executionProviders: ['wasm'] });
  state.gpu = false;
  state.backend = `CPU (WebAssembly, ${THREADS} ${THREADS === 1 ? 'thread' : 'threads'})`;
}

async function load() {
  const settings = await (await fetch(new URL('../model/detector.json', import.meta.url))).json();
  const model = await (await fetch(new URL('../model/model.onnx', import.meta.url))).arrayBuffer();
  const state = { settings, model, session: null, gpu: false, backend: '' };
  const name = await gpuName();
  if (name) {
    try {
      state.session = await ort.InferenceSession.create(model.slice(0),
        { executionProviders: ['webgpu'], logSeverityLevel: 3 });
      state.gpu = true;
      state.backend = `GPU (WebGPU: ${name})`;
      return state;
    } catch (error) {
      console.warn('WebGPU unavailable, using the CPU', error);
    }
  }
  await useCpu(state);
  return state;
}

export function ready() {
  if (!loading) {
    loading = load();
    loading.catch(() => { loading = null; });              // a failed load may be tried again
  }
  return loading;
}

// mean logit over the views; one view at a time: little memory, visible progress
async function meanLogit(session, views, progress) {
  let sum = 0;
  const each = SIZE * SIZE * 3;
  for (let i = 0; i < views.count; i++) {
    progress(i, views.count);
    await new Promise((resolve) => setTimeout(resolve));
    const input = new ort.Tensor('uint8', views.data.slice(i * each, (i + 1) * each), [1, SIZE, SIZE, 3]);
    const { logits } = await session.run({ views: input });
    sum += logits.data[0];
  }
  const mean = sum / views.count;
  if (!Number.isFinite(mean)) throw new Error('The model returned an invalid number.');
  return mean;
}

// Blob -> {data: RGB, width, height}: EXIF rotation applied, transparency over white, no colour management
export async function decode(blob) {
  const bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image', colorSpaceConversion: 'none' });
  const { width, height } = bitmap;
  if (width * height > 60e6) throw new Error('The image is too large (more than 60 megapixels).');
  const context = new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true });
  context.fillStyle = 'white';
  context.fillRect(0, 0, width, height);
  context.drawImage(bitmap, 0, 0);
  bitmap.close();
  const rgba = context.getImageData(0, 0, width, height).data;
  const data = new Uint8Array(width * height * 3);
  for (let i = 0; i < width * height; i++) {
    data[i * 3] = rgba[i * 4];
    data[i * 3 + 1] = rgba[i * 4 + 1];
    data[i * 3 + 2] = rgba[i * 4 + 2];
  }
  return { data, width, height };
}

export async function analyze(blob, progress = () => {}) {
  const state = await ready();
  const { settings } = state;
  const started = performance.now();
  const image = await decode(blob);
  const views = inferenceViews(image);

  let score;
  try {
    score = await meanLogit(state.session, views, progress);
  } catch (error) {
    if (!state.gpu) throw error;
    console.warn('The GPU failed during the analysis, repeating on the CPU', error);
    await useCpu(state);                                   // stays on the CPU until the window is closed
    score = await meanLogit(state.session, views, progress);
  }
  const peak = peakStrength(image);

  const byModel = score >= settings.model_threshold;
  const byPeak = peak !== null && peak >= settings.peak_threshold;
  return {
    ai: byModel || byPeak,
    byModel,
    byPeak,
    score,
    peak,
    settings,
    backend: state.backend,
    width: image.width,
    height: image.height,
    views: views.count,
    seconds: (performance.now() - started) / 1000,
  };
}
