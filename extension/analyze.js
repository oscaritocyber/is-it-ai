import { analyze, ready } from './src/detector.js';

const $ = (id) => document.getElementById(id);
let latest = 0;

async function run(blob) {
  const turn = ++latest;
  $('result').hidden = true;
  URL.revokeObjectURL($('preview').src);
  $('preview').src = URL.createObjectURL(blob);
  $('preview').hidden = false;
  try {
    $('status').textContent = 'Loading the model…';
    await ready();
    const r = await analyze(blob, (i, n) => {
      if (turn === latest) $('status').textContent = `Analyzing: view ${i + 1} of ${n}…`;
    });
    if (turn === latest) show(r);
  } catch (error) {
    console.error(error);
    if (turn === latest) $('status').textContent = `Could not analyze it: ${error.message}`;
  }
}

function show(r) {
  $('status').textContent = '';
  $('result').hidden = false;
  $('result').className = r.ai ? 'ai' : 'ok';
  $('verdict').textContent = r.ai ? 'Probably AI-generated' : 'No signs of AI';
  $('why').textContent = !r.ai ? 'This does not mean it is authentic: some AI images are not detected.'
    : r.byModel && r.byPeak ? 'Flagged by both the model and a periodic pattern in the pixels.'
      : r.byModel ? 'Flagged by the model.'
        : 'Flagged only by a periodic pattern in the pixels; the model alone does not flag it.';
  const number = (v) => v.toFixed(2);
  const rows = [
    ['Size', `${r.width} × ${r.height}`],
    ['Model score', `${number(r.score)} (flags from ${number(r.settings.model_threshold)})`],
    ['2 px pattern', r.peak === null ? 'not measured (short side under 512 px, or a flat image)'
      : `${number(r.peak)} (flags from ${number(r.settings.peak_threshold)})`],
    ['Views', String(r.views)],
    ['Computed on', `${r.backend}, ${number(r.seconds)} s`],
  ];
  $('details').replaceChildren(...rows.flatMap(([name, value]) => {
    const dt = document.createElement('dt');
    const dd = document.createElement('dd');
    dt.textContent = name;
    dd.textContent = value;
    return [dt, dd];
  }));
}

$('file').addEventListener('change', (event) => event.target.files[0] && run(event.target.files[0]));
for (const type of ['dragover', 'dragleave', 'drop']) {
  document.addEventListener(type, (event) => {
    event.preventDefault();
    $('drop').classList.toggle('over', type === 'dragover');
    if (type === 'drop' && event.dataTransfer.files[0]) run(event.dataTransfer.files[0]);
  });
}
document.addEventListener('paste', (event) => {
  const file = [...event.clipboardData.files].find((f) => f.type.startsWith('image/'));
  if (file) run(file);
});

// opened from the context menu: fetch the picture the page is showing (from the cache when possible)
const job = new URLSearchParams(location.search).get('job');
if (job) {
  const url = (await chrome.storage.session.get(job))[job];
  try {
    $('status').textContent = 'Downloading the image…';
    const response = await fetch(url, { cache: 'force-cache', credentials: 'include' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    await run(await response.blob());
  } catch (error) {
    console.error(error);
    $('status').textContent = 'Could not download that image. Save it and drop it here.';
  }
}
