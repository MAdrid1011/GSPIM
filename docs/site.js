'use strict';

const scenes = [
  {key:'coffee_martini', name:'Coffee Martini', frames:300, psnr:[27.890,27.889], ssim:[.9166,.9166]},
  {key:'cook_spinach', name:'Cook Spinach', frames:300, psnr:[32.947,32.945], ssim:[.9561,.9560]},
  {key:'sear_steak', name:'Sear Steak', frames:300, psnr:[33.094,33.094], ssim:[.9627,.9627]},
  {key:'flame_steak', name:'Flame Steak', frames:300, psnr:[33.271,33.268], ssim:[.9614,.9614]},
  {key:'dance3', name:'Dance3', frames:300, psnr:[29.226,29.224], ssim:[.9063,.9063]},
  {key:'actor1_4', name:'Actor1_4', frames:200, psnr:[28.137,28.135], ssim:[.8449,.8449]},
];
// Paper ablation data, ordered as Dataflow / PIM only / Serial / Full.
const performance = [
  {name:'4DGS-1K', values:[
    [2.7163,3.6429,4.7996,6.4762], [2.6772,3.3870,4.6932,6.2797],
    [2.6360,3.2949,4.5370,6.0237], [2.6199,3.1255,4.3921,5.9167],
    [2.7667,3.3643,4.8573,7.7790], [2.8682,3.8440,4.8742,7.7451],
  ]},
  {name:'Ex4DGS', values:[
    [1.9992,3.0180,3.4039,4.0753], [1.8051,2.8779,3.1388,3.7597],
    [1.8041,2.8866,3.0991,3.7519], [1.8097,2.9097,3.1632,3.7752],
    [2.3651,3.8651,4.6829,6.1934], [2.1172,3.4810,4.2585,5.8404],
  ]},
  {name:'Anchored 4DGS', values:[
    [2.8856,3.0474,4.3000,5.0633], [2.4310,3.1271,4.0751,4.9612],
    [2.4432,3.0766,4.0180,4.8439], [2.4990,3.4274,4.1813,5.1476],
    [2.6841,2.5618,4.4494,5.8041], [2.5629,2.8339,3.7241,5.2927],
  ]},
];
const $ = id => document.getElementById(id);
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
const video = $('paired-video');
const canvas = $('comparison');
const context = canvas.getContext('2d');
let currentScene = scenes[3];
let wantsPlayback = !reducedMotion.matches;
let videoInView = true;

function drawComparison() {
  if (video.readyState < 2 || !video.videoWidth) return;
  const width = video.videoWidth / 2;
  const height = video.videoHeight;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
    $('viewer').style.aspectRatio = `${width} / ${height}`;
    $('viewer').classList.toggle('wide', width / height > 1.5);
  }
  const divider = Number($('comparison-split').value) / 100;
  context.drawImage(video, 0, 0, width, height, 0, 0, width, height);
  context.save();
  context.beginPath();
  context.rect(width * divider, 0, width * (1-divider), height);
  context.clip();
  context.drawImage(video, width, 0, width, height, 0, 0, width, height);
  context.restore();
  $('viewer').classList.add('ready');
  const frame = Math.min(currentScene.frames - 1, Math.floor(video.currentTime * 30 + .01));
  $('video-time').value = frame;
  $('frame-counter').value = `${String(frame + 1).padStart(3, '0')} / ${currentScene.frames}`;
}

function updatePlaybackButton() {
  $('video-toggle').textContent = video.paused ? '▶' : 'Ⅱ';
  $('video-toggle').setAttribute('aria-label', video.paused ? 'Play renderings' : 'Pause renderings');
}

async function playVideo() {
  if (!wantsPlayback || !videoInView || document.hidden) return;
  try { await video.play(); $('video-status').textContent = ''; }
  catch { $('video-status').textContent = 'Press play to view the synchronized renderings.'; }
  updatePlaybackButton();
}

function setScene(key) {
  currentScene = scenes.find(scene => scene.key === key);
  video.pause();
  $('viewer').classList.remove('ready');
  $('video-status').textContent = 'Loading synchronized renderings…';
  $('poster').src = `media/${key}-poster.jpg`;
  $('poster').alt = `GSPIM rendering of ${currentScene.name}`;
  $('viewer').style.aspectRatio = key === 'dance3' || key === 'actor1_4' ? '16 / 9' : '4 / 3';
  $('viewer').classList.toggle('wide', key === 'dance3' || key === 'actor1_4');
  canvas.setAttribute('aria-label', `Synchronized Baseline and GSPIM renderings of ${currentScene.name}`);
  $('video-time').max = currentScene.frames - 1;
  $('video-time').value = 0;
  $('frame-counter').value = `001 / ${currentScene.frames}`;
  $('demo-psnr').textContent = currentScene.psnr.map(v => v.toFixed(3)).join(' / ') + ' dB';
  $('demo-ssim').textContent = currentScene.ssim.map(v => v.toFixed(4)).join(' / ');
  document.querySelectorAll('[data-scene]').forEach(button => button.setAttribute('aria-pressed', button.dataset.scene === key));
  video.src = `media/${key}-paired.mp4`;
  video.load();
}

document.querySelectorAll('[data-scene]').forEach(button => button.addEventListener('click', () => setScene(button.dataset.scene)));
$('comparison-split').addEventListener('input', event => {
  $('split-line').style.left = `${event.target.value}%`;
  drawComparison();
});
$('video-toggle').addEventListener('click', () => {
  wantsPlayback = video.paused;
  if (wantsPlayback) playVideo(); else video.pause();
});
$('video-time').addEventListener('input', event => {
  wantsPlayback = false;
  video.pause();
  video.currentTime = Number(event.target.value) / 30;
});
video.addEventListener('loadeddata', () => { drawComparison(); $('video-status').textContent = ''; playVideo(); });
video.addEventListener('seeked', drawComparison);
video.addEventListener('play', updatePlaybackButton);
video.addEventListener('pause', updatePlaybackButton);
video.addEventListener('error', () => { $('video-status').textContent = 'The video could not load. Choose another scene or reload the page.'; });
if ('requestVideoFrameCallback' in video) {
  const onFrame = () => { drawComparison(); video.requestVideoFrameCallback(onFrame); };
  video.requestVideoFrameCallback(onFrame);
} else {
  const onFrame = () => { if (!video.paused) drawComparison(); requestAnimationFrame(onFrame); };
  requestAnimationFrame(onFrame);
}
new IntersectionObserver(entries => {
  videoInView = entries[0].isIntersecting;
  if (videoInView) playVideo(); else video.pause();
}, {threshold:.1}).observe($('viewer'));
document.addEventListener('visibilitychange', () => { if (document.hidden) video.pause(); else playVideo(); });
setScene('flame_steak');

const stageDescriptions = [
  'PPIM reads local temporal fields and marks primitives active in the current window. HCF packs selected records into a contiguous Active Buffer before the GPU loads complete attributes.',
  'The GPU reuses the Active Buffer across frame timestamps to generate each frame’s 3D means and covariances. Representation-specific inputs become a common multi-frame 3D Gaussian format.',
  'The GPU computes depth variation, PPIM classifies stability, and HCF reorganizes indices and sorting keys into stable and unstable sets. Source attributes and per-frame geometry stay in their original regions.',
  'The GPU sorts stable primitives once using window-minimum depth, sorts unstable primitives per frame, and merges the lists. Shared stable boundaries align batches that fit in L2, with a local render order for each frame.',
  'One load of the shared attribute batch serves every frame in the window. The GPU composites in each frame’s local order while HCF prepares the next batch in the other DRAM buffer.',
];
let stage = 0;
let stageTimer = null;
function setStage(index) {
  stage = index;
  $('flow-visual').dataset.active = index;
  $('stage-number').textContent = `S${index + 1}`;
  $('stage-description').textContent = stageDescriptions[index];
  document.querySelectorAll('[data-stage]').forEach(button => button.setAttribute('aria-pressed', Number(button.dataset.stage) === index));
}
function stopStages() {
  clearInterval(stageTimer);
  stageTimer = null;
  $('flow-toggle').textContent = 'Play stages ▶';
  $('flow-toggle').setAttribute('aria-pressed', 'false');
  $('flow-visual').classList.remove('playing');
}
$('flow-toggle').addEventListener('click', () => {
  if (stageTimer) { stopStages(); return; }
  stageTimer = setInterval(() => setStage((stage + 1) % 5), 3200);
  $('flow-toggle').textContent = 'Pause stages Ⅱ';
  $('flow-toggle').setAttribute('aria-pressed', 'true');
  $('flow-visual').classList.add('playing');
});
document.querySelectorAll('[data-stage]').forEach(button => button.addEventListener('click', () => { stopStages(); setStage(Number(button.dataset.stage)); }));
document.querySelector('.primitive-pool').innerHTML = '<i></i>'.repeat(21);
document.querySelector('.packed-pool').innerHTML = '<i></i>'.repeat(14);
function setWindow() {
  const width = Number($('window-width').value);
  $('window-value').value = `${width} frames`;
  $('frame-strip').innerHTML = Array.from({length:width}, (_, i) => `<div><i></i>t${i ? ` + ${i}` : ''}</div>`).join('');
  $('render-frames').innerHTML = Array.from({length:width}, (_, i) => `<span>Frame ${i+1}</span>`).join('');
}
$('window-width').addEventListener('input', setWindow);
setWindow();
new IntersectionObserver(entries => { if (!entries[0].isIntersecting) stopStages(); }).observe($('flow-visual'));

const colors = ['#b0a6d5','#8dbab0','#e9c58e','#5b538e'];
const configNames = ['Dataflow only','PIM only','Dataflow + PIM, serial','Full GSPIM'];
const geomean = values => Math.exp(values.reduce((sum, value) => sum + Math.log(value), 0) / values.length);
let selectedModel = 0;
function drawChart() {
  const model = performance[selectedModel];
  const compact = window.matchMedia('(max-width:600px)').matches;
  const width = compact ? 640 : 1000;
  const height = compact ? 650 : 390;
  let content = `<svg viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="chart-title chart-description"><title id="chart-title">${model.name} speedup by scene</title><desc id="chart-description">Four configurations over six scenes; the GPU baseline is one. Exact values are in the table below.</desc>`;
  if (compact) {
    const x = 142, plotWidth = 456;
    for (let tick=0; tick<=8; tick+=2) {
      const lineX = x + tick/8*plotWidth;
      content += `<line x1="${lineX}" y1="25" x2="${lineX}" y2="611" stroke="#eeedf2"/><text x="${lineX}" y="635" text-anchor="middle" fill="#8b8795" font-size="14">${tick}×</text>`;
    }
    content += `<line x1="${x+plotWidth/8}" y1="25" x2="${x+plotWidth/8}" y2="611" stroke="#bfbacb" stroke-dasharray="3 4"/>`;
    model.values.forEach((row, sceneIndex) => {
      const top = 28 + sceneIndex*98;
      const words = scenes[sceneIndex].name.split(' ');
      content += `<text x="125" y="${top+31}" fill="#635f70" text-anchor="end" font-size="15">${words[0]}${words.length>1 ? `<tspan x="125" dy="19">${words.slice(1).join(' ')}</tspan>` : ''}</text>`;
      row.forEach((value, config) => {
        const barWidth = value/8*plotWidth;
        const barY = top+config*18;
        content += `<rect x="${x}" y="${barY}" width="${barWidth}" height="13" rx="2" fill="${colors[config]}"><title>${scenes[sceneIndex].name}, ${configNames[config]}: ${value.toFixed(4)}×</title></rect>`;
        if (config===3) content += `<text x="${x+barWidth+7}" y="${barY+12}" fill="#5b538e" font-size="13" font-weight="600">${value.toFixed(2)}×</text>`;
      });
    });
  } else {
    const bottom=333, plotHeight=290, left=47;
    for (let tick=0;tick<=8;tick+=2) {
      const y=bottom-tick/8*plotHeight;
      content += `<line x1="${left}" y1="${y}" x2="977" y2="${y}" stroke="#eeedf2"/><text x="32" y="${y+4}" text-anchor="end" fill="#8b8795" font-size="11">${tick}×</text>`;
    }
    const baseline=bottom-plotHeight/8;
    content += `<line x1="${left}" y1="${baseline}" x2="977" y2="${baseline}" stroke="#bbb5c6" stroke-dasharray="3 4"/><text x="48" y="${baseline-6}" fill="#9993a3" font-size="9">GPU baseline</text>`;
    model.values.forEach((row, sceneIndex) => {
      const x = 69 + sceneIndex*154;
      row.forEach((value, config) => {
        const barHeight=value/8*plotHeight;
        const barX=x+config*27;
        content += `<rect x="${barX}" y="${bottom-barHeight}" width="22" height="${barHeight}" rx="3" fill="${colors[config]}"><title>${scenes[sceneIndex].name}, ${configNames[config]}: ${value.toFixed(4)}×</title></rect>`;
        if (config===3) content += `<text x="${barX+11}" y="${bottom-barHeight-9}" text-anchor="middle" fill="#5b538e" font-size="12" font-weight="600">${value.toFixed(2)}×</text>`;
      });
      content += `<text x="${x+51}" y="359" text-anchor="middle" fill="#777180" font-size="11">${scenes[sceneIndex].name}</text>`;
    });
  }
  $('performance-chart').innerHTML = content + '</svg>';
  $('performance-chart').setAttribute('aria-label', `${model.name} speedup by scene`);
  $('model-mean').innerHTML = `${geomean(model.values.map(row => row[3])).toFixed(2)}× <small>Full GSPIM geomean</small>`;
}
document.querySelectorAll('[data-model]').forEach(button => button.addEventListener('click', () => {
  selectedModel = Number(button.dataset.model);
  document.querySelectorAll('[data-model]').forEach(item => item.setAttribute('aria-pressed', item === button));
  drawChart();
}));
$('results-body').innerHTML = performance.map(model => model.values.map((row, index) => `<tr${index===0 ? ' class="model-divider"' : ''}><td>${model.name}</td><th scope="row">${scenes[index].name}</th>${row.map(value => `<td>${value.toFixed(4)}×</td>`).join('')}</tr>`).join('')).join('');
drawChart();
window.matchMedia('(max-width:600px)').addEventListener('change', drawChart);
$('copy-citation').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText($('bibtex').textContent);
    $('copy-status').textContent = 'BibTeX copied.';
    $('copy-citation').textContent = 'Copied ✓';
    setTimeout(() => { $('copy-citation').textContent = 'Copy BibTeX'; }, 2500);
  } catch {
    const range = document.createRange();
    range.selectNodeContents($('bibtex'));
    const selection = window.getSelection();
    selection.removeAllRanges(); selection.addRange(range);
    $('copy-status').textContent = 'Citation selected. Press Ctrl+C or ⌘C to copy.';
  }
});
