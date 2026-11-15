'use strict';

(() => {
  const $ = id => document.getElementById(id);
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  const descriptions = [
    'PPIM reads local temporal fields and marks primitives active in the current window. HCF compacts selected records into the Active Buffer.',
    'The GPU shares active attributes across frame timestamps and generates a separate 3D mean and covariance for every frame.',
    'The GPU computes depth variation. PPIM classifies stability, and HCF separates the indices and sorting keys of stable and unstable primitives.',
    'Stable primitives are sorted once per window; unstable primitives are sorted per frame. The GPU merges their orders and aligns L2-sized batches using shared stable boundaries.',
    'The GPU loads one shared batch into L2 and renders across frames while HCF prepares the next batch in the other DRAM buffer. The two buffers then swap roles.',
  ];
  const names = ['Temporal Filtering and Compaction','Multi-Frame 3D Gaussian Generation','Depth Stability Classification','Sorting and Batch Scheduling','Batch Multi-Frame Rendering'];
  const phases = [
    ['Temporal fields','Activity selection','Active Map','Compaction'],
    ['Shared attributes','Frame timestamps','3D generation','Frame outputs'],
    ['Depth sequences','Depth variation','Classification','Reorganization'],
    ['Sorting inputs','Differentiated sorting','Per-frame merge','Shared batch boundaries'],
    ['Load A','Render A + pack B','Render A + pack B','Batch B ready','Load B','Render B + pack A','Render B + pack A','Batch A ready'],
  ];
  let selected = 0, phase = 0, width = 5, visible = false, running = !reduced.matches, timer = null;
  const token = (id,extra='') => `<span class="anim-token token-${id}" ${extra}>${id}</span>`;
  const frameName = index => index ? `t + ${index}` : 't';
  const frameStrip = () => `<div class="animation-frame-strip">${Array.from({length:width},(_,i)=>`<span>${frameName(i)}</span>`).join('')}</div>`;
  const title = () => `<div class="animation-heading"><h3>${names[selected]}</h3></div>`;

  function filtering() {
    const ids = ['A','B','E','F','C','G','D','H','u','I','v','J'];
    const intervals = [[-2,1],[0,5],[7,10],[-1,0],[1,3],[8,9],[0,6],[6,8],[1,7],[-3,-1],[1,4],[9,11]];
    const active = intervals.map(([start,end])=>start<width && end>0);
    return `${title()}${frameStrip()}
      <div class="filter-source anim-box"><div class="anim-label">Temporal fields</div><div class="record-grid">${active.map((value,i)=>`<div class="source-record ${value?'is-active':'is-inactive'}"><b>${ids[i]}</b><span class="record-life"><i style="left:${Math.max(0,intervals[i][0]+3)*5}%;width:${(intervals[i][1]-intervals[i][0])*6}%"></i></span></div>`).join('')}</div></div>
      <div class="filter-transfer"><span class="operator">PPIM</span><span class="moving-signal"></span><strong>Activity selection</strong></div>
      <div class="filter-map anim-box"><div class="anim-label">Active Map</div><div class="map-bits">${active.map(value=>`<span class="${value?'selected-bit':''}">${value?1:0}</span>`).join('')}</div></div>
      <div class="filter-transfer"><span class="operator hcf-operator">HCF</span><span class="moving-signal"></span><strong>Compaction</strong></div>
      <div class="filter-output anim-box"><div class="anim-label">Active Buffer</div><div class="packed-records">${active.map((value,i)=>value?`<span style="--i:${i}">${ids[i]}</span>`:'').join('')}</div></div>`;
  }

  function generation() {
    const pointColors = ['#d8aa62','#c8ac72','#bd9870','#a58961','#997ab7','#bd7e9e'];
    return `${title()}<div class="generation-source anim-box"><div class="anim-label">Active Buffer · shared attributes</div><div class="shared-attributes">${['A','B','C','D','u','v'].map(id=>token(id)).join('')}</div></div>
      <div class="generation-branches" style="--frames:${width}">${Array.from({length:width},(_,i)=>`<div><i style="--i:${i}"></i><span>${frameName(i)}</span></div>`).join('')}</div>
      <div class="generation-gpu"><div class="operator">GPU</div><div class="generated-frames" style="--frames:${width}">${Array.from({length:width},(_,f)=>`<div class="generated-frame" style="--f:${f}"><span>${frameName(f)}</span><div class="gaussian-field">${pointColors.map((color,g)=>`<i style="--x:${22+(g%2)*42+(f-2)*(g%2?3:-2)}%;--y:${20+Math.floor(g/2)*28+f*(g%2?-1:1)}%;--angle:${g*27+f*12}deg;--f:${f};--g:${g};background:${color}"></i>`).join('')}</div><b>μ · Σ</b></div>`).join('')}</div></div>
      <div class="generation-output"><span class="output-line"></span><strong>Frame-specific 3D Gaussians</strong></div>`;
  }

  function classification() {
    const sequences = [[25,26,25,26,26],[39,40,39,40,40],[54,54,53,54,54],[69,69,68,69,69],[32,47,18,60,61],[61,33,46,46,18]];
    const ids = ['A','B','C','D','u','v'];
    return `${title()}<div class="depth-input anim-box"><div class="anim-label">GPU · camera-space depth</div><div class="depth-axis"><span></span>${Array.from({length:width},(_,f)=>`<span>${frameName(f)}</span>`).join('')}<span></span></div>${ids.map((id,i)=>`<div class="depth-sequence ${i<4?'depth-stable':'depth-unstable'}">${token(id)}<div class="depth-samples" style="--frames:${width}">${sequences[i].slice(0,width).map((depth,f)=>`<div><i style="--depth:${depth}%;--i:${f}"></i></div>`).join('')}</div><b class="class-result">${i<4?'Stable':'Unstable'}</b></div>`).join('')}</div>
      <div class="classify-gate"><span class="operator">PPIM</span><strong>Stability threshold</strong><span class="threshold-flash">SS &gt; τ<sub>s</sub></span></div>
      <div class="metadata-hcf"><span class="operator hcf-operator">HCF</span></div><div class="metadata-paths"><div class="metadata-output stable-output anim-box"><div class="anim-label">Stable indices + keys</div><div>${token('A')}${token('B')}${token('C')}${token('D')}</div></div><div class="metadata-output unstable-output anim-box"><div class="anim-label">Unstable indices + keys</div><div>${token('u')}${token('v')}</div></div></div>`;
  }

  function sorting() {
    const orders = [ [['A','u','B'],['C','v','D']], [['A','v','B'],['u','C','D']], [['u','A','B'],['v','C','D']], [['A','B'],['v','C','u','D']], [['v','A','B'],['C','u','D']] ];
    return `${title()}<div class="sorting-inputs"><div class="stable-sort anim-box"><div class="anim-label">Stable · once per window</div><div class="sort-tokens">${['A','B','C','D'].map((id,i)=>token(id,`style="--from:${[1,3,2,0][i]};--to:${i}"`)).join('')}</div><span class="sort-key">Window-minimum depth</span></div><div class="unstable-sort anim-box"><div class="anim-label">Unstable · per frame</div><div class="unstable-frame-orders">${Array.from({length:width},(_,f)=>`<div><span>${frameName(f)}</span><div class="sort-tokens">${['u','v'].map((id,i)=>token(id,`style="--from:${i};--to:${orders[f].flat().filter(id=>id==='u'||id==='v').indexOf(id)}"`)).join('')}</div></div>`).join('')}</div></div></div>
      <div class="merge-connector"><span class="operator">GPU</span><strong>Merge</strong><i></i></div>
      <div class="merged-orders anim-box"><div class="anim-label">Per-frame render order</div>${orders.slice(0,width).map((batches,f)=>`<div class="merged-frame" style="--f:${f}"><span>${frameName(f)}</span>${batches.map((batch,b)=>`<div class="merge-batch batch-${b}">${batch.map(id=>token(id)).join('')}</div>`).join('')}</div>`).join('')}<div class="batch-labels"><span></span><strong>Batch A</strong><strong>Batch B</strong></div></div>`;
  }

  function rendering() {
    return `${title()}<div class="dram-buffers"><div class="dram-label">DRAM · Batch Buffers</div>${['A','B'].map(id=>`<div class="dram-buffer buffer-${id}"><div class="buffer-heading"><strong>Buffer ${id}</strong><span class="buffer-role"></span></div><div class="buffer-records">${Array.from({length:8},(_,i)=>`<i style="--i:${i}"></i>`).join('')}</div><div class="packing-track"><i></i></div></div>`).join('')}</div>
      <div class="buffer-transfer"><div class="buffer-path path-A"><i></i></div><div class="buffer-path path-B"><i></i></div></div>
      <div class="render-gpu anim-box"><div class="render-gpu-head"><span class="operator">GPU</span><div class="l2-batch"><strong>L2</strong><span id="current-batch">Batch A</span></div></div><div class="composite-frames" style="--frames:${width}">${Array.from({length:width},(_,f)=>`<div class="composite-frame"><span>${frameName(f)}</span><div class="composite-image"><i class="composite-layer layer-A"></i><i class="composite-layer layer-B"></i></div></div>`).join('')}</div><div class="render-action">Multi-frame compositing</div></div>`;
  }

  const views = [filtering,generation,classification,sorting,rendering];
  function updatePhase() {
    const panel=$('stage-animation');
    panel.dataset.phase=String(phase);
    panel.dataset.ready=String(phase>=3);
    const step=selected===4?Math.floor(phase/2):phase;
    $('animation-steps').querySelectorAll('span').forEach((element,i)=>element.classList.toggle('is-current',i===step));
    if(selected===4) {
      const reading=phase<4?'A':'B', preparing=reading==='A'?'B':'A';
      panel.dataset.reading=reading;
      const progress=(phase%4+1)/4;
      panel.querySelectorAll('.dram-buffer').forEach(buffer=>{
        const active=buffer.classList.contains(`buffer-${reading}`);
        buffer.classList.toggle('is-reading',active);
        buffer.classList.toggle('is-packing',!active);
        buffer.querySelector('.buffer-role').textContent=active?'GPU read':'HCF pack';
        buffer.style.setProperty('--fill',active?'100%':`${progress*100}%`);
        buffer.querySelectorAll('.buffer-records i').forEach((record,i)=>record.classList.toggle('is-filled',active||i<progress*8));
      });
      $('current-batch').textContent=`Batch ${reading}`;
      panel.querySelectorAll('.composite-frame').forEach((frame,i)=>{
        frame.classList.toggle('has-a',reading==='B'||i<progress*width);
        frame.classList.toggle('has-b',reading==='B'&&i<progress*width);
      });
    }
  }

  function buildView() {
    $('flow-visual').dataset.active=selected;
    $('stage-animation').className=`stage-animation animation-s${selected+1}`;
    $('stage-animation').setAttribute('aria-label',`${names[selected]} process illustration`);
    $('stage-animation').innerHTML=views[selected]();
    const labels=selected===4?['Load A','Render A / pack B','Load B','Render B / pack A']:phases[selected];
    $('animation-steps').innerHTML=labels.map(label=>`<span>${label}</span>`).join('');
    $('stage-number').textContent=`S${selected+1}`;
    $('stage-description').textContent=descriptions[selected];
    document.querySelectorAll('[data-stage]').forEach(button=>button.setAttribute('aria-pressed',Number(button.dataset.stage)===selected));
    updatePhase();
  }
  function advance() {phase=(phase+1)%phases[selected].length;updatePhase();}
  function syncTimer() {
    clearInterval(timer);timer=null;
    const play=running&&visible&&!document.hidden;
    $('flow-visual').classList.toggle('is-animating',play);
    $('flow-toggle').textContent=running?'Pause animation Ⅱ':'Play animation ▶';
    $('flow-toggle').setAttribute('aria-pressed',String(running));
    if(play)timer=setInterval(advance,1600);
  }
  document.querySelectorAll('[data-stage]').forEach(button=>button.addEventListener('click',()=>{selected=Number(button.dataset.stage);phase=0;buildView();syncTimer();}));
  $('flow-toggle').addEventListener('click',()=>{running=!running;syncTimer();});
  $('flow-step').addEventListener('click',()=>{running=false;advance();syncTimer();});
  $('window-width').addEventListener('input',()=>{width=Number($('window-width').value);$('window-value').value=`${width} frames`;phase=0;buildView();syncTimer();});
  document.addEventListener('visibilitychange',syncTimer);
  reduced.addEventListener('change',()=>{running=!reduced.matches;syncTimer();});
  new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;syncTimer();},{threshold:.15}).observe($('flow-visual'));
  buildView();syncTimer();
})();
