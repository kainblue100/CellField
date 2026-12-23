/* CellField static tri-pane viewer (GitHub Pages) — no server. */
(() => {
  let HE_W = 9852, HE_H = 23711;
  let SID = 1;
  const SECTIONS = [1,21,41,61,71,81,101,121,141,161,181,201,211,221,241,261,281];
  const CT_COLORS = {"Malignant cell":"#dc2626","Normal epithelial":"#a855f7","T cell":"#22c55e","Macrophage/Monocyte":"#f97316","B cell":"#3b82f6","NK cell":"#06b6d4","Endothelial cell":"#ef4444","Plasma cell":"#ec4899","cDC":"#84cc16","Stromal":"#eab308","Mast cell":"#f59e0b","Neutrophils":"#64748b","pDC":"#14b8a6","unannotated":"#9ca3af"};

  const heCanvas = document.getElementById("heCanvas");
  const cellCanvas = document.getElementById("cellCanvas");
  const overlayCanvas = document.getElementById("overlayCanvas");
  const heCtx = heCanvas.getContext("2d", { alpha: false });
  const cellCtx = cellCanvas.getContext("2d", { alpha: false });
  const overlayCtx = overlayCanvas.getContext("2d", { alpha: false });
  const statusEl = document.getElementById("status");
  const sliceSelect = document.getElementById("sliceSelect");
  const fitBtn = document.getElementById("fitBtn");
  const colorMode = document.getElementById("colorMode");
  const geneSelect = document.getElementById("geneSelect");
  const proteinSelect = document.getElementById("proteinSelect");
  const heatmapImg = document.getElementById("heatmapImg");

  let meta = null;
  let allCells = null;   // {x:Float32Array, y:Float32Array, r:Float32Array, code:Int32Array, conf:Float32Array}
  let viewCells = [];    // filtered [{x,y,r,label,color}]
  let polyBuf = null;    // Uint8Array: per cell, uint8 n then n*(int8 dx,int8 dy)
  let polyOff = null;    // Int32Array, record start per cell (same order as allCells)
  let polyN = 0;         // how many cells actually carry a contour
  let contoursOnly = false;
  let nucBuf = null, nucOff = null, nucX = null, nucY = null, nucLab = null, nucGrid = null;
  let nucFmt = 0;   // 0 = uint16 anchors (old), 1 = int32 quarter-px anchors
  let showNuclei = false;  // opt-in: the all-nuclei layer includes weakly stained nuclei
  let cam = { x: HE_W/2, y: HE_H/2, scale: 0.5 };
  let heTiles = new Map();
  let inflight = new Map();
  let drag = null;
  let redrawQueued = false;

  function clusterColor(label){ return CT_COLORS[label] || "#9ca3af"; }
  function setStatus(m){ statusEl.textContent = m; }

  function resize() {
    for (const c of [heCanvas, cellCanvas, overlayCanvas]) {
      const r = c.parentElement.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      c.width = Math.max(1, Math.floor(r.width * dpr));
      c.height = Math.max(1, Math.floor(r.height * dpr));
      c.style.width = `${r.width}px`; c.style.height = `${r.height}px`;
    }
    queueRedraw();
  }
  function fit() {
    const r = heCanvas.getBoundingClientRect();
    cam.scale = Math.min(r.width/HE_W, r.height/HE_H) * 0.98;
    cam.x = HE_W/2; cam.y = HE_H/2;
    queueRedraw();
  }
  function screenToWorld(sx, sy, canvas) {
    const dpr = window.devicePixelRatio || 1;
    const cx = canvas.width/(2*dpr), cy = canvas.height/(2*dpr);
    return { x: cam.x + (sx-cx)/cam.scale, y: cam.y + (sy-cy)/cam.scale };
  }
  function chooseLevel() {
    const need = 1/cam.scale; const levels = meta.levels;
    // pick the coarsest level that is still sharp enough, independent of array order
    let cand = -1, finest = 0;
    for (let i=0;i<levels.length;i++){
      if (levels[i].scale_x < levels[finest].scale_x) finest = i;
      if (levels[i].scale_x <= need*1.4 && (cand < 0 || levels[i].scale_x > levels[cand].scale_x)) cand = i;
    }
    return cand >= 0 ? cand : finest;
  }
  function loadTile(level, cy, cx) {
    const key = `${level}/${cy}/${cx}`;
    if (heTiles.has(key)) return heTiles.get(key);
    if (inflight.has(key)) return null;
    const img = new Image();
    inflight.set(key, img);
    img.onload = ()=>{ heTiles.set(key, img); inflight.delete(key); queueRedraw(); };
    img.onerror = ()=>{ inflight.delete(key); };
    const lv = meta.levels[level];
    const dir = (lv.dir !== undefined) ? lv.dir : level;
    img.src = `${lv.base || "data/" }tiles_${SID}/${dir}/${cy}/${cx}.${lv.ext || "jpg"}`;
    return null;
  }
  function drawHETiles(ctx, canvas) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.width, h = canvas.height;
    ctx.setTransform(1,0,0,1,0,0);
    ctx.fillStyle = "#0d0f14"; ctx.fillRect(0,0,w,h);
    const level = chooseLevel(); const lv = meta.levels[level]; const chunk = 512;
    const halfW = (w/dpr)/(2*cam.scale), halfH = (h/dpr)/(2*cam.scale);
    const x0 = cam.x-halfW, y0 = cam.y-halfH, x1 = cam.x+halfW, y1 = cam.y+halfH;
    const lx0 = Math.floor(Math.max(0,x0)/lv.scale_x/chunk);
    const ly0 = Math.floor(Math.max(0,y0)/lv.scale_y/chunk);
    const lx1 = Math.floor(Math.min(HE_W-1,x1)/lv.scale_x/chunk);
    const ly1 = Math.floor(Math.min(HE_H-1,y1)/lv.scale_y/chunk);
    ctx.setTransform(dpr,0,0,dpr,0,0);
    for (let cy=ly0;cy<=ly1;cy++) for (let cx=lx0;cx<=lx1;cx++) {
      const img = loadTile(level, cy, cx);
      const wx = cx*chunk*lv.scale_x, wy = cy*chunk*lv.scale_y;
      const ww = chunk*lv.scale_x, wh = chunk*lv.scale_y;
      const sx = (wx-cam.x)*cam.scale + (w/dpr)/2, sy = (wy-cam.y)*cam.scale + (h/dpr)/2;
      if (img) ctx.drawImage(img, sx, sy, ww*cam.scale, wh*cam.scale);
      else { ctx.strokeStyle="#1c2436"; ctx.strokeRect(sx, sy, ww*cam.scale, wh*cam.scale); }
    }
  }
  function updateViewCells() {
    const r = cellCanvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = cellCanvas.width/dpr, h = cellCanvas.height/dpr;
    const halfW = w/(2*cam.scale), halfH = h/(2*cam.scale);
    const xmin = cam.x-halfW-20, ymin = cam.y-halfH-20, xmax = cam.x+halfW+20, ymax = cam.y+halfH+20;
    const labels = meta.cluster_labels;
    const out = [];
    const n = allCells.x.length;
    for (let i=0;i<n;i++) {
      const x = allCells.x[i], y = allCells.y[i];
      if (x<xmin||x>xmax||y<ymin||y>ymax) continue;
      out.push({ i, x, y, r: allCells.r[i], label: labels[allCells.code[i]] || "unannotated", conf: allCells.conf[i] || 0 });
    }
    viewCells = out;
  }
  function shapeToScreen(x, y, canvas) {
    const dpr = window.devicePixelRatio || 1;
    return { x: (x-cam.x)*cam.scale + canvas.width/(2*dpr), y: (y-cam.y)*cam.scale + canvas.height/(2*dpr) };
  }
  function drawCellDots(ctx, canvas, alpha) {
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr,0,0,dpr,0,0);
    const usePoly = polyBuf && polyOff && cam.scale > 0.55;
    const canPoly = !!polyBuf;
    for (let vi = 0; vi < viewCells.length; vi++) {
      const c = viewCells[vi];
      const col = clusterColor(c.label);
      const p = shapeToScreen(c.x, c.y, canvas);
      // radius follows the real cell size at the current zoom; only a sub-pixel floor keeps
      // zoomed-out views from painting blobs that are tens of nuclei wide
      const rr = Math.max(0.6, c.r * cam.scale);
      if (usePoly) {
        const off = polyOff[c.i];
        const n = polyBuf[off];
        if (n >= 3) {
          ctx.beginPath();
          for (let k = 0; k < n; k++) {
            const dx = ((polyBuf[off + 1 + 2*k] << 24) >> 24) / 4;   // int8, quarter viewer px
            const dy = ((polyBuf[off + 2 + 2*k] << 24) >> 24) / 4;
            const q = shapeToScreen(c.x + dx, c.y + dy, canvas);
            if (k === 0) ctx.moveTo(q.x, q.y); else ctx.lineTo(q.x, q.y);
          }
          ctx.closePath();
          ctx.strokeStyle = col;
          ctx.lineWidth = Math.max(1.2, Math.min(3, rr * 0.2));
          ctx.globalAlpha = Math.min(1, alpha + 0.35);
          if (rr < 9) { ctx.fillStyle = col; ctx.globalAlpha = alpha * 0.45; ctx.fill(); }
          ctx.stroke();
          ctx.globalAlpha = 1;
          continue;
        }
      }
      // a cell without a contour is only a point: the stored radius is a constant 3 viewer px
      // (6.6 um), and any disc built from it looks like a marker sitting next to the nucleus
      if (contoursOnly && canPoly) continue;
      const rd = 1.2;
      ctx.beginPath(); ctx.arc(p.x, p.y, rd, 0, Math.PI*2);
      ctx.fillStyle = col; ctx.globalAlpha = Math.min(1, alpha + 0.1); ctx.fill();
      ctx.globalAlpha = 1;
    }
  }
  function drawNuclei(ctx, canvas, alpha) {
    if (!nucBuf || !showNuclei || cam.scale < 0.8) return;
    const dpr = window.devicePixelRatio || 1;
    const wl = canvas.width / dpr, hl = canvas.height / dpr;
    const halfW = wl / (2 * cam.scale), halfH = hl / (2 * cam.scale);
    const gx0 = ((cam.x - halfW) / 256) | 0, gx1 = ((cam.x + halfW) / 256) | 0;
    const gy0 = ((cam.y - halfH) / 256) | 0, gy1 = ((cam.y + halfH) / 256) | 0;
    const labels = meta.cluster_labels;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.lineWidth = Math.max(1.1, Math.min(2.2, cam.scale * 0.22));
    for (let gy = gy0; gy <= gy1; gy++) {
      for (let gx = gx0; gx <= gx1; gx++) {
        const arr = nucGrid.get(gy * 100000 + gx);
        if (!arr) continue;
        for (let k = 0; k < arr.length; k++) {
          const i = arr[k];
          const lb = nucLab[i];
          if (lb < 0) continue;
          const off = nucOff[i], n = nucBuf[off + (nucFmt === 1 ? 10 : 6)];
          if (n < 3) continue;
          const p0 = off + (nucFmt === 1 ? 11 : 7);
          ctx.beginPath();
          for (let q = 0; q < n; q++) {
            const dx = ((nucBuf[p0 + 2*q] << 24) >> 24) / 4;
            const dy = ((nucBuf[p0 + 1 + 2*q] << 24) >> 24) / 4;
            const sx = (nucX[i] + dx - cam.x) * cam.scale + wl/2;
            const sy = (nucY[i] + dy - cam.y) * cam.scale + hl/2;
            if (q === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
          }
          ctx.closePath();
          const col = clusterColor(labels[lb] || "unannotated");
          ctx.strokeStyle = col;
          ctx.globalAlpha = alpha;          // full strength: faint outlines were unreadable
          ctx.stroke();
        }
      }
    }
    ctx.globalAlpha = 1;
  }
  function drawHE() { drawHETiles(heCtx, heCanvas); }
  function drawCells() {
    const dpr = window.devicePixelRatio || 1;
    const w = cellCanvas.width, h = cellCanvas.height;
    cellCtx.setTransform(1,0,0,1,0,0);
    cellCtx.fillStyle = "#0b1020"; cellCtx.fillRect(0,0,w,h);
    drawCellDots(cellCtx, cellCanvas, 0.7);
  }
  function drawOverlay() {
    drawHETiles(overlayCtx, overlayCanvas);
    drawCellDots(overlayCtx, overlayCanvas, 0.55);
    drawNuclei(overlayCtx, overlayCanvas, 0.85);
  }
  function queueRedraw() {
    if (redrawQueued) return;
    redrawQueued = true;
    requestAnimationFrame(()=>{
      redrawQueued = false;
      updateViewCells();
      drawHE(); drawCells(); drawOverlay();
      setStatus(`zoom ${cam.scale.toFixed(4)} · cells ${viewCells.length} · slice ${SID} · annotated ${meta.n_annotated ?? "—"} · unannotated ${meta.n_unannotated ?? "—"}`
        + (polyN ? ` · contours ${polyN}` : ""));
    });
  }
  function bindPanZoom(canvas) {
    canvas.addEventListener("wheel", (e)=>{
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const sx = e.clientX-rect.left, sy = e.clientY-rect.top;
      const before = screenToWorld(sx,sy,canvas);
      const factor = e.deltaY<0?1.2:1/1.2;
      cam.scale = Math.min(40, Math.max(0.004, cam.scale*factor));
      const after = screenToWorld(sx,sy,canvas);
      cam.x += before.x-after.x; cam.y += before.y-after.y;
      queueRedraw();
    }, {passive:false});
    canvas.addEventListener("pointerdown", (e)=>{ canvas.setPointerCapture(e.pointerId); canvas.classList.add("dragging"); drag={x:e.clientX,y:e.clientY,camX:cam.x,camY:cam.y}; });
    canvas.addEventListener("pointermove", (e)=>{ if(!drag)return; const dx=e.clientX-drag.x, dy=e.clientY-drag.y; cam.x=drag.camX-dx/cam.scale; cam.y=drag.camY-dy/cam.scale; queueRedraw(); });
    canvas.addEventListener("pointerup", (e)=>{ canvas.classList.remove("dragging"); const wd=drag; drag=null; if(wd&&wd.moved)return; const rect=canvas.getBoundingClientRect(); pickCell(e.clientX-rect.left, e.clientY-rect.top, canvas); });
  }
  async function loadSlice(sid) {
    SID = sid;
    const rowImg = document.getElementById("regionRowImg");
    const rowLink = document.getElementById("regionRowLink");
    const rowTitle = document.getElementById("regionRowTitle");
    const rowSrc = `data/qual_row_${SID}.jpg`;
    if (rowImg) {
      rowImg.style.visibility = "visible";
      rowImg.onerror = () => { rowImg.style.visibility = "hidden"; };
      rowImg.src = rowSrc;
      rowImg.alt = `local regions for slice ${SID}`;
    }
    if (rowLink) rowLink.href = rowSrc;
    if (rowTitle) rowTitle.textContent = `Slice ${SID}`;
    heTiles.clear(); inflight.clear();
    setStatus("loading…");
    const [m, c] = await Promise.all([
      fetch(`data/meta_${SID}.json`).then(r=>r.json()),
      fetch(`data/cells_${SID}.json`).then(r=>r.json()),
    ]);
    meta = m;
    HE_W = m.width; HE_H = m.height;
    allCells = {
      x: Float32Array.from(c.x), y: Float32Array.from(c.y),
      r: Float32Array.from(c.r), code: Int32Array.from(c.code),
      conf: Float32Array.from(c.conf || []),
    };
    polyBuf = null; polyOff = null;
    nucBuf = null; nucOff = null; nucX = null; nucY = null; nucLab = null; nucGrid = null; nucFmt = 0;
    try {
      const nr = await fetch(`${meta.nucBase || "data/"}cells_${SID}_nuc.bin`);
      if (nr.ok) {
        const b = new Uint8Array(await nr.arrayBuffer());
        const dv = new DataView(b.buffer);
        // old records: uint16 x, uint16 y, int16 label, uint8 n, n*(int8 dx,int8 dy)  -> 7+2n
        // new records: int32 xq, int32 yq, int16 label, uint8 n, n*(int8 dx,int8 dy)  -> 11+2n
        let p = 0, cnt = 0;
        while (p < b.length) { cnt++; p += 7 + 2 * b[p + 6]; }
        if (p === b.length) { nucFmt = 0; }
        else {
          p = 0; cnt = 0;
          while (p < b.length) { cnt++; p += 11 + 2 * b[p + 10]; }
          nucFmt = (p === b.length) ? 1 : -1;
        }
        if (cnt && nucFmt >= 0) {
          const o = new Int32Array(cnt), xs = new Float32Array(cnt), ys = new Float32Array(cnt), lb = new Int16Array(cnt);
          const grid = new Map();
          p = 0;
          for (let i = 0; i < cnt; i++) {
            o[i] = p;
            if (nucFmt === 1) {
              xs[i] = dv.getInt32(p, true) / 4; ys[i] = dv.getInt32(p + 4, true) / 4;
              lb[i] = dv.getInt16(p + 8, true);
              p += 11 + 2 * b[p + 10];
            } else {
              // the old writer truncated instead of rounding; +0.5 removes the mean bias
              xs[i] = dv.getUint16(p, true) + 0.5; ys[i] = dv.getUint16(p + 2, true) + 0.5;
              lb[i] = dv.getInt16(p + 4, true);
              p += 7 + 2 * b[p + 6];
            }
            const gk = ((ys[i] / 256) | 0) * 100000 + ((xs[i] / 256) | 0);
            let arr = grid.get(gk); if (!arr) { arr = []; grid.set(gk, arr); }
            arr.push(i);
          }
          nucBuf = b; nucOff = o; nucX = xs; nucY = ys; nucLab = lb; nucGrid = grid;
        } else { console.warn(`nucleus file length mismatch for slice ${SID}`); }
      }
    } catch (e) { /* optional */ }
    try {
      const pr = await fetch(`data/cells_${SID}_poly.bin`);
      if (pr.ok) {
        const buf = new Uint8Array(await pr.arrayBuffer());
        const off = new Int32Array(allCells.x.length);
        let p = 0;
        for (let i = 0; i < off.length; i++) { off[i] = p; p += 1 + 2 * buf[p]; }
        if (p === buf.length) { polyBuf = buf; polyOff = off; polyN = 0; for (let i = 0; i < off.length; i++) if (buf[off[i]]) polyN++; }
        else { console.warn(`contour file length mismatch for slice ${SID}: ${p} vs ${buf.length}`); }
      }
    } catch (e) { /* contours are optional */ }
    renderStats();
    cam.x = HE_W/2; cam.y = HE_H/2;
    fit();
  }
  function pickCell(sx, sy, canvas) {
    const world = screenToWorld(sx, sy, canvas);
    let best=null, bestD=Infinity;
    for (const c of viewCells) {
      const d = (c.x-world.x)**2 + (c.y-world.y)**2;
      const lim = (c.r*2)**2;
      if (d<lim && d<bestD){ bestD=d; best=c; }
    }
    const el = document.getElementById("cellInfo");
    if (!el) return;
    if (!best) { el.innerHTML = "Click a cell to see its type &amp; confidence."; return; }
    const conf = best.conf.toFixed(3);
    const th = meta.confidence_threshold ?? 0.08;
    const status = best.label === "unannotated" ? `unannotated (conf ${conf} &lt; ${th})` : `${best.label} (conf ${conf} ≥ ${th})`;
    el.innerHTML = `<b style="color:${clusterColor(best.label)}">${best.label}</b> · confidence <b>${conf}</b> · ${status}`;
  }
  function renderStats() {
    const el = document.getElementById("stats");
    if (!el || !meta) return;
    const ct = meta.cell_type_counts || {};
    const labels = meta.cluster_labels || [];
    const n = meta.n_cells || 0;
    const na = meta.n_annotated ?? 0, nu = meta.n_unannotated ?? 0;
    const th = meta.confidence_threshold ?? 0.08;
    let rows = "";
    for (const l of labels) {
      if (ct[l] == null) continue;
      const pct = n ? (ct[l]/n*100).toFixed(1) : "0";
      rows += `<tr><td><span class="swatch" style="background:${clusterColor(l)}"></span>${l}</td><td class="num">${ct[l]}</td><td class="num">${pct}%</td></tr>`;
    }
    el.innerHTML = `<div class="stats-title">Slice ${SID} · cell-type statistics</div>
      <div class="stats-summary">total <b>${n}</b> · annotated <b>${na}</b> (${n?(na/n*100).toFixed(1):0}%) · unannotated <b>${nu}</b> (${n?(nu/n*100).toFixed(1):0}%) · conf ≥ ${th}</div>
      <table class="stats-table">${rows}</table>`;
  }
  async function loadGeneStats() {
    const el = document.getElementById("geneStats");
    if (!el) return;
    try {
      const s = await (await fetch("gen_plots/gene_stats.json")).json();
      let html = '<table class="gene-table"><tr><th>gene</th>';
      for (const ct of s.cell_types) html += `<th>${ct}</th>`;
      html += "</tr>";
      for (const g of s.names) {
        html += `<tr><td class="gene-name">${g}</td>`;
        for (const ct of s.cell_types) {
          const v = s.mean_expression[g] ? s.mean_expression[g][ct] : null;
          html += `<td class="num">${v == null ? "—" : v.toFixed(2)}</td>`;
        }
        html += "</tr>";
      }
      html += "</table>";
      el.innerHTML = html;
    } catch (e) { el.textContent = "failed to load gene statistics"; }
  }
  async function loadProteinStats() {
    const el = document.getElementById("proteinStats");
    if (!el) return;
    try {
      const s = await (await fetch("protein_plots/protein_stats.json")).json();
      let html = '<table class="gene-table"><tr><th>protein</th>';
      for (const ct of s.cell_types) html += `<th>${ct}</th>`;
      html += "</tr>";
      for (const g of s.names) {
        html += `<tr><td class="gene-name">${g}</td>`;
        for (const ct of s.cell_types) {
          const v = s.mean_expression[g] ? s.mean_expression[g][ct] : null;
          html += `<td class="num">${v == null ? "—" : v.toFixed(2)}</td>`;
        }
        html += "</tr>";
      }
      html += "</table>";
      el.innerHTML = html;
    } catch (e) { el.textContent = "failed to load protein statistics"; }
  }
  SECTIONS.forEach(s=>{ const o=document.createElement("option"); o.value=s; o.textContent=s; sliceSelect.appendChild(o); });
  sliceSelect.value = SID;
  sliceSelect.onchange = ()=>{ heatmapImg.style.display = "none"; loadSlice(+sliceSelect.value); };
  fitBtn.onclick = fit;
  const contoursOnlyEl = document.getElementById("contoursOnly");
  if (contoursOnlyEl) contoursOnlyEl.onchange = () => { contoursOnly = contoursOnlyEl.checked; queueRedraw(); };
  const showNucleiEl = document.getElementById("showNuclei");
  if (showNucleiEl) showNucleiEl.onchange = () => { showNuclei = showNucleiEl.checked; queueRedraw(); };
  function updateHeatmap() {
    const mode = colorMode.value;
    if (mode === "cluster") { heatmapImg.style.display = "none"; overlayCanvas.style.display = "block"; queueRedraw(); return; }
    const sel = mode === "gene" ? geneSelect : proteinSelect;
    const name = sel.value;
    if (!name) { heatmapImg.style.display = "none"; return; }
    const kind = mode === "gene" ? "gene" : "protein";
    heatmapImg.src = `heatmaps/${kind}/${SID}/${encodeURIComponent(name)}.jpg`;
    heatmapImg.style.display = "block";
    queueRedraw();
  }
  colorMode.onchange = ()=>{ if (colorMode.value === "gene") geneSelect.style.display = ""; else if (colorMode.value === "protein") proteinSelect.style.display = ""; updateHeatmap(); };
  geneSelect.onchange = ()=>{ if (colorMode.value !== "gene") colorMode.value = "gene"; updateHeatmap(); };
  proteinSelect.onchange = ()=>{ if (colorMode.value !== "protein") colorMode.value = "protein"; updateHeatmap(); };
  (async ()=>{
    try {
      const gm = await (await fetch("data/genes_list.json")).json();
      for (const g of gm) { const o = document.createElement("option"); o.value = g; o.textContent = g; geneSelect.appendChild(o); }
      const pm = await (await fetch("data/proteins_list.json")).json();
      for (const p of pm) { const o = document.createElement("option"); o.value = p; o.textContent = p; proteinSelect.appendChild(o); }
    } catch (e) {}
  })();
  const geneSection = document.getElementById("genes");
  const proteinSection = document.getElementById("proteins");
  const xeniumSection = document.getElementById("xenium");
  const statsSidebar = document.querySelector(".stats-sidebar");
  geneSection.style.display = "none";
  proteinSection.style.display = "none";
  xeniumSection.style.display = "none";
  document.getElementById("toggleStats").onclick = ()=>{
    statsSidebar.style.display = statsSidebar.style.display === "block" ? "none" : "block";
  };
  document.getElementById("toggleXenium").onclick = ()=>{
    const vis = xeniumSection.style.display === "none";
    xeniumSection.style.display = vis ? "" : "none";
    document.getElementById("toggleXenium").textContent = vis ? "Xenium ▾" : "Xenium ▸";
    resize();
  };
  document.getElementById("toggleAnalysis").onclick = ()=>{
    const vis = geneSection.style.display === "none";
    geneSection.style.display = vis ? "" : "none";
    proteinSection.style.display = vis ? "" : "none";
    document.getElementById("toggleAnalysis").textContent = vis ? "Analysis ▾" : "Analysis ▸";
    resize();
  };
  window.addEventListener("resize", resize);
  bindPanZoom(heCanvas); bindPanZoom(cellCanvas); bindPanZoom(overlayCanvas);
  resize();
  loadSlice(SID).catch(e=>setStatus(String(e)));
  loadGeneStats();
  loadProteinStats();
})();
