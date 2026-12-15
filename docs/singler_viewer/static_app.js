/* CellField static tri-pane viewer (GitHub Pages) — no server. */
(() => {
  let HE_W = 9852, HE_H = 23711;
  let SID = 1;
  const SECTIONS = [1,21,41,61,71,81,101,121,141,161,181,201,211,221,241,261,281];
  const CT_COLORS = {"Epithelium": "#a855f7", "Fibroblast": "#eab308", "Smooth muscle": "#f97316", "Lymphatic EC": "#06b6d4", "Submucosal Gland": "#84cc16", "Blood vessels": "#ef4444", "Lymphoid": "#3b82f6", "Myeloid": "#22c55e", "unannotated": "#9ca3af"};

  const heCanvas = document.getElementById("heCanvas");
  const cellCanvas = document.getElementById("cellCanvas");
  const overlayCanvas = document.getElementById("overlayCanvas");
  const heCtx = heCanvas.getContext("2d", { alpha: false });
  const cellCtx = cellCanvas.getContext("2d", { alpha: false });
  const overlayCtx = overlayCanvas.getContext("2d", { alpha: false });
  const statusEl = document.getElementById("status");
  const sliceSelect = document.getElementById("sliceSelect");
  const fitBtn = document.getElementById("fitBtn");

  let meta = null;
  let allCells = null;   // {x:Float32Array, y:Float32Array, r:Float32Array, code:Int32Array}
  let viewCells = [];    // filtered [{x,y,r,label,color}]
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
    let best = levels.length-1;
    for (let i=0;i<levels.length;i++){ if(levels[i].scale_x <= need*1.4) best=i; }
    return best;
  }
  function loadTile(level, cy, cx) {
    const key = `${level}/${cy}/${cx}`;
    if (heTiles.has(key)) return heTiles.get(key);
    if (inflight.has(key)) return null;
    const img = new Image();
    inflight.set(key, img);
    img.onload = ()=>{ heTiles.set(key, img); inflight.delete(key); queueRedraw(); };
    img.onerror = ()=>{ inflight.delete(key); };
    img.src = `data/tiles_${SID}/${level}/${cy}/${cx}.jpg`;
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
      out.push({ x, y, r: allCells.r[i], label: labels[allCells.code[i]] || "unannotated" });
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
    for (const c of viewCells) {
      ctx.fillStyle = clusterColor(c.label);
      ctx.strokeStyle = "rgba(220,230,255,0.35)";
      const p = shapeToScreen(c.x, c.y, canvas);
      const p2 = shapeToScreen(c.x + c.r, c.y, canvas);
      const rr = Math.max(2.5, Math.hypot(p2.x-p.x, p2.y-p.y));
      ctx.beginPath(); ctx.arc(p.x, p.y, rr, 0, Math.PI*2);
      ctx.globalAlpha = alpha; ctx.fill(); ctx.globalAlpha = 1; ctx.stroke();
    }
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
  }
  function queueRedraw() {
    if (redrawQueued) return;
    redrawQueued = true;
    requestAnimationFrame(()=>{
      redrawQueued = false;
      updateViewCells();
      drawHE(); drawCells(); drawOverlay();
      setStatus(`zoom ${cam.scale.toFixed(4)} · cells ${viewCells.length} · slice ${SID} · annotated ${meta.n_annotated ?? "—"} · unannotated ${meta.n_unannotated ?? "—"}`);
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
    canvas.addEventListener("pointerup", ()=>{ canvas.classList.remove("dragging"); drag=null; });
  }
  async function loadSlice(sid) {
    SID = sid;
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
    };
    cam.x = HE_W/2; cam.y = HE_H/2;
    fit();
  }
  SECTIONS.forEach(s=>{ const o=document.createElement("option"); o.value=s; o.textContent=s; sliceSelect.appendChild(o); });
  sliceSelect.value = SID;
  sliceSelect.onchange = ()=>loadSlice(+sliceSelect.value);
  fitBtn.onclick = fit;
  window.addEventListener("resize", resize);
  bindPanZoom(heCanvas); bindPanZoom(cellCanvas); bindPanZoom(overlayCanvas);
  resize();
  loadSlice(SID).catch(e=>setStatus(String(e)));
})();
