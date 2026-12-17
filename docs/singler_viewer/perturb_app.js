/* CellField-Perturb · HCC 治疗前后三视窗（GitHub Pages, 无服务端）。 */
(() => {
  const PATIENTS = [70, 71, 72, 73, 74, 75, 83, 84, 85, 86];
  let curPatient = 70;
  let meta = null;
  let preCells = null, postCells = null;   // {x,y,r,code}
  let preCam = { x: 0, y: 0, scale: 0.5 };
  let postCam = { x: 0, y: 0, scale: 0.5 };
  let preTiles = new Map(), postTiles = new Map();
  let inflight = new Map();
  let colors = [];
  let labels = [];
  let drag = null;

  const preCanvas = document.getElementById("perturbPreCanvas");
  const postCanvas = document.getElementById("perturbPostCanvas");
  const postOvCanvas = document.getElementById("perturbPostOverlayCanvas");
  const patientSel = document.getElementById("perturbPatient");
  const infoEl = document.getElementById("perturbInfo");

  function resize() {
    for (const c of [preCanvas, postCanvas, postOvCanvas]) {
      const r = c.parentElement.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      c.width = Math.max(1, Math.floor(r.width * dpr));
      c.height = Math.max(1, Math.floor(r.height * dpr));
      c.style.width = `${r.width}px`; c.style.height = `${r.height}px`;
    }
    queueRedraw();
  }
  function screenToWorld(sx, sy, canvas, cam) {
    const dpr = window.devicePixelRatio || 1;
    const cx = canvas.width / (2 * dpr), cy = canvas.height / (2 * dpr);
    return { x: cam.x + (sx - cx) / cam.scale, y: cam.y + (sy - cy) / cam.scale };
  }
  function chooseLevel(cam, lvls) {
    const need = 1 / cam.scale; let best = lvls.length - 1;
    for (let i = 0; i < lvls.length; i++) { if (lvls[i].scale_x <= need * 1.4) best = i; }
    return best;
  }
  function loadTile(state, level, cy, cx) {
    const key = `${state}/${level}/${cy}/${cx}`;
    const store = state === "pre" ? preTiles : postTiles;
    if (store.has(key)) return store.get(key);
    if (inflight.has(key)) return null;
    const img = new Image();
    inflight.set(key, img);
    img.onload = () => { store.set(key, img); inflight.delete(key); queueRedraw(); };
    img.onerror = () => { inflight.delete(key); };
    img.src = `data/perturb_tiles_${curPatient}_${state}/${level}/${cy}/${cx}.jpg`;
    return null;
  }
  function drawTiles(ctx, canvas, cam, state, dim) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.width, h = canvas.height;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = "#0d0f14"; ctx.fillRect(0, 0, w, h);
    const level = chooseLevel(cam, dim.levels); const lv = dim.levels[level]; const chunk = 512;
    const halfW = (w / dpr) / (2 * cam.scale), halfH = (h / dpr) / (2 * cam.scale);
    const x0 = cam.x - halfW, y0 = cam.y - halfH, x1 = cam.x + halfW, y1 = cam.y + halfH;
    const lx0 = Math.floor(Math.max(0, x0) / lv.scale_x / chunk);
    const ly0 = Math.floor(Math.max(0, y0) / lv.scale_y / chunk);
    const lx1 = Math.floor(Math.min(dim.width - 1, x1) / lv.scale_x / chunk);
    const ly1 = Math.floor(Math.min(dim.height - 1, y1) / lv.scale_y / chunk);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    for (let cy = ly0; cy <= ly1; cy++) for (let cx = lx0; cx <= lx1; cx++) {
      const img = loadTile(state, level, cy, cx);
      const wx = cx * chunk * lv.scale_x, wy = cy * chunk * lv.scale_y;
      const ww = chunk * lv.scale_x, wh = chunk * lv.scale_y;
      const sx = (wx - cam.x) * cam.scale + (w / dpr) / 2, sy = (wy - cam.y) * cam.scale + (h / dpr) / 2;
      if (img) ctx.drawImage(img, sx, sy, ww * cam.scale, wh * cam.scale);
      else { ctx.strokeStyle = "#1c2436"; ctx.strokeRect(sx, sy, ww * cam.scale, wh * cam.scale); }
    }
  }
  function drawCells(ctx, canvas, cam, cells) {
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const n = cells.x.length;
    for (let i = 0; i < n; i++) {
      const x = cells.x[i], y = cells.y[i];
      const p = { x: (x - cam.x) * cam.scale + canvas.width / (2 * dpr), y: (y - cam.y) * cam.scale + canvas.height / (2 * dpr) };
      if (p.x < -10 || p.x > canvas.width / dpr + 10 || p.y < -10 || p.y > canvas.height / dpr + 10) continue;
      const c = cells.code[i];
      ctx.fillStyle = colors[c] || "#9ca3af";
      const rr = Math.max(1.8, cells.r[i] * cam.scale);
      ctx.beginPath(); ctx.arc(p.x, p.y, rr, 0, Math.PI * 2);
      ctx.globalAlpha = 0.72; ctx.fill(); ctx.globalAlpha = 1;
    }
  }
  function queueRedraw() {
    requestAnimationFrame(() => {
      if (!meta) return;
      drawTiles(preCanvas.getContext("2d"), preCanvas, preCam, "pre", meta.pre);
      drawCells(preCanvas.getContext("2d"), preCanvas, preCam, preCells);
      drawTiles(postCanvas.getContext("2d"), postCanvas, postCam, "post", meta.post);
      drawTiles(postOvCanvas.getContext("2d"), postOvCanvas, postCam, "post", meta.post);
      drawCells(postOvCanvas.getContext("2d"), postOvCanvas, postCam, postCells);
    });
  }
  function bindPanZoom(canvas, cam, dim) {
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
      const before = screenToWorld(sx, sy, canvas, cam);
      const factor = e.deltaY < 0 ? 1.2 : 1 / 1.2;
      cam.scale = Math.min(40, Math.max(0.004, cam.scale * factor));
      const after = screenToWorld(sx, sy, canvas, cam);
      cam.x += before.x - after.x; cam.y += before.y - after.y;
      queueRedraw();
    }, { passive: false });
    canvas.addEventListener("pointerdown", (e) => { canvas.setPointerCapture(e.pointerId); drag = { x: e.clientX, y: e.clientY, camX: cam.x, camY: cam.y }; });
    canvas.addEventListener("pointermove", (e) => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; cam.x = drag.camX - dx / cam.scale; cam.y = drag.camY - dy / cam.scale; queueRedraw(); });
    canvas.addEventListener("pointerup", () => { drag = null; });
  }
  function fitCam(cam, dim) {
    const r = preCanvas.getBoundingClientRect();
    cam.scale = Math.min(r.width / dim.width, r.height / dim.height) * 0.98;
    cam.x = dim.width / 2; cam.y = dim.height / 2;
  }
  async function loadPatient(p) {
    curPatient = p;
    preTiles.clear(); postTiles.clear(); inflight.clear();
    meta = await (await fetch(`data/perturb_meta_${p}.json`)).json();
    const cpre = await (await fetch(`data/perturb_${p}_pre_cells.json`)).json();
    const cpost = await (await fetch(`data/perturb_${p}_post_cells.json`)).json();
    preCells = { x: Float32Array.from(cpre.x), y: Float32Array.from(cpre.y), r: Float32Array.from(cpre.r), code: Int32Array.from(cpre.code) };
    postCells = { x: Float32Array.from(cpost.x), y: Float32Array.from(cpost.y), r: Float32Array.from(cpost.r), code: Int32Array.from(cpost.code) };
    labels = meta.cell_type_labels;
    colors = (meta.cell_type_colors || []).map(rgb => `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`);
    fitCam(preCam, meta.pre); fitCam(postCam, meta.post);
    renderLegend();
    if (infoEl) infoEl.textContent = `Patient ${meta.patient} · ${meta.response} · pre ${meta.pre_region} (${meta.n_cells_pre} cells) → post ${meta.post_region} (${meta.n_cells_post} cells)`;
    queueRedraw();
  }
  function renderLegend() {
    let el = document.getElementById("perturbLegend");
    if (!el) return;
    let html = "";
    for (let i = 0; i < labels.length; i++) {
      html += `<div class="legend-item"><span class="swatch" style="background:${colors[i]}"></span>${labels[i]}</div>`;
    }
    el.innerHTML = `<div class="legend-title">CODEX 细胞类型</div>${html}`;
  }
  PATIENTS.forEach(p => { const o = document.createElement("option"); o.value = p; o.textContent = p; patientSel.appendChild(o); });
  patientSel.value = curPatient;
  patientSel.onchange = () => loadPatient(+patientSel.value);
  const perturbSection = document.getElementById("perturb");
  const togglePerturb = document.getElementById("togglePerturb");
  if (togglePerturb) togglePerturb.onclick = () => {
    const vis = perturbSection.style.display === "none";
    perturbSection.style.display = vis ? "" : "none";
    togglePerturb.textContent = vis ? "Perturb ▾" : "Perturb ▸";
    resize();
  };
  bindPanZoom(preCanvas, preCam, {});
  bindPanZoom(postCanvas, postCam, {});
  bindPanZoom(postOvCanvas, postCam, {});
  window.addEventListener("resize", resize);
  resize();
  loadPatient(curPatient).catch(e => console.error(e));
})();
