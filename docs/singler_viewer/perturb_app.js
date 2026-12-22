/* CellField-Perturb · HCC 治疗前后三视窗（GitHub Pages, 无服务端）。 */
(() => {
  const PATIENTS = [70, 71, 72, 73, 74, 75, 83, 84, 85, 86];
  let curPatient = 70;
  let meta = null;
  let preCells = null, postCells = null;
  let preCam = { x: 0, y: 0, scale: 0.5 };
  let postCam = { x: 0, y: 0, scale: 0.5 };
  let preTiles = new Map(), postTiles = new Map();
  let inflight = new Map();
  let colors = [];
  let labels = [];
  let drag = null;
  let markers = [];
  let proteinPre = null, proteinPost = null;
  let colorMode = "type";
  let proteinIdx = 0;

  const preCanvas = document.getElementById("perturbPreCanvas");
  const postCanvas = document.getElementById("perturbPostCanvas");
  const postOvCanvas = document.getElementById("perturbPostOverlayCanvas");
  const patientSel = document.getElementById("perturbPatient");
  const infoEl = document.getElementById("perturbInfo");
  const colorSel = document.getElementById("perturbColor");
  const proteinSel = document.getElementById("perturbProtein");

  function resize() {
    for (const c of [preCanvas, postCanvas, postOvCanvas]) {
      const r = c.parentElement.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      c.width = Math.max(1, Math.floor(r.width * dpr));
      c.height = Math.max(1, Math.floor(r.height * dpr));
      c.style.width = `${r.width}px`; c.style.height = `${r.height}px`;
    }
    ensureFit();
    queueRedraw();
  }
  function screenToWorld(sx, sy, canvas, cam) {
    const dpr = window.devicePixelRatio || 1;
    const cx = canvas.width / (2 * dpr), cy = canvas.height / (2 * dpr);
    return { x: cam.x + (sx - cx) / cam.scale, y: cam.y + (sy - cy) / cam.scale };
  }
  function chooseLevel(cam, lvls) {
    const need = 1 / cam.scale; let best = 0;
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
    if (!(cam.scale > 0) || !isFinite(cam.scale)) return;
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
  function f16tof32(h) {
    const s = (h & 0x8000) >> 15, e = (h & 0x7C00) >> 10, f = h & 0x03FF;
    let v;
    if (e === 0) v = f === 0 ? 0 : Math.pow(2, -14) * (f / 1024);
    else if (e === 31) v = f === 0 ? Infinity : NaN;
    else v = Math.pow(2, e - 15) * (1 + f / 1024);
    return s ? -v : v;
  }
  const VIRIDIS = [[0.267,0.005,0.329],[0.283,0.141,0.458],[0.254,0.265,0.530],[0.207,0.372,0.553],[0.164,0.471,0.558],[0.128,0.567,0.551],[0.135,0.659,0.518],[0.267,0.749,0.441],[0.478,0.821,0.318],[0.741,0.873,0.150],[0.993,0.906,0.144]];
  function viridis(t) {
    const x = Math.max(0, Math.min(1, t)) * (VIRIDIS.length - 1);
    const i = Math.floor(x), f = x - i;
    if (i >= VIRIDIS.length - 1) return VIRIDIS[VIRIDIS.length - 1];
    return VIRIDIS[i].map((v, k) => v + (VIRIDIS[i + 1][k] - v) * f);
  }
  function cellColor(i, cells, prot) {
    if (colorMode === "protein" && prot) {
      const v = prot[i * markers.length + proteinIdx];
      const t = Math.max(0, Math.min(1, (v + 0.5) / 6.0));
      const c = viridis(t);
      return `rgb(${Math.round(c[0]*255)},${Math.round(c[1]*255)},${Math.round(c[2]*255)})`;
    }
    return colors[cells.code[i]] || "#9ca3af";
  }
  function drawCells(ctx, canvas, cam, cells, prot) {
    if (!(cam.scale > 0) || !isFinite(cam.scale)) return;
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const n = cells.x.length;
    for (let i = 0; i < n; i++) {
      const x = cells.x[i], y = cells.y[i];
      const p = { x: (x - cam.x) * cam.scale + canvas.width / (2 * dpr), y: (y - cam.y) * cam.scale + canvas.height / (2 * dpr) };
      if (p.x < -10 || p.x > canvas.width / dpr + 10 || p.y < -10 || p.y > canvas.height / dpr + 10) continue;
      ctx.fillStyle = cellColor(i, cells, prot);
      const rr = Math.max(1.2, cells.r[i] * cam.scale);
      ctx.beginPath(); ctx.arc(p.x, p.y, rr, 0, Math.PI * 2);
      if (rr > 6) {
        ctx.globalAlpha = 0.9; ctx.lineWidth = Math.max(1, Math.min(2.5, rr * 0.22));
        ctx.strokeStyle = ctx.fillStyle; ctx.stroke();
      } else {
        ctx.globalAlpha = 0.72; ctx.fill();
      }
      ctx.globalAlpha = 1;
    }
  }
  function queueRedraw() {
    requestAnimationFrame(() => {
      if (!meta) return;
      drawTiles(preCanvas.getContext("2d"), preCanvas, preCam, "pre", meta.pre);
      drawCells(preCanvas.getContext("2d"), preCanvas, preCam, preCells, proteinPre);
      drawTiles(postCanvas.getContext("2d"), postCanvas, postCam, "post", meta.post);
      drawTiles(postOvCanvas.getContext("2d"), postOvCanvas, postCam, "post", meta.post);
      drawCells(postOvCanvas.getContext("2d"), postOvCanvas, postCam, postCells, proteinPost);
    });
  }
  function bindPanZoom(canvas, cam) {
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
  let fitted = false;
  function fitCam(cam, dim) {
    if (!dim) return false;
    const r = preCanvas.getBoundingClientRect();
    if (!(r.width > 1 && r.height > 1)) return false;
    cam.scale = Math.min(r.width / dim.width, r.height / dim.height) * 0.98;
    cam.x = dim.width / 2; cam.y = dim.height / 2;
    return cam.scale > 0 && isFinite(cam.scale);
  }
  function ensureFit() {
    if (fitted || !meta) return;
    if (fitCam(preCam, meta.pre) && fitCam(postCam, meta.post)) fitted = true;
  }
  async function loadProtein(p) {
    try {
      if (!markers.length) {
        markers = await (await fetch("data/perturb_markers.json")).json();
        for (const m of markers) { const o = document.createElement("option"); o.value = m; o.textContent = m; proteinSel.appendChild(o); }
      }
      const [bp, bq] = await Promise.all([
        (await fetch(`data/perturb_${p}_pre_protein.bin`)).arrayBuffer(),
        (await fetch(`data/perturb_${p}_post_protein.bin`)).arrayBuffer(),
      ]);
      const parse = (buf) => {
        const dv = new DataView(buf);
        const n = dv.byteLength / 2;
        const out = new Float32Array(n);
        for (let i = 0; i < n; i++) out[i] = f16tof32(dv.getUint16(i * 2, true));
        return out;
      };
      proteinPre = parse(bp); proteinPost = parse(bq);
    } catch (e) { console.error("protein load failed", e); }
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
    fitted = false; ensureFit();
    renderLegend();
    if (infoEl) infoEl.textContent = `Patient ${meta.patient} · ${meta.response} · pre ${meta.pre_region} (${meta.n_cells_pre} cells) → post ${meta.post_region} (${meta.n_cells_post} cells)`;
    loadProtein(p);
    queueRedraw();
  }
  function renderLegend() {
    let el = document.getElementById("perturbLegend");
    if (!el) return;
    if (colorMode === "protein") {
      let html = '<div class="legend-title">蛋白表达（viridis，低→高）</div>';
      html += '<div style="width:150px;height:10px;background:linear-gradient(to right,#440154,#3b528b,#21918c,#5ec962,#fde725)"></div>';
      el.innerHTML = html;
      return;
    }
    let html = "";
    for (let i = 0; i < labels.length; i++) {
      html += `<div class="legend-item"><span class="swatch" style="background:${colors[i]}"></span>${labels[i]}</div>`;
    }
    el.innerHTML = `<div class="legend-title">CODEX 细胞类型</div>${html}`;
  }
  PATIENTS.forEach(p => { const o = document.createElement("option"); o.value = p; o.textContent = p; patientSel.appendChild(o); });
  patientSel.value = curPatient;
  patientSel.onchange = () => loadPatient(+patientSel.value);
  if (colorSel) colorSel.onchange = () => { colorMode = colorSel.value; proteinSel.style.display = colorMode === "protein" ? "" : "none"; renderLegend(); queueRedraw(); };
  if (proteinSel) { proteinSel.style.display = "none"; proteinSel.onchange = () => { proteinIdx = proteinSel.selectedIndex; queueRedraw(); }; }
  const perturbSection = document.getElementById("perturb");
  const togglePerturb = document.getElementById("togglePerturb");
  if (togglePerturb) togglePerturb.onclick = () => {
    const vis = perturbSection.style.display === "none";
    perturbSection.style.display = vis ? "" : "none";
    togglePerturb.textContent = vis ? "Perturb ▾" : "Perturb ▸";
    resize();
    ensureFit();
    queueRedraw();
  };
  bindPanZoom(preCanvas, preCam);
  bindPanZoom(postCanvas, postCam);
  bindPanZoom(postOvCanvas, postCam);
  window.addEventListener("resize", resize);
  resize();
  loadPatient(curPatient).catch(e => console.error(e));
})();
