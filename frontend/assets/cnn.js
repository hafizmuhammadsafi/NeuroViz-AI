/*
 * NeuroViz AI - CNN Explorer (loaded by cnn.html). Talks to the FastAPI backend (/api/cnn/*):
 * upload an image, run ONE real ResNet18 forward pass on the server, then replay the captured trace.
 * Nothing is re-computed when replaying; layer details, feature maps and Grad-CAM are fetched on demand.
 */

// Helpers: $ = element lookup, esc = HTML-escape, sh / st / pc = format a shape / statistics / percentage.
const $ = (i) => document.getElementById(i),
  esc = (s) =>
    String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
// State: INFO = model description, LAY = layer list, T = trace of the current image (null before Run),
// cur = replay position, sel = selected layer, det = cached per-layer details.
let INFO,
  LAY = [],
  T = null,
  cur = -1,
  sel = "conv1",
  det = {},
  tm = 0,
  pg = 0,
  byAct = true,
  fsz = 96,
  cmp = [],
  file = null;
const sh = (a) => (a ? "[" + a.join(", ") + "]" : "—"),
  st = (s) => (s ? `min ${s.min} · max ${s.max} · mean ${s.mean} · std ${s.std}` : "—"),
  pc = (v) => (v * 100).toFixed(1) + "%";
// fetch() returning JSON; HTTP errors become readable messages.
async function J(u, o) {
  const r = await fetch(u, o);
  if (!r.ok) {
    let m = r.statusText;
    try {
      m = (await r.json()).detail || m;
    } catch (e) {}
    throw new Error(m);
  }
  return r.json();
}
// Status line (second argument true = show as an error).
function msg(t, e) {
  $("msg").textContent = t;
  $("msg").className = e ? "err" : "mu";
}
// Validate the chosen image (type, size) and show a preview.
function setFile(f) {
  if (!f) return;
  if (!/\.(jpe?g|png)$/i.test(f.name)) {
    msg("Unsupported file type. Use JPG, JPEG or PNG.", 1);
    return;
  }
  if (f.size > 8 * 1024 * 1024) {
    msg("File is larger than 8 MB.", 1);
    return;
  }
  file = f;
  const im = new Image();
  im.onload = () => {
    $("prev").innerHTML = "";
    $("prev").append(im);
    $("prev").insertAdjacentHTML(
      "beforeend",
      `<div>${esc(f.name)} · ${im.naturalWidth} × ${im.naturalHeight} px</div>`,
    );
  };
  im.onerror = () => {
    file = null;
    $("run").disabled = true;
    msg("This file could not be read as an image.", 1);
  };
  im.src = URL.createObjectURL(f);
  $("run").disabled = false;
  msg("Ready.");
}
// Upload-zone events, Reset and Run (POST /api/cnn/predict, then prefetch layer details and replay).
const dz = $("drop");
["dragenter", "dragover"].forEach((e) =>
  dz.addEventListener(e, (x) => {
    x.preventDefault();
    dz.classList.add("on");
  }),
);
["dragleave", "drop"].forEach((e) =>
  dz.addEventListener(e, (x) => {
    x.preventDefault();
    dz.classList.remove("on");
  }),
);
dz.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));
$("file").onchange = (e) => setFile(e.target.files[0]);
$("rst").onclick = () => {
  stop();
  file = null;
  T = null;
  cur = -1;
  det = {};
  $("file").value = "";
  $("prev").textContent = "No image selected.";
  $("run").disabled = true;
  ["ppc", "res", "gc", "nvc"].forEach((i) => ($(i).hidden = true));
  LAY = INFO.layers;
  msg("");
  strip();
  insp();
};
$("run").onclick = async () => {
  if (!file) return;
  stop();
  $("run").disabled = true;
  msg("Running ResNet18 on CPU… the first run also downloads the pretrained weights (~45 MB).");
  try {
    const fd = new FormData();
    fd.append("file", file);
    T = await J("/api/cnn/predict", { method: "POST", body: fd });
    LAY = T.layers;
    det = {};
    cmp = [];
    pg = 0;
    cur = -1;
    await prefetch();
    msg("Done. Replaying the captured trace.");
    pre();
    results();
    gcUI();
    nv();
    strip();
    insp();
    play();
  } catch (e) {
    msg(e.message, 1);
  }
  $("run").disabled = false;
};
// Preprocessing strip: the 7 exact steps ResNet18 applies to the image.
function pre() {
  $("ppc").hidden = false;
  $("pp").innerHTML = T.preprocessing.steps
    .map(
      (s, i) =>
        `<figure>${s.image ? `<img src="${s.image}">` : '<div class="ph"></div>'}<b>${i + 1}. ${esc(s.name)}</b><div class="mu">${esc(s.detail)}</div></figure>`,
    )
    .join("");
}
// Architecture strip with done / active / pending state and the progress bar.
function strip() {
  const n = LAY.length;
  $("strip").innerHTML = LAY.map((l, i) => {
    const s = !T || cur < 0 ? "pending" : i < cur ? "done" : i == cur ? "active" : "pending";
    return `<div class="st ${s} ${l.id == sel ? "sel" : ""}" onclick="pickL('${l.id}')"><small>${i + 1}</small><b>${esc(l.name)}</b><span class="mu">${esc(l.type)}</span>${T ? `<code>${sh(l.in_shape)}→${sh(l.out_shape)}</code>` : ""}</div>${i < n - 1 ? `<div class="ar ${T && i == cur - 1 ? "flow" : ""}">→</div>` : ""}`;
  }).join("");
  nvStatus();
  $("pg").style.width = (T && cur >= 0 ? (Math.min(cur + 1, n) / n) * 100 : 0) + "%";
  const l = LAY[cur];
  $("now").innerHTML =
    T && cur >= n
      ? "<b>All stages completed.</b> Click any layer to inspect it."
      : T && l
        ? `<b>Processing: ${esc(l.name)}</b> — ${esc(l.op)} · input ${sh(l.in_shape)} → output ${sh(l.out_shape)} · stage ${cur + 1}/${n}`
        : $("now").textContent;
}
// Replay controls over the captured trace (the model is not re-run).
function step(d) {
  if (!T) return;
  cur = Math.max(-1, Math.min(LAY.length, cur + d));
  strip();
  if (cur >= 0 && cur < LAY.length) pickL(LAY[cur].id);
}
function play() {
  if (tm) {
    stop();
    return;
  }
  if (!T) return;
  if (cur >= LAY.length - 1) cur = -1;
  $("pl").textContent = "⏸ Pause";
  tm = setInterval(() => {
    if (cur >= LAY.length) {
      stop();
      return;
    }
    step(1);
  }, +$("sp").value);
}
function stop() {
  clearInterval(tm);
  tm = 0;
  $("pl").textContent = "▶ Play";
}
function rs() {
  stop();
  cur = -1;
  strip();
}
// Select a layer and lazily fetch its real details from /api/cnn/trace/{id}/layer/{lid}.
async function pickL(id) {
  if (id != sel) {
    cmp = [];
    pg = 0;
  }
  sel = id;
  strip();
  try {
    if (T && !det[id]) det[id] = await J(`/api/cnn/trace/${T.trace_id}/layer/${id}`);
  } catch (e) {
    msg(e.message, 1);
  }
  if (sel == id) insp();
}
// Layer inspector: HTML tables, per-layer extras and parameters.
function tbl(rows, head) {
  return `<table>${head ? `<tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr>` : ""}${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</table>`;
}
function extra(id, x) {
  if (!x) return "";
  if (id == "conv1")
    return `<h4>Learned filters (all 64, 7×7, RGB)</h4><img src="${x.filters_image}" width="300" style="image-rendering:pixelated;border-radius:6px"><p class="mu">These are the actual pretrained weights, each filter scaled to its own min–max for display.</p>`;
  if (id == "bn1")
    return (
      `<h4>Learned parameters and running statistics</h4>` +
      tbl(Object.entries(x.bn_params).map(([k, v]) => [k, st(v)]))
    );
  if (id == "relu")
    return `<p><b>${pc(x.neg_fraction_in)}</b> of the incoming values were negative and became 0. <b>${pc(x.zero_fraction_out)}</b> of the outputs are exactly 0.</p>`;
  if (id == "maxpool") {
    const p = x.pool_example,
      t = (m) => tbl(m.map((r) => r.map((v) => v.toFixed(2))));
    return `<h4>Illustrative example (channel ${p.channel})</h4><div class="row"><div>Real 4×4 patch ${t(p.patch)}</div><div>2×2 max-pooled ${t(p.pooled)}</div></div><p class="mu">${esc(p.note)}</p>`;
  }
  if (id.startsWith("layer"))
    return (
      `<h4>Residual blocks (real measurements from this image)</h4>` +
      tbl(
        x.blocks.map((b) => [
          b.block,
          b.shortcut,
          b.main_mean_abs,
          b.shortcut_mean_abs,
          b.killed_by_relu_pct + "%",
        ]),
        ["Block", "Shortcut", "mean |F(x)|", "mean |shortcut|", "negative after add (ReLU zeroes)"],
      ) +
      `<p class="mu">y = F(x) + x: the main path F(x) and the shortcut are added element-wise, then ReLU is applied. Where shapes differ, the shortcut is a 1×1 convolution (stride 2) + BatchNorm.</p>`
    );
  if (id == "avgpool")
    return (
      `<h4>Strongest of the 512 pooled features</h4>` +
      tbl(x.top_features.map((f) => ["channel " + f.channel, f.value]))
    );
  if (id == "fc")
    return `<h4>Highest class scores (logits)</h4>` + tbl(x.top_logits.map((f) => [esc(f.label), f.logit]));
  if (id == "softmax")
    return (
      `<h4>Top-5</h4>` +
      tbl(x.top5.map((f) => [esc(f.label), pc(f.score)])) +
      `<p class="mu">All 1000 scores sum to ${x.sum}.</p>`
    );
  return "";
}
function params(p) {
  const r = Object.entries(p || {});
  if (!r.length) return "<p class='mu'>No learnable parameters.</p>";
  return r
    .map(([k, v]) =>
      Array.isArray(v) && v[0] && typeof v[0] == "object"
        ? `<h4>${esc(k)}</h4>` +
          tbl(
            v.map((o) => Object.values(o).map(esc)),
            Object.keys(v[0]).map(esc),
          )
        : `<div><b>${esc(k)}:</b> ${esc(JSON.stringify(v))}</div>`,
    )
    .join("");
}
// Render the inspector: overview, parameters, shapes, statistics, maths, what is learned.
function insp() {
  const L = INFO.layers.find((l) => l.id == sel),
    D = L.docs,
    d = det[sel],
    o = d?.shapes?.out;
  let h = `<h3>${esc(L.name)} <span class="mu">· ${esc(L.type)}</span></h3><div class="row"><div><h4>Overview</h4><p><b>Purpose:</b> ${esc(D.purpose)}</p><p>${esc(D.explain)}</p><h4>Parameters</h4>${params(L.params)}</div>
<div><h4>Input / Output</h4>${d ? `<p>Input shape ${sh(d.shapes.in)}<br><span class="mu">${st(d.in_stats)}</span></p><p>Output shape ${sh(o)}<br><span class="mu">${st(d.out_stats)}</span></p>${o && o.length == 4 ? `<p class="mu">Shape [N, C, H, W]: ${o[0]} = batch size, ${o[1]} = channels, ${o[2]} × ${o[3]} = spatial size of each feature map.</p>` : ""}` : `<p class="mu">Run an image to see the real tensor shapes and statistics.</p>`}
<h4>Mathematics</h4><pre>${esc(D.math)}</pre>${d ? extra(sel, d.extra) : ""}<h4>Learning</h4><p><b>What the network learns here:</b> ${esc(D.learns)}</p><p><b>Analogy:</b> ${esc(D.analogy)}</p></div></div>`;
  if (d?.channels)
    h += `<h4>Feature map explorer <span class="mu">(real activations of ${esc(L.name)})</span></h4><div id="gal"></div>`;
  $("insp").innerHTML = h;
  if (d?.channels) rg();
}
// Feature-map gallery: sorting, zoom, paging and compare (max 4).
function rg() {
  const c = det[sel].channels,
    ord = byAct ? c.order : [...Array(c.count).keys()],
    per = 16,
    pages = Math.ceil(c.count / per),
    idx = ord.slice(pg * per, pg * per + per),
    u = (ch, s) => `/api/cnn/trace/${T.trace_id}/layer/${sel}/feature-map/${ch}?size=${s}`;
  $("gal").innerHTML =
    `<div>Sort <select onchange="byAct=this.value=='a';pg=0;rg()"><option value="a" ${byAct ? "selected" : ""}>most active first</option><option value="i" ${byAct ? "" : "selected"}>channel number</option></select> Zoom <select onchange="fsz=+this.value;rg()">${[64, 96, 128, 192].map((s) => `<option ${s == fsz ? "selected" : ""}>${s}</option>`).join("")}</select>
<button onclick="pg=Math.max(0,pg-1);rg()">◀</button> page ${pg + 1}/${pages} <button onclick="pg=Math.min(${pages - 1},pg+1);rg()">▶</button> <span class="mu">${c.count} channels of ${c.h}×${c.w} · click maps to compare (max 4)</span></div>
<div class="gal">${idx.map((ch) => `<figure class="${cmp.includes(ch) ? "on" : ""}" onclick="tog(${ch})"><img src="${u(ch, fsz)}" width="${fsz}" height="${fsz}" loading="lazy"><figcaption>ch ${ch} · mean ${c.mean[ch]}</figcaption></figure>`).join("")}</div>
${cmp.length ? `<h4>Compare</h4><div class="gal">${cmp.map((ch) => `<figure><img src="${u(ch, 192)}" width="192" height="192"><figcaption>ch ${ch}: min ${c.min[ch]} · max ${c.max[ch]} · mean ${c.mean[ch]}</figcaption></figure>`).join("")}</div>` : ""}
<p class="mu">Display only: each map is scaled to its own min–max (dark = lowest, yellow = highest), so brightness is comparable inside a map but not between maps. Real values are listed above.</p>`;
}
function tog(ch) {
  cmp = cmp.includes(ch) ? cmp.filter((c) => c != ch) : [...cmp, ch].slice(-4);
  rg();
}
// Prediction card (top-5) and the Grad-CAM controls / overlay.
function results() {
  $("res").hidden = false;
  $("res").innerHTML =
    `<h3>Prediction results</h3><p>Top-1: <b>${esc(T.top5[0].label)}</b></p>` +
    T.top5
      .map(
        (t) =>
          `<div class="pb"><span style="width:190px">${esc(t.label)}</span><i style="width:${Math.max(t.score * 300, 2)}px"></i> ${pc(t.score)}</div>`,
      )
      .join("") +
    `<p class="mu">${INFO.random_weights ? "<b class='err'>Random weights are active (test mode): predictions are meaningless.</b> " : ""}Scores come from softmax and are not guaranteed to be calibrated probabilities. ${esc(INFO.note)} Model: ${esc(INFO.name)}, ${INFO.total_parameters.toLocaleString()} parameters, ${esc(INFO.weights)}.</p>`;
}
function gcUI() {
  $("gc").hidden = false;
  $("gc").innerHTML =
    `<h3>Grad-CAM</h3><div>Target class <select id="gcs">${T.top5.map((t) => `<option value="${t.class_index}">${esc(t.label)}</option>`).join("")}</select><button class="p" onclick="gcam()">Compute Grad-CAM</button> <span id="gcm" class="mu"></span></div><div id="gco"></div>`;
}
async function gcam() {
  $("gcm").textContent = "Computing…";
  try {
    const r = await J("/api/cnn/gradcam", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ trace_id: T.trace_id, class_index: +$("gcs").value }),
    });
    $("gcm").textContent = "";
    $("gco").innerHTML =
      `<div class="row"><div><div class="hw"><img src="${r.crop}"><img id="gh" src="${r.heat}" style="opacity:.5"></div><div>Overlay <input type="range" min="0" max="100" value="50" oninput="$('gh').style.opacity=this.value/100"></div></div>
<div><p><b>Class:</b> ${esc(r.label)}<br><b>Layer:</b> ${esc(r.layer)}</p><p>Each of the 512 final feature maps is weighted by the average gradient of the class score with respect to that map. The weighted maps are summed, negatives are removed with ReLU, and the 7×7 result is enlarged to 224×224. Red marks regions that raised this class score.</p>
<p class="mu">Grad-CAM shows where the class score is sensitive in the image. It is a visual hint, not proof of the model’s reasoning.</p></div></div>`;
  } catch (e) {
    $("gcm").textContent = e.message;
    $("gcm").className = "err";
  }
}
// Network view: stacks of the 5 most active real feature maps per stage.
const VOL = [
  ["Conv 7×7 + BN + ReLU<br>64 maps", "relu", ["conv1", "bn1", "relu"], 104],
  ["Max pooling<br>64 maps", "maxpool", ["maxpool"], 84],
  ["Residual layer 1<br>64 maps", "layer1", ["layer1"], 72],
  ["Residual layer 2<br>128 maps", "layer2", ["layer2"], 62],
  ["Residual layer 3<br>256 maps", "layer3", ["layer3"], 54],
  ["Residual layer 4<br>512 maps", "layer4", ["layer4"], 46],
];
// URL of a feature-map PNG.
const U = (lid, ch, s) => `/api/cnn/trace/${T.trace_id}/layer/${lid}/feature-map/${ch}?size=${s}`;
let tk = 0,
  FIL = {};
// Fetch every layer's details once so the network view and tooltips respond instantly.
async function prefetch() {
  await Promise.all(
    ["conv1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool", "fc"].map(async (id) => {
      det[id] = await J(`/api/cnn/trace/${T.trace_id}/layer/${id}`);
    }),
  );
}
// Build the network view; flat() paints the 512 pooled features, fo() the connections to the top-5 classes.
function nv() {
  $("nvc").hidden = false;
  const ar = '<div class="ar2">→</div>';
  let h = `<div><div class="vol" style="width:150px;height:150px"><img data-h="in" src="${T.preprocessing.steps[3].image}" style="left:0;top:0;width:150px;height:150px;image-rendering:auto"><div class="kbox" data-h="kernel"></div></div><div class="vl">Input image<br>224×224×3</div></div>`;
  VOL.forEach(([lab, lid, ids, S]) => {
    const o = det[lid].channels.order.slice(0, 5);
    h +=
      ar +
      `<div><div class="vol" data-ids="${ids.join(",")}" style="width:${S + 36}px;height:${S + 36}px">${o.map((ch, k) => `<img data-h="vc:${lid}:${ch}" src="${U(lid, ch, S * 2)}" style="width:${S}px;height:${S}px;left:${k * 9}px;top:${36 - k * 9}px;z-index:${10 - k}">`).join("")}</div><div class="vl">${lab}</div></div>`;
  });
  h +=
    ar +
    `<div><canvas id="fl" data-h="flat" width="8" height="64"></canvas><div class="vl">Flatten (avg-pool)<br>512 values</div></div>` +
    ar +
    `<div><svg id="fo" width="350" height="270"></svg><div class="vl">Fully connected → Softmax</div></div>`;
  $("nv").innerHTML = h;
  flat();
  fo();
  nvStatus();
}
function flat() {
  const v = det.avgpool.extra.vector,
    c = $("fl").getContext("2d"),
    m = Math.max(...v) || 1;
  v.forEach((x, i) => {
    c.fillStyle = `rgb(${(30 + (x / m) * 20) | 0},${(60 + (x / m) * 195) | 0},${(90 + (x / m) * 165) | 0})`;
    c.fillRect(i % 8, (i / 8) | 0, 1, 1);
  });
}
function fo() {
  const E = det.fc.extra.edges,
    P = T.top5.map((t) => t.score),
    pm = Math.max(...P),
    mx = Math.max(...E.contrib.flat().map(Math.abs)) || 1,
    vm = Math.max(...E.values) || 1;
  let s = "";
  E.contrib.forEach((r, i) =>
    r.forEach((c, j) => {
      s += `<line data-h="fe:${i}:${j}" x1="22" y1="${24 + i * 30}" x2="166" y2="${40 + j * 50}" stroke="${c >= 0 ? "#22d3ee" : "#ff5a36"}" stroke-opacity="${0.15 + (0.75 * Math.abs(c)) / mx}" stroke-width="${0.6 + (4 * Math.abs(c)) / mx}"/>`;
    }),
  );
  E.values.forEach(
    (v, i) =>
      (s += `<circle data-h="fn:${i}" cx="14" cy="${24 + i * 30}" r="8" fill="#fff" fill-opacity="${0.15 + (0.85 * v) / vm}" stroke="#888"/>`),
  );
  P.forEach((p, j) => {
    const w = Math.max(p * 110, 2);
    s += `<circle data-h="on:${j}" cx="176" cy="${40 + j * 50}" r="10" fill="#fff" fill-opacity="${0.12 + (0.88 * p) / pm}" stroke="#888"/><text x="192" y="${37 + j * 50}" fill="#e6e9f2" font-size="11">${esc(T.top5[j].label.slice(0, 20))}</text><rect x="192" y="${43 + j * 50}" width="${w}" height="6" rx="3" fill="#7c8cff"/><text x="${196 + w}" y="${50 + j * 50}" fill="#8b93aa" font-size="10">${pc(p)}</text>`;
  });
  $("fo").innerHTML = s;
}
// Colour the stacks green / blue according to replay progress.
function nvStatus() {
  document.querySelectorAll(".vol[data-ids]").forEach((v) => {
    const ix = v.dataset.ids.split(",").map((i) => LAY.findIndex((l) => l.id == i)),
      a = Math.min(...ix),
      b = Math.max(...ix);
    v.className = "vol " + (!T || cur < 0 ? "" : cur > b ? "done" : cur >= a ? "active" : "");
  });
}
// Cached fetch of one learned conv1 filter.
async function filt(ch) {
  return FIL[ch] || (FIL[ch] = await J(`/api/cnn/conv1-filter/${ch}`));
}
const stT = (lid, ch) => {
  const c = det[lid].channels;
  return `min ${c.min[ch]} · max ${c.max[ch]} · mean ${c.mean[ch]}`;
};
// Tooltip content for any element carrying data-h (input, kernel, maps, flatten cells, connections, outputs).
async function tipHTML(t, e) {
  const k = t.dataset.h.split(":"),
    c = k[0];
  if (c == "in")
    return `<b>Input</b><br>Your image after resize (256) and center-crop (224). Normalised values enter the first convolution.`;
  if (c == "kernel") {
    const ch = det.relu.channels.order[0],
      f = await filt(ch);
    return `<b>Convolution kernel</b> <span class="mu">(marker enlarged)</span><br>A 7×7×3 filter slides over the image with stride 2 and padding 3. Shown: the filter of the most active channel (${ch}).<br><img src="${f.image}" width="98" style="image-rendering:pixelated">`;
  }
  if (c == "vc") {
    const lid = k[1],
      ch = +k[2];
    let h = `<b>${esc(INFO.layers.find((l) => l.id == lid).name)}</b> · channel ${ch}<br>output ${sh(det[lid].shapes.out)}<br><span class="mu">${stT(lid, ch)}</span><br><img src="${U(lid, ch, 192)}" width="150" style="image-rendering:pixelated">`;
    if (lid == "relu" || lid == "maxpool") {
      const f = await filt(ch);
      h +=
        `<br><b>Learned 7×7 filter behind this map</b> <span class="mu">(weights ${f.min} … ${f.max})</span><br><img src="${f.image}" width="84" style="image-rendering:pixelated"><br><span class="mu">red-channel weights:</span>` +
        tbl(f.kernel_r.map((r) => r.map((v) => v.toFixed(1))));
    } else
      h += `<br><span class="mu">Produced by this stage’s 3×3 convolutions (2 residual blocks). Channel ${ch} of ${det[lid].channels.count}.</span>`;
    return h;
  }
  if (c == "flat") {
    const i = Math.min(511, ((e.offsetY / 4) | 0) * 8 + ((e.offsetX / 4) | 0));
    return `<b>Pooled feature ${i}</b> = ${det.avgpool.extra.vector[i]}<br>Average of the 7×7 map of layer 4, channel ${i}.<br><img src="${U("layer4", i, 96)}" width="96" style="image-rendering:pixelated">`;
  }
  const E = det.fc.extra.edges,
    i = +k[1],
    j = +k[2];
  if (c == "fe")
    return `<b>${esc(E.classes[j])}</b> ← pooled feature ${E.channels[i]}<br>value ${E.values[i]} × weight ${E.weights[i][j]} = <b>${E.contrib[i][j]}</b><br><span class="mu">Contribution to this class’s logit. Only the 8 strongest of 512 features are drawn.</span>`;
  if (c == "fn")
    return `<b>Pooled feature ${E.channels[i]}</b> = ${E.values[i]}<br><img src="${U("layer4", E.channels[i], 96)}" width="96" style="image-rendering:pixelated">`;
  const o = T.top5[i];
  return `<b>${esc(o.label)}</b><br>logit ${o.logit} → softmax score ${pc(o.score)}<br><span class="mu">logit = Σ weight × feature over all 512 features + bias.</span>`;
}
// Hover tooltip.
document.addEventListener("mousemove", async (e) => {
  const t = e.target.closest && e.target.closest("[data-h]"),
    el = $("tip");
  if (!t || !T || !det.fc) {
    el.style.display = "none";
    return;
  }
  const my = ++tk;
  let h;
  try {
    h = await tipHTML(t, e);
  } catch (x) {
    h = "Loading…";
  }
  if (my != tk) return;
  el.innerHTML = h;
  el.style.display = "block";
  el.style.left = Math.min(e.clientX + 16, innerWidth - 310) + "px";
  el.style.top = Math.min(e.clientY + 16, innerHeight - 280) + "px";
});
// Start-up: load the model description so layers can be read before any image is uploaded.
(async () => {
  try {
    INFO = await J("/api/cnn/model-info");
    LAY = INFO.layers;
    strip();
    insp();
  } catch (e) {
    msg("Could not load model info: " + e.message, 1);
  }
})();
