/*
 * NeuroViz AI - Digit Lab, part 2 (loaded by digit.html after digit.js, whose globals it uses):
 *  - multi-digit numbers (digit slots), grid resizing
 *  - mini CNN lab: fixed, hand-chosen 3x3 filters -> ReLU -> 2x2 max-pool, twice, then flatten.
 *    Runs fully in the browser; for a real pretrained network see the CNN Explorer (ResNet18).
 */

// Multi-digit number: switch digit slot (#1, #2 ...), add / remove a slot (max 8), load a typed number.
function slot(i) {
  xs[cur] = x;
  tgts[cur] = tgt;
  cur = i;
  x = xs[i];
  tgt = tgts[i];
  $("tg").value = tgt;
  run();
}
function addD(d) {
  xs[cur] = x;
  tgts[cur] = tgt;
  if (d > 0) {
    if (xs.length < 8) {
      xs.push(x.map(() => 0));
      tgts.push(0);
      slot(xs.length - 1);
    }
  } else if (xs.length > 1) {
    xs.pop();
    tgts.pop();
    cur = Math.min(cur, xs.length - 1);
    x = xs[cur];
    tgt = tgts[cur];
    $("tg").value = tgt;
    run();
  }
}
function loadNum() {
  const d = [...$("nm").value]
    .filter((c) => c >= "0" && c <= "9")
    .slice(0, 8)
    .map(Number);
  if (!d.length) return;
  tgts = d;
  xs = d.map((k) => G[k].slice());
  cur = 0;
  x = xs[0];
  tgt = d[0];
  $("tg").value = tgt;
  run();
}
// Change the input grid size, rebuild glyphs and validation set, then retrain.
function resize() {
  if (training) return;
  GW = Math.max(4, Math.min(16, +$("gw").value || 5));
  GH = Math.max(4, Math.min(16, +$("gh").value || 7));
  $("gw").value = GW;
  $("gh").value = GH;
  G = F.map((g) => {
    const o = [];
    for (let r = 0; r < GH; r++)
      for (let c = 0; c < GW; c++) o.push(g[(((r * 7) / GH) | 0) * 5 + (((c * 5) / GW) | 0)]);
    return o;
  });
  cnt[0] = GW * GH;
  tgts[cur] = tgt;
  xs = tgts.map((t) => G[t].slice());
  x = xs[cur];
  VAL = mkVal();
  buildGrid();
  reinit();
  train(40);
}
// Fixed 3x3 filters: layer 1 (edges, blur, sharpen) and layer 2 (diagonals, blob, smooth).
const K1 = [
  ["Vertical edges (Sobel-x)", [-1, 0, 1, -2, 0, 2, -1, 0, 1]],
  ["Horizontal edges (Sobel-y)", [-1, -2, -1, 0, 0, 0, 1, 2, 1]],
  ["Blur (average)", Array(9).fill(1 / 9)],
  ["Sharpen", [0, -1, 0, -1, 4, -1, 0, -1, 0]],
];
const K2 = [
  ["Diagonal /", [0, 1, 2, -1, 0, 1, -2, -1, 0]],
  ["Diagonal \\", [2, 1, 0, 1, 0, -1, 0, -1, -2]],
  ["Blob detector", [-1, -1, -1, -1, 8, -1, -1, -1, -1]],
  ["Smooth", Array(9).fill(1 / 9)],
];
// C = computed maps of the loaded image, cS = stages revealed so far, kt = format a kernel as text.
let C = {},
  cS = 1;
const kt = (k) =>
  '<span class="mono">' +
  [0, 3, 6]
    .map((i) =>
      k
        .slice(i, i + 3)
        .map((v) => v.toFixed(1))
        .join(" "),
    )
    .join("<br>") +
  "</span>";
// 3x3 convolution with zero padding, averaged over the input channels.
function conv(ins, w, h, k) {
  const o = new Float32Array(w * h);
  for (let py = 0; py < h; py++)
    for (let px = 0; px < w; px++) {
      let s = 0;
      for (const m of ins)
        for (let dy = -1; dy < 2; dy++)
          for (let dx = -1; dx < 2; dx++) {
            const yy = py + dy,
              xx = px + dx;
            if (yy >= 0 && yy < h && xx >= 0 && xx < w) s += m[yy * w + xx] * k[(dy + 1) * 3 + dx + 1];
          }
      o[py * w + px] = s / ins.length;
    }
  return o;
}
// 2x2 max pooling.
function pool(m, w, h) {
  const W2 = w / 2,
    o = new Float32Array((W2 * h) / 2);
  for (let py = 0; py < h / 2; py++)
    for (let px = 0; px < W2; px++)
      o[py * W2 + px] = Math.max(
        m[2 * py * w + 2 * px],
        m[2 * py * w + 2 * px + 1],
        m[(2 * py + 1) * w + 2 * px],
        m[(2 * py + 1) * w + 2 * px + 1],
      );
  return o;
}
// Draw an array as a min-max-scaled grayscale canvas.
function cv(a, w, h, sz, sh) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  c.style.cssText = `width:${sz}px;height:${sh || sz}px;image-rendering:pixelated;border:1px solid var(--bd);border-radius:4px`;
  const g = c.getContext("2d"),
    d = g.createImageData(w, h);
  let mn = 1e9,
    mx = -1e9;
  for (const v of a) {
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
  const r = mx - mn || 1;
  for (let i = 0; i < w * h; i++) {
    const v = (255 * (a[i] - mn)) / r;
    d.data.set([v, v, v, 255], i * 4);
  }
  g.putImageData(d, 0, 0);
  return c;
}
// Wrap a canvas with a caption.
const lab = (e, t) => {
  const d = document.createElement("div");
  d.style.cssText = "text-align:center;font-size:11px;color:var(--mu)";
  d.append(e);
  d.insertAdjacentHTML("beforeend", '<div style="max-width:140px;margin:auto">' + t + "</div>");
  return d;
};
// ReLU over a feature map.
const rl = (m) => m.map((v) => Math.max(0, v));
// The 8 pipeline stages: title, explanation and the maps to show.
const ST = [
  [
    "Input image becomes numbers",
    "The picture is resized to 40×40 and turned to grayscale. Each pixel is a number from 0 (black) to 1 (white). The CNN only ever sees this grid of numbers.",
    () => [
      [C.t, "your image"],
      [cv(C.g, 40, 40, 120), "grayscale 40×40"],
    ],
  ],
  [
    "Convolution layer 1: 4 filters of 3×3",
    "Each 3×3 filter slides over the image. At every position it multiplies 9 pixels by 9 weights and adds them up: out = Σ w·pixel. Different filters respond to edges, smoothness or sharpness. 4 filters give 4 feature maps of 40×40 (brightness is normalised per map).",
    () => C.c1.map((m, i) => [cv(m, 40, 40, 96), K1[i][0] + "<br>" + kt(K1[i][1])]),
  ],
  [
    "ReLU",
    "Negative responses are set to zero, a = max(0, z). Only the places where a filter really fired stay bright.",
    () => C.r1.map((m, i) => [cv(m, 40, 40, 96), K1[i][0]]),
  ],
  [
    "Max pooling 2×2",
    "Each 2×2 block is replaced by its largest value, so 40×40 shrinks to 20×20. Strong features survive, and the network becomes tolerant to small shifts.",
    () => C.p1.map((m, i) => [cv(m, 20, 20, 96), K1[i][0]]),
  ],
  [
    "Convolution layer 2: 4 filters over 4 channels",
    "Now each filter slides over all 4 maps at once and adds the results, combining simple edges into richer patterns (corners, curves, blobs). Output: 4 maps of 20×20.",
    () => C.c2.map((m, i) => [cv(m, 20, 20, 96), K2[i][0] + "<br>" + kt(K2[i][1])]),
  ],
  ["ReLU", "Again, negative values become zero.", () => C.r2.map((m, i) => [cv(m, 20, 20, 96), K2[i][0]])],
  [
    "Max pooling 2×2",
    "20×20 shrinks to 10×10. These 4 small maps are the CNN’s compact description of the image.",
    () => C.p2.map((m, i) => [cv(m, 10, 10, 96), K2[i][0]]),
  ],
  [
    "Flatten and feature summary",
    "The 4 maps of 10×10 are flattened into one vector of 400 numbers. In a full CNN this vector feeds dense layers and a softmax that outputs class probabilities (cat, dog, wall…). That last step needs weights trained on millions of labelled images, so this browser-only lab stops here; the CNN Explorer runs a complete pretrained network.",
    () => {
      const fl = C.p2.flatMap((m) => [...m]),
        mn = C.p2.map((m) => m.reduce((a, v) => a + v, 0) / m.length),
        mx = Math.max(...mn) || 1,
        b = document.createElement("div");
      b.style.cssText = "text-align:left";
      b.innerHTML = mn
        .map(
          (v, i) =>
            `<div class="mono">${K2[i][0]}</div><div style="height:8px;width:${(v / mx) * 180}px;background:var(--ac);border-radius:4px"></div>`,
        )
        .join("");
      return [
        [cv(fl, 400, 1, 360, 16), "flattened vector: 400 numbers"],
        [b, "mean activation per final map"],
      ];
    },
  ],
];
// Show stages 0..cS; cGo moves the pointer.
function cRender() {
  const b = $("cb");
  b.innerHTML = "";
  ST.slice(0, cS + 1).forEach((s, i) => {
    const d = document.createElement("div");
    d.className = "stg";
    d.innerHTML = `<b>${i}. ${s[0]}</b><div class="mu">${s[1]}</div>`;
    const m = document.createElement("div");
    m.className = "mp";
    s[2]().forEach(([e, t]) => m.append(lab(e, t)));
    d.append(m);
    b.append(d);
  });
  $("cl").textContent = `layer ${cS} / 7`;
}
function cGo(n) {
  cS = Math.max(0, Math.min(7, n));
  cRender();
}
// Run the whole CNN pipeline on a 120x120 copy of the image (downscaled to 40x40 grayscale).
function cLoad(src) {
  const t = document.createElement("canvas");
  t.width = t.height = 120;
  const g = t.getContext("2d");
  g.fillStyle = "#fff";
  g.fillRect(0, 0, 120, 120);
  g.drawImage(src, 0, 0, 120, 120);
  t.style.cssText = "width:120px;height:120px;border:1px solid var(--bd);border-radius:4px";
  const s = document.createElement("canvas");
  s.width = s.height = 40;
  const h = s.getContext("2d");
  h.drawImage(t, 0, 0, 40, 40);
  const d = h.getImageData(0, 0, 40, 40).data,
    gy = new Float32Array(1600);
  for (let i = 0; i < 1600; i++)
    gy[i] = (0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2]) / 255;
  const c1 = K1.map((k) => conv([gy], 40, 40, k[1])),
    r1 = c1.map(rl),
    p1 = r1.map((m) => pool(m, 40, 40)),
    c2 = K2.map((k) => conv(p1, 20, 20, k[1])),
    r2 = c2.map(rl),
    p2 = r2.map((m) => pool(m, 20, 20));
  C = { t, g: gy, c1, r1, p1, c2, r2, p2 };
  cRender();
}
// Built-in sample image.
function cSample() {
  const c = document.createElement("canvas");
  c.width = c.height = 160;
  const g = c.getContext("2d");
  g.fillStyle = "#fff";
  g.fillRect(0, 0, 160, 160);
  g.fillStyle = "#111";
  g.beginPath();
  g.arc(52, 55, 30, 0, 6.3);
  g.fill();
  g.fillStyle = "#777";
  g.fillRect(92, 88, 52, 52);
  g.strokeStyle = "#222";
  g.lineWidth = 7;
  g.beginPath();
  g.moveTo(10, 150);
  g.lineTo(80, 95);
  g.stroke();
  cLoad(c);
}
$("cf").onchange = (e) => {
  const fl = e.target.files[0];
  if (!fl) return;
  const r = new FileReader();
  r.onload = () => {
    const im = new Image();
    im.onload = () => cLoad(im);
    im.src = r.result;
  };
  r.readAsDataURL(fl);
};
cSample();
