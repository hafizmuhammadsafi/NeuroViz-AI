/*
 * NeuroViz AI - Digit Lab, part 1 (loaded by digit.html): a small fully connected network
 * (input -> 10 -> 8 -> 10) that learns 5x7 digit glyphs live in the browser, with a step-by-step
 * forward / loss / backprop / weight-update walkthrough.
 * Part 2 (mini CNN lab, multi-digit numbers, grid resizing) is in digit-cnn.js and shares these globals.
 */

// 5x7 pixel glyphs of the digits 0-9 (1 = ink). G holds the glyphs resampled to the chosen grid size.
const F =
  "01110 10001 10011 10101 11001 10001 01110|00100 01100 00100 00100 00100 00100 01110|01110 10001 00001 00010 00100 01000 11111|11110 00001 00001 01110 00001 00001 11110|00010 00110 01010 10010 11111 00010 00010|11111 10000 11110 00001 00001 10001 01110|00110 01000 10000 11110 10001 10001 01110|11111 00001 00010 00100 01000 01000 01000|01110 10001 10001 01110 10001 10001 01110|01110 10001 10001 01111 00001 00010 01100"
    .split("|")
    .map((s) => s.replace(/ /g, "").split("").map(Number));
// Helpers: $ = element lookup, f = 3-decimal format, cnt = neurons per layer [input, 10, 8, 10],
// ly = y position of a neuron in the diagram, cl = deep copy.
const $ = (id) => document.getElementById(id),
  f = (v) => v.toFixed(3),
  cnt = [35, 10, 8, 10],
  ly = (n, j) => 180 + (j - (n - 1) / 2) * 30,
  cl = (o) => JSON.parse(JSON.stringify(o));
// Grid size GW x GH, glyph set G, drawn pixels x, selected target digit tgt, samp() = glyph with randomly flipped pixels (noise).
let GW = 5,
  GH = 7,
  G = F,
  buildGrid,
  xs = [],
  tgts = [3],
  cur = 0;
const samp = (c, p) => G[c].map((v) => (Math.random() < p ? 1 - v : v));
// Network state: W / B = weights and biases, P = snapshot before the update, eta = learning rate,
// fw / fw2 = forward results before / after the update, gr = gradients, step = walkthrough step (0-8), H = loss history.
let W,
  B,
  P,
  eta = 0.1,
  x = G[3].slice(),
  tgt = 3,
  step = 0,
  sel = [1, 0],
  applied = false,
  fw,
  fw2,
  gr,
  training = false,
  tm = null,
  H = { t: [], v: [], a: [] };
// Fixed validation set of 300 noisy digits, used for the validation-loss curve.
const mkVal = () => Array.from({ length: 300 }, (_, i) => [samp(i % 10, 0.08), i % 10]);
let VAL = mkVal();
// Standard-normal random number (Box-Muller) for weight initialisation.
const rnd = () => Math.sqrt(-2 * Math.log(Math.random() || 1e-9)) * Math.cos(6.2832 * Math.random());
// He-initialised weights for the three weight layers and zero biases.
function init() {
  W = [];
  B = [];
  for (let l = 1; l < 4; l++) {
    W.push(
      Array.from({ length: cnt[l] }, () =>
        Array.from({ length: cnt[l - 1] }, () => rnd() * Math.sqrt(2 / cnt[l - 1])),
      ),
    );
    B.push(Array(cnt[l]).fill(0));
  }
  H = { t: [], v: [], a: [] };
}
// Forward pass: ReLU hidden layers, softmax output. Returns activations a and weighted sums z.
function fwd(inp) {
  const a = [inp],
    z = [];
  for (let l = 0; l < 3; l++) {
    const zl = W[l].map((r, j) => r.reduce((s, w, i) => s + w * a[l][i], B[l][j]));
    z.push(zl);
    if (l < 2) a.push(zl.map((v) => Math.max(0, v)));
    else {
      const m = Math.max(...zl),
        e = zl.map((v) => Math.exp(v - m)),
        s = e.reduce((p, c) => p + c);
      a.push(e.map((v) => v / s));
    }
  }
  return { a, z };
}
// Backprop for softmax + cross-entropy (delta = p - y) and ReLU hidden layers; returns deltas and weight gradients.
function bwd(o, y) {
  const d = [];
  d[2] = o.a[3].map((p, k) => p - (k == y ? 1 : 0));
  for (let l = 1; l >= 0; l--)
    d[l] = o.z[l].map((zv, j) => (zv > 0 ? W[l + 1].reduce((s, r, k) => s + r[j] * d[l + 1][k], 0) : 0));
  return { d, gW: W.map((M, l) => M.map((r, j) => r.map((_, i) => d[l][j] * o.a[l][i]))) };
}
// Apply / undo one gradient-descent update on the single drawn image (step 8 of the walkthrough).
function unapply() {
  if (applied) {
    const c = cl(P);
    W = c[0];
    B = c[1];
    applied = false;
  }
}
function doApply() {
  gr.gW.forEach((M, l) =>
    M.forEach((r, j) => {
      r.forEach((v, i) => (W[l][j][i] -= eta * v));
      B[l][j] -= eta * gr.d[l][j];
    }),
  );
  applied = true;
  fw2 = fwd(x);
}
// Recompute forward pass, gradients and the view for the current drawing.
function run() {
  xs[cur] = x;
  tgts[cur] = tgt;
  unapply();
  P = cl([W, B]);
  fw = fwd(x);
  gr = bwd(fw, tgt);
  if (step >= 8) doApply();
  render();
}
// Walkthrough controls (steps 0-8) and auto-play.
function go(s) {
  s = Math.max(0, Math.min(8, s));
  if (s >= 8 && !applied) doApply();
  if (s < 8 && applied) unapply();
  step = s;
  render();
}
function play() {
  if (tm) {
    clearInterval(tm);
    tm = null;
    $("pl").textContent = "▶ Play";
    return;
  }
  if (step >= 8) go(0);
  $("pl").textContent = "⏸ Pause";
  tm = setInterval(() => {
    if (step >= 8) play();
    else go(step + 1);
  }, +$("sp").value);
}
// Zero-filled gradient accumulators.
const Z = () => [W.map((M) => M.map((r) => r.map(() => 0))), B.map((b) => b.map(() => 0))];
// Train for n epochs (each = 50 mini-batches of 16 noisy digits); track training / validation loss and accuracy.
function train(n) {
  if (training) return;
  unapply();
  training = true;
  let e = 0;
  $("st").textContent = "Training…";
  (function L() {
    let tl = 0;
    for (let b = 0; b < 50; b++) {
      const [gw, gb] = Z();
      for (let k = 0; k < 16; k++) {
        const c = (Math.random() * 10) | 0,
          o = fwd(samp(c, 0.06)),
          g = bwd(o, c);
        tl -= Math.log(o.a[3][c] + 1e-12);
        g.d.forEach((dl, l) =>
          dl.forEach((dv, j) => {
            gb[l][j] += dv;
            g.gW[l][j].forEach((v, i) => (gw[l][j][i] += v));
          }),
        );
      }
      W.forEach((M, l) =>
        M.forEach((r, j) => {
          B[l][j] -= (eta * gb[l][j]) / 16;
          r.forEach((_, i) => (r[i] -= (eta * gw[l][j][i]) / 16));
        }),
      );
    }
    let vl = 0,
      ok = 0;
    VAL.forEach(([v, c]) => {
      const p = fwd(v).a[3];
      vl -= Math.log(p[c] + 1e-12);
      if (p.indexOf(Math.max(...p)) == c) ok++;
    });
    H.t.push(tl / 800);
    H.v.push(vl / 300);
    H.a.push(ok / 3);
    chart();
    if (++e < n) requestAnimationFrame(L);
    else {
      training = false;
      run();
    }
  })();
}
// Draw the loss curves and the status line.
function chart() {
  const n = H.t.length,
    mx = Math.max(...H.t, ...H.v, 0.1),
    pt = (a) => a.map((v, i) => `${30 + (i * 360) / Math.max(n - 1, 1)},${105 - (v / mx) * 90}`).join(" ");
  $("ch").innerHTML =
    `<polyline fill="none" stroke="var(--ac)" stroke-width="2" points="${pt(H.t)}"/><polyline fill="none" stroke="var(--neg)" stroke-width="2" points="${pt(H.v)}"/><line x1="30" y1="105" x2="390" y2="105" stroke="var(--bd)"/><text x="2" y="18" font-size="10" fill="var(--mu)">${mx.toFixed(2)}</text><text x="2" y="105" font-size="10" fill="var(--mu)">0</text><text x="30" y="118" font-size="10" fill="var(--mu)">epochs →</text>`;
  if (n)
    $("st").textContent =
      `Epoch ${n} · train loss ${f(H.t[n - 1])} · validation loss ${f(H.v[n - 1])} · validation accuracy ${H.a[n - 1].toFixed(1)}%`;
}
// Narration of the 9 walkthrough steps (title + explanation).
const NAR = [
  [
    "Step 0 · Input layer",
    () =>
      `Your drawing is ${GW}×${GH} = ${cnt[0]} pixels (1 = ink, 0 = blank). Each pixel is one input neuron. Press <b>Next</b> to send the image forward.`,
  ],
  [
    "Step 1 · Forward: hidden layer 1",
    () =>
      `Each of the 10 neurons takes all ${cnt[0]} pixels, multiplies each by its own weight, adds a bias and sums: z = Σ w·a + b. ReLU then keeps positive values and zeroes negatives. Brighter neuron = larger activation.`,
  ],
  [
    "Step 2 · Forward: hidden layer 2",
    () =>
      `Same calculation, but the inputs are now the 10 activations from layer 1. Deeper layers combine simple features into more complex ones.`,
  ],
  [
    "Step 3 · Forward: output + softmax",
    () => {
      const p = fw.a[3],
        k = p.indexOf(Math.max(...p));
      return `The 10 output scores z go through softmax, p = eᶻ / Σeᶻ, giving probabilities. The network predicts <b>${k}</b> with ${(p[k] * 100).toFixed(1)}% confidence.`;
    },
  ],
  [
    "Step 4 · Loss",
    () =>
      `The correct label is <b>${tgt}</b> (green ring). Cross-entropy loss L = −ln(p${tgt}) = −ln(${f(fw.a[3][tgt])}) = <b>${f(-Math.log(fw.a[3][tgt] + 1e-12))}</b>. The lower the probability given to the right digit, the larger the loss.`,
  ],
  [
    "Step 5 · Backprop: output layer",
    () =>
      `Arrows now flow backward. For softmax with cross-entropy the chain rule simplifies to δ = p − y. Red = δ > 0 (output too high), blue = δ < 0 (the correct digit was too low).`,
  ],
  [
    "Step 6 · Backprop: hidden layer 2",
    () =>
      `δ = (Σ W·δ_next) × ReLU′(z). The error travels back through the same weights. Neurons that were off (z ≤ 0) have ReLU′ = 0, so they receive no blame and get no update.`,
  ],
  [
    "Step 7 · Backprop: hidden layer 1",
    () =>
      `The same rule once more. Now every neuron knows its δ, so every weight’s gradient is simply ∂L/∂w = δ(this neuron) × a(input to that weight).`,
  ],
  [
    "Step 8 · Gradient descent update",
    () => {
      const a = fw.a[3][tgt],
        b = fw2.a[3][tgt];
      return `Every weight and bias moves a small step against its gradient: w_new = w_old − η·∂L/∂w with η = ${eta}. For this one image, p(${tgt}) goes ${(a * 100).toFixed(1)}% → <b>${(b * 100).toFixed(1)}%</b> and loss ${f(-Math.log(a + 1e-12))} → <b>${f(-Math.log(b + 1e-12))}</b>. Step back and forth to compare the weights before and after.`;
    },
  ],
];
// Neuron inspector for the selected neuron.
function insp() {
  const [l, j] = sel,
    a0 = fw.a[l - 1],
    w = P[0][l - 1][j],
    b = P[1][l - 1][j],
    z = fw.z[l - 1][j];
  const top = w
    .map((wi, i) => [wi, a0[i]])
    .sort((p, q) => Math.abs(q[0] * q[1]) - Math.abs(p[0] * p[1]))
    .slice(0, 3)
    .map((t) => `(${f(t[0])}×${f(t[1])})`)
    .join(" + ");
  let h = `<b>${["", "Hidden 1", "Hidden 2", "Output"][l]} · neuron ${j}</b><br>`;
  if (step >= l)
    h +=
      `z = Σ w·a + b<br>= ${top} + … ${w.length - 3} more terms + (b = ${f(b)})<br>= <b>${f(z)}</b><br>` +
      (l < 3
        ? `ReLU(z) = <b>${f(fw.a[l][j])}</b>`
        : `softmax → p = <b>${(fw.a[3][j] * 100).toFixed(1)}%</b>`);
  else h += "Not computed yet. Press Next.";
  if (step >= 8 - l && step >= 5) {
    const d = gr.d[l - 1][j];
    h += `<br><br>δ = ∂L/∂z = <b>${f(d)}</b> and ∂L/∂b = ${f(d)}`;
    if (step >= 8) {
      let bi = 0;
      a0.forEach((v, i) => {
        if (Math.abs(v) > Math.abs(a0[bi])) bi = i;
      });
      const g = d * a0[bi];
      h += `<br>Weight from input #${bi}: ∂L/∂w = δ·a = ${f(g)}<br>w_new = ${f(w[bi])} − ${eta}×(${f(g)}) = <b>${f(W[l - 1][j][bi])}</b>`;
    }
  }
  return h;
}
// Draw the network SVG for the current step (forward / backward animation; colour = activation or delta).
function draw() {
  const ex = [98, 250, 400],
    tx = [250, 400, 560];
  let s = "";
  const act = (e) =>
    step == 8 || (step >= 1 && step <= 3 && step - 1 == e) || (step >= 5 && step <= 7 && 7 - step == e);
  for (let e = 0; e < 3; e++) {
    const A = act(e),
      c = A ? (step >= 5 && step < 8 ? "bk" : "fl") : "",
      m = Math.max(...W[e].flat().map(Math.abs)) || 1;
    if (e == 0) {
      const nr = W[0].map((r) => Math.hypot(...r)),
        mn = Math.max(...nr);
      W[0].forEach((r, j) => {
        const q = r.reduce((u, w, i) => u + w * x[i], 0);
        s += `<line class="${c}" x1="98" y1="180" x2="239" y2="${ly(10, j)}" stroke="${q >= 0 ? "var(--pos)" : "var(--neg)"}" stroke-width="1.5" stroke-opacity="${(0.1 + (0.8 * nr[j]) / mn) * (A ? 1 : 0.3)}"/>`;
      });
    } else
      W[e].forEach((r, j) =>
        r.forEach((w, i) => {
          s += `<line class="${c}" x1="${ex[e] + 11}" y1="${ly(cnt[e], i)}" x2="${tx[e] - 11}" y2="${ly(cnt[e + 1], j)}" stroke="${w > 0 ? "var(--pos)" : "var(--neg)"}" stroke-opacity="${(0.08 + (0.9 * Math.abs(w)) / m) * (A ? 1 : 0.3)}"/>`;
        }),
      );
  }
  const cz = Math.min(80 / GW, 130 / GH);
  x.forEach((v, i) => {
    s += `<rect x="${14 + (i % GW) * cz}" y="${180 - (GH * cz) / 2 + ((i / GW) | 0) * cz}" width="${cz - 1}" height="${cz - 1}" rx="1" fill="var(--ac)" fill-opacity="${v ? 1 : 0.08}"/>`;
  });
  for (let l = 1; l < 4; l++)
    for (let j = 0; j < cnt[l]; j++) {
      let fill = "var(--bd)",
        op = 1;
      if (step >= 8 - l && step >= 5) {
        const d = gr.d[l - 1][j],
          m = Math.max(...gr.d[l - 1].map(Math.abs)) || 1;
        fill = d > 0 ? "var(--neg)" : "var(--pos)";
        op = 0.15 + (0.85 * Math.abs(d)) / m;
      } else if (step >= l) {
        const a = fw.a[l][j],
          m = Math.max(...fw.a[l]) || 1;
        fill = "var(--ac)";
        op = 0.12 + (0.88 * a) / m;
      }
      const on = sel[0] == l && sel[1] == j,
        ring = l == 3 && j == tgt && step >= 4;
      s += `<circle cx="${tx[l - 1]}" cy="${ly(cnt[l], j)}" r="11" fill="${fill}" fill-opacity="${op}" stroke="${ring ? "#16a34a" : on ? "var(--tx)" : "var(--mu)"}" stroke-width="${ring || on ? 3 : 1}" onclick="pick(${l},${j})" onmousemove="tipN(event,${l},${j})" onmouseleave="tipOff()"/>`;
      if (l == 3)
        s += `<text x="580" y="${ly(10, j) + 4}" font-size="12" fill="var(--tx)">${j}${step >= 3 ? " · " + (fw.a[3][j] * 100).toFixed(0) + "%" : ""}</text>`;
    }
  [
    ["Input (" + cnt[0] + ")", 56],
    ["Hidden 1 (10)", 250],
    ["Hidden 2 (8)", 400],
    ["Output (10)", 590],
  ].forEach(
    ([t, px]) =>
      (s += `<text x="${px}" y="20" font-size="12" text-anchor="middle" fill="var(--mu)">${t}</text>`),
  );
  $("nn").innerHTML = s;
}
// Selecting neurons, full re-render, loading digits, adding noise, clearing, resetting weights.
function pick(l, j) {
  sel = [l, j];
  render();
}
function render() {
  draw();
  $("nt").textContent = NAR[step][0];
  $("nb").innerHTML = NAR[step][1]();
  $("ib").innerHTML = insp();
  $("sl").textContent = `step ${step} / 8`;
  [...$("g").children].forEach((c, i) => (c.className = x[i] ? "c on" : "c"));
  const p = fw.a[3],
    k = p.indexOf(Math.max(...p));
  $("pr").innerHTML = `Selected digit #${cur + 1}: prediction <b>${k}</b> (${(p[k] * 100).toFixed(0)}%)`;
  const ps = xs.map((v) => {
    const q = fwd(v).a[3];
    return q.indexOf(Math.max(...q));
  });
  $("num").innerHTML = `Number read: <b style="font-size:24px;letter-spacing:4px">${ps.join("")}</b>`;
  $("sl2").innerHTML =
    xs
      .map(
        (v, i) => `<button${i == cur ? ' class="p"' : ""} onclick="slot(${i})">#${i + 1} → ${ps[i]}</button>`,
      )
      .join("") + ` <button onclick="addD(1)">+ digit</button><button onclick="addD(-1)">− digit</button>`;
  $("ev").textContent = eta.toFixed(2);
}
function load(k) {
  x = G[k].slice();
  tgt = k;
  $("tg").value = k;
  run();
}
function noise() {
  for (let n = 0; n < 3; n++) {
    const i = (Math.random() * cnt[0]) | 0;
    x[i] = 1 - x[i];
  }
  run();
}
function clr() {
  x = x.map(() => 0);
  run();
}
function reinit() {
  unapply();
  init();
  chart();
  $("st").textContent = "Random weights. Train to see it learn.";
  run();
}
// Hover tooltip for neurons.
function tipShow(e, h) {
  const t = $("tip");
  t.innerHTML = h;
  t.style.display = "block";
  t.style.left = Math.min(e.clientX + 14, innerWidth - 300) + "px";
  t.style.top = Math.min(e.clientY + 14, innerHeight - 200) + "px";
}
function tipOff() {
  $("tip").style.display = "none";
}
function tipN(e, l, j) {
  const w = W[l - 1][j],
    a0 = fw.a[l - 1],
    tt = w
      .map((wi, i) => [i, wi * a0[i]])
      .sort((p, q) => Math.abs(q[1]) - Math.abs(p[1]))
      .slice(0, 3)
      .map((t) => `input ${t[0]}: ${f(t[1])}`)
      .join("<br>");
  tipShow(
    e,
    `<b>${["", "Hidden 1", "Hidden 2", "Output"][l]} · neuron ${j}${l == 3 ? " (digit " + j + ")" : ""}</b><br>z = ${f(fw.z[l - 1][j])}, bias ${f(B[l - 1][j])}<br>a = ${f(fw.a[l][j])}<br><span class="mu">strongest contributions:</span><br>${tt}`,
  );
}
// Start-up: drawing grid with pointer events, digit buttons, controls, then the first training run.
(function () {
  const g = $("g");
  let drag = 0,
    pv = 1;
  buildGrid = () => {
    g.innerHTML = "";
    g.style.setProperty("--gw", GW);
    g.style.setProperty("--cs", Math.max(14, Math.min(30, Math.floor(240 / GW))) + "px");
    for (let i = 0; i < GW * GH; i++) {
      const d = document.createElement("div");
      d.className = "c";
      d.dataset.i = i;
      g.appendChild(d);
    }
  };
  buildGrid();
  const hit = (e) => {
    const t = document.elementFromPoint(e.clientX, e.clientY);
    if (t && t.dataset && t.dataset.i != null && x[+t.dataset.i] != pv) {
      x[+t.dataset.i] = pv;
      run();
    }
  };
  g.onpointerdown = (e) => {
    if (e.target.dataset.i == null) return;
    pv = 1 - x[+e.target.dataset.i];
    drag = 1;
    hit(e);
  };
  g.onpointermove = (e) => {
    if (drag) hit(e);
  };
  addEventListener("pointerup", () => (drag = 0));
  for (let k = 0; k < 10; k++) {
    $("dg").innerHTML += `<button onclick="load(${k})">${k}</button>`;
    $("tg").innerHTML += `<option>${k}</option>`;
  }
  $("tg").value = 3;
  $("tg").onchange = (e) => {
    tgt = +e.target.value;
    run();
  };
  $("er").oninput = (e) => {
    eta = +e.target.value;
    run();
  };
  init();
  run();
  train(40);
})();
