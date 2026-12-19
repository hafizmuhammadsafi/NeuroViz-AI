/*
 * NeuroViz AI - ANN Explorer (loaded by ann.html). Runs entirely in the browser; no server calls.
 *
 * Sections: 1 state and helpers | 2 network maths (forward / backward) | 3 dataset and training
 *           4 architecture editor | 5 diagram and step-through | 6 explanation panels
 *           7 training tab | 8 activation-functions tab | 9 rendering, tabs and tooltips
 * The same maths is available server-side in backend/app/services/ann_engine.py.
 */

// ---- 1. State and small helpers ----
// $ = element lookup, f = fixed-decimals formatter, esc = HTML-escape for user-typed feature names.
const $ = (id) => document.getElementById(id),
  f = (v, d = 3) => (+v).toFixed(d),
  esc = (s) =>
    String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
// Default architecture: three named input features and two hidden layers (neurons + activation).
const DF = () => [
  [
    { n: "Temperature", v: 0.6 },
    { n: "Age", v: 0.3 },
    { n: "Speed", v: 0.8 },
  ],
  [
    { n: 4, a: "relu" },
    { n: 3, a: "relu" },
  ],
];
// Global state: feat = input features, hid = hidden layers, outN = output neurons, mode = cls|reg,
// net = weights/biases/activations, ds = training set, H = loss/accuracy history, step = forward-pass step shown,
// sel = selected neuron [layer, index], ts = training state (idle|run|pause), ep = epochs done, lr = learning rate.
let feat,
  hid,
  outN = 2,
  mode = "cls",
  net,
  ds,
  H,
  step = 0,
  sel = [1, 0],
  ts = "idle",
  ep = 0,
  lr = 0.1,
  maxEp = 150,
  ak = "sigmoid",
  az = 0,
  tm = 0;
// sizes() = [inputs, ...hidden, outputs]; oact() = output activation; inp() = the input values typed by the user.
const sizes = () => [feat.length, ...hid.map((h) => h.n), outN],
  oact = () => (mode == "reg" ? "linear" : outN == 1 ? "sigmoid" : "softmax"),
  inp = () => feat.map((q) => +q.v || 0);
// Activation functions as [f(z), f'(z)] (the derivative receives z and a = f(z)).
const AF = {
  relu: [(z) => Math.max(0, z), (z) => (z > 0 ? 1 : 0)],
  leaky: [(z) => (z > 0 ? z : 0.01 * z), (z) => (z > 0 ? 1 : 0.01)],
  sigmoid: [(z) => 1 / (1 + Math.exp(-z)), (z, a) => a * (1 - a)],
  tanh: [Math.tanh, (z, a) => 1 - a * a],
  linear: [(z) => z, () => 1],
};
// Teaching text for the Activation Functions tab and the learning panel (formula, explanation, pros, cons, use, y-range).
const AI = {
  sigmoid: {
    f: "f(z) = 1 / (1 + e⁻ᶻ)",
    e: "Squashes any number into the range 0 to 1.",
    p: "Smooth, and the output reads like a probability.",
    c: "Saturates for large |z|, so gradients vanish; not zero-centred.",
    u: "Binary output layers and gates in LSTMs.",
    r: [-0.1, 1.1],
  },
  relu: {
    f: "f(z) = max(0, z)",
    e: "Passes positive values unchanged and outputs 0 for negatives.",
    p: "Very cheap, and gradients stay healthy for z > 0.",
    c: "A neuron can ‘die’ if z is always negative.",
    u: "Hidden layers of most modern deep networks and CNNs.",
    r: [-1, 6.5],
  },
  tanh: {
    f: "f(z) = (eᶻ − e⁻ᶻ) / (eᶻ + e⁻ᶻ)",
    e: "Squashes any number into the range −1 to 1.",
    p: "Zero-centred, which often trains better than sigmoid.",
    c: "Still saturates for large |z|.",
    u: "Hidden layers of small networks, recurrent networks.",
    r: [-1.2, 1.2],
  },
  leaky: {
    f: "f(z) = z if z > 0, else 0.01·z",
    e: "Like ReLU, but negatives keep a small slope instead of becoming 0.",
    p: "Avoids dead neurons.",
    c: "The slope 0.01 is a fixed guess.",
    u: "Hidden layers where ReLU neurons die.",
    r: [-1, 6.5],
  },
  softmax: {
    f: "pⱼ = eᶻʲ / Σₖ eᶻᵏ",
    e: "Turns a list of scores into probabilities that add up to 1.",
    p: "Gives a clear ranking between classes.",
    c: "Scores are not guaranteed to be calibrated probabilities.",
    u: "Output layer of multi-class classifiers.",
    r: [-0.1, 1.1],
  },
  linear: {
    f: "f(z) = z",
    e: "Leaves the value unchanged.",
    p: "Lets the output take any real value.",
    c: "Adds no non-linearity.",
    u: "Output layer for regression.",
  },
};
// ---- 2. Network maths ----
// rn: standard-normal random number (Box-Muller).
const rn = () => Math.sqrt(-2 * Math.log(Math.random() || 1e-9)) * Math.cos(6.2832 * Math.random());
// Create weights (He / Xavier scaling) and zero biases for the current architecture; clears training history.
function init() {
  const s = sizes();
  net = { A: [...hid.map((h) => h.a), oact()], W: [], B: [] };
  for (let l = 1; l < s.length; l++) {
    const k = Math.sqrt((/relu|leaky/.test(net.A[l - 1]) ? 2 : 1) / s[l - 1]);
    net.W.push(Array.from({ length: s[l] }, () => Array.from({ length: s[l - 1] }, () => rn() * k)));
    net.B.push(Array(s[l]).fill(0));
  }
  H = { l: [], a: [] };
  ep = 0;
}
// Apply activation `a` to a layer's weighted sums z (softmax works on the whole vector).
function act(a, z) {
  if (a == "softmax") {
    const m = Math.max(...z),
      e = z.map((v) => Math.exp(v - m)),
      s = e.reduce((p, c) => p + c);
    return e.map((v) => v / s);
  }
  return z.map(AF[a][0]);
}
// Forward pass: returns A (activations per layer, A[0] = input) and Z (weighted sums per layer).
function fwd(x) {
  const A = [x],
    Z = [];
  net.W.forEach((M, l) => {
    const z = M.map((r, j) => r.reduce((s, w, i) => s + w * A[l][i], net.B[l][j]));
    Z.push(z);
    A.push(act(net.A[l], z));
  });
  return { A, Z };
}
// Backpropagation for one sample: output delta = a - y, then the chain rule layer by layer.
function bwd(o, y) {
  const L = net.W.length,
    d = Array(L);
  d[L - 1] = o.A[L].map((a, k) => a - y[k]);
  for (let l = L - 2; l >= 0; l--)
    d[l] = o.Z[l].map(
      (z, j) =>
        net.W[l + 1].reduce((s, r, k) => s + r[j] * d[l + 1][k], 0) * AF[net.A[l]][1](z, o.A[l + 1][j]),
    );
  return d;
}
// ---- 3. Dataset and training ----
// Build 120 random samples whose targets come from a hidden random linear rule, so a network of the right shape can learn them.
function mkds() {
  const n = feat.length,
    T = Array.from({ length: outN }, () => Array.from({ length: n }, rn));
  ds = Array.from({ length: 120 }, () => {
    const x = Array.from({ length: n }, () => Math.random()),
      s = T.map((t) => t.reduce((a, w, i) => a + w * (x[i] - 0.5), 0) * 3);
    let y;
    if (mode == "reg") y = s.map((v) => 1 / (1 + Math.exp(-v)));
    else if (outN == 1) y = [s[0] > 0 ? 1 : 0];
    else {
      const c = s.indexOf(Math.max(...s));
      y = s.map((_, k) => (k == c ? 1 : 0));
    }
    return { x, y };
  });
}
// Loss for one sample: MSE (regression), binary cross-entropy (1 output) or categorical cross-entropy.
function lossOf(a, y) {
  if (mode == "reg") return 0.5 * a.reduce((s, v, k) => s + (v - y[k]) ** 2, 0);
  if (outN == 1) return -(y[0] * Math.log(a[0] + 1e-9) + (1 - y[0]) * Math.log(1 - a[0] + 1e-9));
  return -a.reduce((s, v, k) => s + y[k] * Math.log(v + 1e-9), 0);
}
// Is this sample classified correctly?
const okOf = (a, y) => (outN == 1 ? a[0] > 0.5 == y[0] > 0.5 : a.indexOf(Math.max(...a)) == y.indexOf(1));
// One epoch of mini-batch (size 8) gradient descent, then record the mean loss and accuracy.
function epoch() {
  const idx = ds.map((_, i) => i).sort(() => Math.random() - 0.5);
  for (let b = 0; b < idx.length; b += 8) {
    const bt = idx.slice(b, b + 8),
      gW = net.W.map((M) => M.map((r) => r.map(() => 0))),
      gB = net.B.map((r) => r.map(() => 0));
    bt.forEach((i) => {
      const o = fwd(ds[i].x),
        d = bwd(o, ds[i].y);
      d.forEach((dl, l) =>
        dl.forEach((dv, j) => {
          gB[l][j] += dv;
          o.A[l].forEach((av, k) => (gW[l][j][k] += dv * av));
        }),
      );
    });
    net.W.forEach((M, l) =>
      M.forEach((r, j) => {
        net.B[l][j] -= (lr * gB[l][j]) / bt.length;
        r.forEach((_, i) => (r[i] -= (lr * gW[l][j][i]) / bt.length));
      }),
    );
  }
  let L = 0,
    ok = 0;
  ds.forEach((s) => {
    const a = fwd(s.x).A[net.W.length];
    L += lossOf(a, s.y);
    if (mode != "reg" && okOf(a, s.y)) ok++;
  });
  H.l.push(L / ds.length);
  H.a.push((ok / ds.length) * 100);
  ep++;
}
// Training loop driven by requestAnimationFrame so the page stays responsive; stops after maxEp epochs.
function tick() {
  if (ts != "run") return;
  epoch();
  if (ep >= maxEp) ts = "idle";
  render();
  if (ts == "run") requestAnimationFrame(tick);
}
// Training controls: Start, Pause, Resume, Stop, Reset.
function start() {
  if (ts == "run") return;
  maxEp = ep + (+$("eps").value || 100);
  ts = "run";
  tick();
}
function pauseT() {
  if (ts == "run") {
    ts = "pause";
    render();
  }
}
function resume() {
  if (ts == "pause") {
    ts = "run";
    tick();
  }
}
function stopT() {
  ts = "idle";
  render();
}
function resetT() {
  ts = "idle";
  init();
  render();
}
// ---- 4. Architecture editor ----
// Render the input / hidden / output configuration panels.
function cfg() {
  $("ci").innerHTML =
    feat
      .map(
        (q, i) =>
          `<div class="r"><input value="${esc(q.n)}" oninput="feat[${i}].n=this.value;render()"><input type="number" step=".05" value="${q.v}" oninput="feat[${i}].v=+this.value;render()"><button onclick="rf(${i})" title="Remove">✕</button></div>`,
      )
      .join("") + `<button onclick="af()">+ Add feature</button>`;
  $("chd").innerHTML =
    hid
      .map(
        (h, i) =>
          `<div class="r">H${i + 1} <input type="number" min="1" max="8" value="${h.n}" onchange="hid[${i}].n=Math.max(1,Math.min(8,+this.value||1));arch()"><select onchange="hid[${i}].a=this.value;arch()">${["relu", "leaky", "sigmoid", "tanh"].map((a) => `<option ${a == h.a ? "selected" : ""}>${a}</option>`).join("")}</select><button onclick="rh(${i})" title="Remove">✕</button></div>`,
      )
      .join("") + `<button onclick="ah()">+ Add hidden layer</button>`;
  $("co").innerHTML =
    `<div class="r">Neurons <input type="number" min="1" max="6" value="${outN}" onchange="outN=Math.max(1,Math.min(6,+this.value||1));arch()"></div><div class="r"><select onchange="mode=this.value;arch()"><option value="cls" ${mode == "cls" ? "selected" : ""}>Classification</option><option value="reg" ${mode == "reg" ? "selected" : ""}>Regression</option></select></div><div class="mu">Output activation: ${oact()}</div>`;
}
// Add / remove input features and hidden layers (limits: 8 features, 4 hidden layers).
function af() {
  if (feat.length < 8) {
    feat.push({ n: "Feature " + (feat.length + 1), v: 0.5 });
    arch();
  }
}
function rf(i) {
  if (feat.length > 1) {
    feat.splice(i, 1);
    arch();
  }
}
function ah() {
  if (hid.length < 4) {
    hid.push({ n: 3, a: "relu" });
    arch();
  }
}
function rh(i) {
  hid.splice(i, 1);
  arch();
}
// Restore the default architecture.
function resetArch() {
  [feat, hid] = DF();
  outN = 2;
  mode = "cls";
  arch();
}
// Rebuild network, dataset and views after any architecture change.
function arch() {
  ts = "idle";
  init();
  mkds();
  step = 0;
  sel = [1, 0];
  cfg();
  fillSel();
  render();
}
// Select a neuron to inspect.
function pick(l, j) {
  sel = [l, j];
  fillSel();
  render();
}
// ---- 5. Diagram and step-through ----
// Jump to forward-pass step s (odd = weighted sums of a layer, even = its activation).
function go(s) {
  step = Math.max(0, Math.min(2 * net.W.length, s));
  render();
}
// Auto-play the steps at the chosen speed.
function play() {
  if (tm) {
    clearInterval(tm);
    tm = 0;
    $("pl").textContent = "▶ Play";
    return;
  }
  if (step >= 2 * net.W.length) step = 0;
  $("pl").textContent = "⏸ Pause";
  tm = setInterval(() => {
    if (step >= 2 * net.W.length) play();
    else go(step + 1);
  }, +$("sp").value);
}
// Draw the network as SVG: line colour / width = weight sign / size, neuron brightness = activation.
function diagram() {
  const s = sizes(),
    L = s.length,
    m = Math.max(...s),
    h = Math.max(240, m * 38 + 70),
    X = (l) => 170 + l * (420 / (L - 1)),
    Y = (l, j) => h / 2 + 10 + (j - (s[l] - 1) / 2) * 38,
    o = fwd(inp());
  let g = "";
  for (let l = 1; l < L; l++) {
    const mw = Math.max(...net.W[l - 1].flat().map(Math.abs)) || 1,
      on = step == 2 * l - 1,
      rev = step >= 2 * l - 1;
    net.W[l - 1].forEach((r, j) =>
      r.forEach((w, i) => {
        g += `<line class="${on ? "fl" : ""}" x1="${X(l - 1) + 13}" y1="${Y(l - 1, i)}" x2="${X(l) - 13}" y2="${Y(l, j)}" stroke="${w > 0 ? "var(--pos)" : "var(--neg)"}" stroke-opacity="${(0.05 + (0.8 * Math.abs(w)) / mw) * (rev ? 1 : 0.25)}" stroke-width="${0.4 + (3 * Math.abs(w)) / mw}"/><line x1="${X(l - 1) + 13}" y1="${Y(l - 1, i)}" x2="${X(l) - 13}" y2="${Y(l, j)}" stroke="transparent" stroke-width="7" onmousemove="tipE(event,${l},${j},${i})" onmouseleave="tipOff()"/>`;
      }),
    );
  }
  for (let l = 0; l < L; l++) {
    const mx = Math.max(...o.A[l].map(Math.abs), 1e-9);
    for (let j = 0; j < s[l]; j++) {
      let op = 0.2;
      if (l == 0) op = 0.2 + 0.8 * Math.min(1, Math.abs(o.A[0][j]));
      else if (step >= 2 * l) op = 0.2 + (0.8 * Math.abs(o.A[l][j])) / mx;
      else if (step >= 2 * l - 1) op = 0.12;
      const on = sel[0] == l && sel[1] == j;
      g += `<circle cx="${X(l)}" cy="${Y(l, j)}" r="13" fill="var(--ac)" fill-opacity="${op}" stroke="${on ? "var(--tx)" : "var(--mu)"}" stroke-width="${on ? 3 : 1}" onclick="pick(${l},${j})" onmousemove="tipN(event,${l},${j})" onmouseleave="tipOff()"/>`;
      if (l == 0)
        g += `<text x="${X(0) - 20}" y="${Y(0, j) + 4}" text-anchor="end" class="t">${esc(feat[j].n)} = ${feat[j].v}</text>`;
      if (l == L - 1)
        g += `<text x="${X(l) + 20}" y="${Y(l, j) + 4}" class="t">${mode == "cls" ? (outN == 1 ? "P(class 1)" : "class " + j) : "y" + j}${step >= 2 * l ? " = " + f(o.A[l][j]) : ""}</text>`;
    }
    g += `<text x="${X(l)}" y="18" text-anchor="middle" class="t mu">${l == 0 ? s[0] + " features" : (l == L - 1 ? "Output" : "Hidden " + l) + " · " + net.A[l - 1]}</text>`;
  }
  $("nn").setAttribute("viewBox", `0 0 760 ${h}`);
  $("nn").innerHTML = g;
}
// ---- 6. Explanation panels ----
// Learning panel: what / why / maths / example / terms for the current step.
function learn() {
  const l = Math.ceil(step / 2);
  let r;
  if (!step)
    r = [
      "Your feature values enter the network. Each feature is one input neuron.",
      "Networks only work on numbers, so every real-world quantity (temperature, age…) is first turned into a number.",
      `x = [${inp().join(", ")}]`,
      `${esc(feat[0].n)} = ${feat[0].v} becomes x₁.`,
      "feature, input layer, neuron",
    ];
  else {
    const j = sel[0] == l ? sel[1] : 0,
      o = fwd(inp()),
      z = o.Z[l - 1][j];
    if (step % 2)
      r = [
        `Layer ${l}: every neuron multiplies each incoming value by its weight, adds a bias and sums the results.`,
        "Weights say how much each input matters; the bias shifts the result up or down.",
        "z = Σ xᵢwᵢ + b",
        `Neuron ${j}: z = ${f(z)}`,
        "weight, bias, weighted sum",
      ];
    else {
      const a = net.A[l - 1],
        I = AI[a];
      r = [
        I.e,
        `Without a non-linear function the whole network would collapse into one linear equation. Common use: ${I.u}`,
        "a = " + I.f,
        a == "softmax"
          ? `Scores [${o.Z[l - 1].map((q) => f(q, 2))}] → probabilities [${o.A[l].map((q) => f(q, 2))}]`
          : `${a}(${f(z)}) = ${f(o.A[l][j])}`,
        "activation function, non-linearity",
      ];
    }
  }
  return ["What is happening?", "Why?", "Mathematics", "Example", "Terms"]
    .map((t, i) => `<p><b>${t}</b> ${r[i]}</p>`)
    .join("");
}
// Neuron inspector: every product w * x, the bias, z and the activation of the selected neuron.
function inspect() {
  const [l, j] = sel;
  if (l == 0)
    return `<b>Input · ${esc(feat[j].n)}</b><br>Value x = ${feat[j].v}. Input neurons only hold a number; no calculation happens here.`;
  const w = net.W[l - 1][j],
    o = fwd(inp()),
    a0 = o.A[l - 1];
  return (
    `<b>${l == net.W.length ? "Output" : "Hidden " + l} · neuron ${j}</b> (${net.A[l - 1]})<br>` +
    w.map((wi, i) => `x${i + 1}·w${i + 1} = ${f(a0[i])} × ${f(wi)} = ${f(a0[i] * wi)}`).join("<br>") +
    `<br>bias b = ${f(net.B[l - 1][j])}<br>z = Σ + b = <b>${f(o.Z[l - 1][j])}</b><br>a = ${net.A[l - 1]}(z) = <b>${f(o.A[l][j])}</b>`
  );
}
// Prediction panel for the typed input values (class scores or regression outputs).
function pred() {
  const o = fwd(inp()),
    L = net.W.length,
    a = o.A[L];
  let h = `<div class="mono">${o.A.slice(1, L)
    .map((v, i) => `Hidden ${i + 1} outputs: [${v.map((q) => f(q, 2)).join(", ")}]`)
    .join("<br>")}</div>`;
  if (mode == "cls") {
    const p = outN == 1 ? [1 - a[0], a[0]] : a,
      k = p.indexOf(Math.max(...p));
    h +=
      p
        .map(
          (v, i) =>
            `<div class="r"><span style="width:70px">class ${i}</span><div class="bar" style="width:${v * 100}%;min-width:2px;opacity:${i == k ? 1 : 0.45}"></div> ${f(v * 100, 1)}%</div>`,
        )
        .join("") +
      `<p>Predicted <b>class ${k}</b>: its score is the largest. These are softmax/sigmoid scores, not guaranteed calibrated probabilities.${ep ? "" : " The network is untrained, so this is only a random guess."}</p>`;
  } else
    h += `<p>Predicted values: <b>${a.map((v, i) => `y${i} = ${f(v)}`).join(", ")}</b>. The output layer is linear, so values are not limited to a range.${ep ? "" : " The network is untrained."}</p>`;
  $("pd").innerHTML = h;
}
// ---- 7. Training tab ----
// SVG polyline for the loss / accuracy history.
function curve(a, mx) {
  const n = a.length;
  return `<line x1="30" x2="370" y1="110" y2="110" stroke="var(--bd)"/><text x="2" y="16" class="t mu">${f(mx, 2)}</text><text x="2" y="110" class="t mu">0</text><polyline fill="none" stroke="var(--ac)" stroke-width="2" points="${a.map((v, i) => `${30 + (i * 340) / Math.max(n - 1, 1)},${110 - (v / mx) * 95}`).join(" ")}"/>`;
}
// Colour per class for the dataset scatter plot.
const PAL = ["#60a5fa", "#f472b6", "#fbbf24", "#34d399", "#a78bfa", "#fb923c"];
// Scatter plot of the training data (first two features).
function scat() {
  const n = feat.length;
  let g = "";
  ds.forEach((s) => {
    const px = 24 + s.x[0] * 190,
      py = n > 1 ? 204 - s.x[1] * 180 : 204 - s.y[0] * 180,
      col = mode == "cls" ? PAL[outN == 1 ? s.y[0] : s.y.indexOf(1)] : `hsl(210,80%,${30 + s.y[0] * 50}%)`;
    g += `<circle cx="${px}" cy="${py}" r="4" fill="${col}"/>`;
  });
  $("sc").innerHTML =
    g +
    `<line x1="24" x2="214" y1="206" y2="206" stroke="var(--mu)"/><line x1="22" x2="22" y1="20" y2="206" stroke="var(--mu)"/><text x="24" y="224" class="t mu">x₁ = ${esc(feat[0].n)}</text><text x="24" y="14" class="t mu">${n > 1 ? "x₂ = " + esc(feat[1].n) : "y (target)"}</text>`;
}
// Backprop inspector: delta and gradient-descent update of one neuron on sample #0 (shown, not applied).
function bp() {
  const [l, j] = sel;
  if (l == 0) return "Select a hidden or output neuron.";
  const p = ds[0],
    o = fwd(p.x),
    d = bwd(o, p.y),
    L = net.W.length,
    dl = d[l - 1][j],
    a0 = o.A[l - 1],
    b = net.B[l - 1][j];
  return (
    `<b>${l == L ? "Output" : "Hidden " + l} · neuron ${j}</b><br>Sample #0 · target y = [${p.y.map((q) => f(q, 2))}] · prediction a = [${o.A[L].map((q) => f(q, 2))}] · loss L = ${f(lossOf(o.A[L], p.y))}<br>` +
    (l == L
      ? `δ = a − y = ${f(o.A[L][j])} − ${f(p.y[j])} = <b>${f(dl)}</b>`
      : `δ = (Σ W·δ_next)·f′(z) = <b>${f(dl)}</b> with f′(z) = ${f(AF[net.A[l - 1]][1](o.Z[l - 1][j], o.A[l][j]))}`) +
    "<br>" +
    net.W[l - 1][j]
      .map((w, i) => {
        const g = dl * a0[i];
        return `w${i + 1}: ∂L/∂w = δ·a = ${f(g)} → w_new = ${f(w)} − ${lr}×${f(g)} = ${f(w - lr * g)}`;
      })
      .join("<br>") +
    `<br>bias: ∂L/∂b = δ = ${f(dl)} → b_new = ${f(b)} − ${lr}×${f(dl)} = ${f(b - lr * dl)}<br><span class="mu">Single-sample values, not applied. Training averages the gradient over a mini-batch of 8 and then applies it.</span>`
  );
}
// Neuron pickers of the backprop inspector.
function fillSel() {
  const s = sizes(),
    l = Math.max(sel[0], 1);
  if (sel[0] == 0) sel = [1, 0];
  $("bs").innerHTML = `<select onchange="sel=[+this.value,0];fillSel();render()">${s
    .slice(1)
    .map(
      (_, i) =>
        `<option value="${i + 1}" ${sel[0] == i + 1 ? "selected" : ""}>${i + 1 == s.length - 1 ? "Output" : "Hidden " + (i + 1)}</option>`,
    )
    .join(
      "",
    )}</select><select onchange="sel[1]=+this.value;render()">${Array.from({ length: s[l] }, (_, j) => `<option ${sel[1] == j ? "selected" : ""}>${j}</option>`).join("")}</select>`;
}
// ---- 8. Activation Functions tab ----
// Plot the chosen function and show its value, slope and teaching text for input z.
function actViz() {
  const I = AI[ak],
    [lo, hi] = I.r,
    px = (x) => 30 + ((x + 6) / 12) * 320,
    py = (y) => 200 - ((y - lo) / (hi - lo)) * 180,
    fn = ak == "softmax" ? (x) => act("softmax", [x, 1, 0])[0] : AF[ak][0],
    pts = [];
  for (let x = -6; x <= 6.001; x += 0.1) pts.push(`${px(x)},${py(fn(x))}`);
  const y = fn(az);
  $("ag").innerHTML =
    `<line x1="30" x2="350" y1="${py(0)}" y2="${py(0)}" stroke="var(--bd)"/><line x1="${px(0)}" x2="${px(0)}" y1="20" y2="200" stroke="var(--bd)"/><polyline fill="none" stroke="var(--ac)" stroke-width="2.5" points="${pts.join(" ")}"/><line x1="${px(az)}" x2="${px(az)}" y1="${py(y)}" y2="${py(0)}" stroke="var(--mu)" stroke-dasharray="3"/><circle cx="${px(az)}" cy="${py(y)}" r="5" fill="var(--neg)"/><text x="30" y="218" class="t mu">z = −6</text><text x="320" y="218" class="t mu">z = 6</text>`;
  const so = act("softmax", [az, 1, 0]);
  $("ai").innerHTML =
    `<p><b>${ak}</b>: <span class="mono">${I.f}</span></p><p>Input z = <b>${f(az, 1)}</b> → output = <b>${ak == "softmax" ? `[${so.map((q) => f(q)).join(", ")}] for logits [z, 1, 0]; the graph shows p₀` : f(y)}</b>${ak == "softmax" ? "" : `, slope f′(z) = ${f(AF[ak][1](az, y))}`}</p><p>${I.e}</p><p><b>Advantage:</b> ${I.p}</p><p><b>Limitation:</b> ${I.c}</p><p><b>Used in:</b> ${I.u}</p>`;
}
// ---- 9. Rendering, tabs and tooltips ----
// Refresh the training tab (curves, dataset, status line, backprop inspector).
function trainV() {
  const n = H.l.length;
  $("lc").innerHTML = curve(H.l, Math.max(...H.l, 0.01));
  $("acw").hidden = mode == "reg";
  if (mode != "reg") $("ac").innerHTML = curve(H.a, 100);
  scat();
  $("ts").textContent =
    `${ts.toUpperCase()} · epoch ${ep}${n ? ` · loss ${f(H.l[n - 1])}` + (mode != "reg" ? ` · accuracy ${f(H.a[n - 1], 1)}%` : "") : ""} · η = ${lr}`;
  $("bi").innerHTML = bp();
}
// Re-render whichever tab is visible.
function render() {
  const s = sizes();
  sel[0] = Math.min(sel[0], s.length - 1);
  sel[1] = Math.min(sel[1], s[sel[0]] - 1);
  if (!$("ta").hidden) {
    diagram();
    $("lp").innerHTML = learn();
    $("ib").innerHTML = inspect();
    pred();
    const M = 2 * net.W.length;
    $("sl").textContent =
      `step ${step} / ${M}${step ? ` · layer ${Math.ceil(step / 2)} ${step % 2 ? "weighted sums" : "activation"}` : " · inputs"}`;
  }
  if (!$("tb").hidden) actViz();
  if (!$("tc").hidden) trainV();
}
// Switch between the three tabs.
function tab(t) {
  ["a", "b", "c"].forEach((k) => {
    $("t" + k).hidden = k != t;
  });
  document.querySelectorAll("#tabs button").forEach((b) => (b.className = b.dataset.t == t ? "on" : ""));
  fillSel();
  render();
}
document.querySelectorAll("#tabs button").forEach((b) => (b.onclick = () => tab(b.dataset.t)));
// Hover tooltips for neurons (tipN) and connections (tipE).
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
  const o = fwd(inp());
  if (l == 0) return tipShow(e, `<b>${esc(feat[j].n)}</b><br>input x = ${feat[j].v}`);
  const w = net.W[l - 1][j],
    a0 = o.A[l - 1],
    tt = w
      .map((wi, i) => [i, wi * a0[i]])
      .sort((p, q) => Math.abs(q[1]) - Math.abs(p[1]))
      .slice(0, 3)
      .map((t) => `x${t[0] + 1}·w = ${f(t[1])}`)
      .join("<br>");
  tipShow(
    e,
    `<b>${l == net.W.length ? "Output" : "Hidden " + l} · neuron ${j}</b><br>z = ${f(o.Z[l - 1][j])} (bias ${f(net.B[l - 1][j])})<br>a = ${net.A[l - 1]}(z) = <b>${f(o.A[l][j])}</b><br><span class="mu">strongest terms:</span><br>${tt}`,
  );
}
function tipE(e, l, j, i) {
  const o = fwd(inp()),
    w = net.W[l - 1][j][i],
    x = o.A[l - 1][i];
  tipShow(
    e,
    `<b>Connection</b> ${l == 1 ? esc(feat[i].n) : "layer " + (l - 1) + " · n" + i} → ${l == net.W.length ? "output" : "layer " + l + " · n"}${j}<br>weight w = <b>${f(w)}</b> (${w > 0 ? "positive, excites" : "negative, inhibits"})<br>input x = ${f(x)}<br>contribution w·x = ${f(w * x)}`,
  );
}
// Start-up: default architecture, first tab.
[feat, hid] = DF();
arch();
tab("a");
