/*
 * NeuroViz AI - home-page hero animation (loaded by index.html).
 * Decorative only: a small 4-6-6-3 network whose pulses travel along the connections.
 */

(() => {
  const c = document.getElementById("hc"),
    x = c.getContext("2d"),
    S = [4, 6, 6, 3];
  let W,
    H,
    N = [],
    E = [],
    pl = [];
  function build() {
    const r = c.getBoundingClientRect(),
      d = devicePixelRatio || 1;
    W = c.width = r.width * d;
    H = c.height = r.height * d;
    x.setTransform(d, 0, 0, d, 0, 0);
    W /= d;
    H /= d;
    N = S.map((n, l) =>
      Array.from({ length: n }, (_, i) => ({
        x: W * (0.12 + (0.76 * l) / (S.length - 1)),
        y: H * (0.5 + (i - (n - 1) / 2) * 0.13 * (7 / Math.max(n, 5))),
        a: 0,
      })),
    );
    E = [];
    for (let l = 0; l < S.length - 1; l++)
      N[l].forEach((a) => N[l + 1].forEach((b) => E.push({ a, b, w: Math.random() * 2 - 1, l })));
  }
  function pulse() {
    const l = 0,
      e = E.filter((q) => q.l == 0)[(Math.random() * 24) | 0];
    if (e) pl.push({ e, t: 0 });
  }
  function draw() {
    x.clearRect(0, 0, W, H);
    E.forEach((e) => {
      x.strokeStyle = e.w > 0 ? "#22d3ee" : "#ff6b4a";
      x.globalAlpha = 0.08 + 0.4 * Math.abs(e.w);
      x.lineWidth = 0.5 + 2 * Math.abs(e.w);
      x.beginPath();
      x.moveTo(e.a.x, e.a.y);
      x.lineTo(e.b.x, e.b.y);
      x.stroke();
    });
    x.globalAlpha = 1;
    pl.forEach((p) => {
      p.t += 0.018;
      const e = p.e,
        u = Math.min(p.t, 1);
      x.fillStyle = "#fff";
      x.shadowColor = e.w > 0 ? "#22d3ee" : "#ff6b4a";
      x.shadowBlur = 14;
      x.beginPath();
      x.arc(e.a.x + (e.b.x - e.a.x) * u, e.a.y + (e.b.y - e.a.y) * u, 3, 0, 6.3);
      x.fill();
      x.shadowBlur = 0;
      if (p.t >= 1 && !p.done) {
        p.done = 1;
        e.b.a = 1;
        if (e.l < S.length - 2) {
          const nx = E.filter((q) => q.a === e.b);
          nx.forEach((q) => pl.push({ e: q, t: 0 }));
        }
      }
    });
    pl = pl.filter((p) => p.t < 1.02);
    N.flat().forEach((n) => {
      n.a *= 0.96;
      x.fillStyle = `rgba(255,255,255,${0.25 + 0.75 * n.a})`;
      x.shadowColor = "#8b9bff";
      x.shadowBlur = 6 + 16 * n.a;
      x.beginPath();
      x.arc(n.x, n.y, 9, 0, 6.3);
      x.fill();
      x.shadowBlur = 0;
      x.strokeStyle = "rgba(255,255,255,.35)";
      x.stroke();
    });
    requestAnimationFrame(draw);
  }
  build();
  addEventListener("resize", build);
  setInterval(() => {
    if (pl.length < 60) pulse();
  }, 700);
  pulse();
  draw();
})();
