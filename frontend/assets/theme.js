/* NeuroViz AI shared chrome: fonts, navbar, footer and the animated neural-network background */
(() => {
  const page = (location.pathname.split("/").pop() || "index.html").toLowerCase();
  const links = [
    ["index.html", "Home"],
    ["ann.html", "ANN Explorer"],
    ["digit.html", "Digit Lab"],
    ["cnn.html", "CNN Explorer"],
  ];
  const logo = `<svg width="30" height="30" viewBox="0 0 32 32"><defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#7c6cff"/><stop offset="1" stop-color="#22d3ee"/></linearGradient></defs><g stroke="url(#lg)" stroke-width="1.4" opacity=".8"><path d="M6 9L16 6M6 9L16 16M6 23L16 16M6 23L16 26M16 6L26 16M16 16L26 16M16 26L26 16"/></g><g fill="url(#lg)"><circle cx="6" cy="9" r="3"/><circle cx="6" cy="23" r="3"/><circle cx="16" cy="6" r="3"/><circle cx="16" cy="16" r="3.4"/><circle cx="16" cy="26" r="3"/><circle cx="26" cy="16" r="3.6"/></g></svg>`;
  document.head.insertAdjacentHTML(
    "beforeend",
    '<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap">',
  );
  document.body.insertAdjacentHTML(
    "afterbegin",
    `<canvas id="bgc"></canvas><div class="aur"></div><header class="top"><a class="logo" href="index.html">${logo}<b>NeuroViz</b><span>AI</span></a><nav>${links.map(([h, t]) => `<a href="${h}" class="${h == page ? "on" : ""}">${t}</a>`).join("")}</nav></header>`,
  );
  document.body.insertAdjacentHTML(
    "beforeend",
    `<footer class="foot"><b>NeuroViz AI</b> · Interactive Neural Network Learning and Visualization Studio<br>Artificial Neural Networks &amp; Deep Learning · BS Artificial Intelligence · FastAPI · PyTorch · ResNet18</footer>`,
  );
  const c = document.getElementById("bgc"),
    x = c.getContext("2d");
  let W,
    H,
    P = [],
    m = { x: -999, y: -999 };
  const rs = () => {
    W = c.width = innerWidth;
    H = c.height = innerHeight;
    P = Array.from({ length: Math.min(70, Math.floor((W * H) / 22000)) }, () => ({
      x: Math.random() * W,
      y: Math.random() * H,
      vx: (Math.random() - 0.5) * 0.3,
      vy: (Math.random() - 0.5) * 0.3,
      r: 1 + Math.random() * 1.6,
    }));
  };
  addEventListener("resize", rs);
  addEventListener("pointermove", (e) => {
    m.x = e.clientX;
    m.y = e.clientY;
  });
  rs();
  function f() {
    x.clearRect(0, 0, W, H);
    for (const p of P) {
      p.x += p.vx;
      p.y += p.vy;
      if (p.x < 0 || p.x > W) p.vx *= -1;
      if (p.y < 0 || p.y > H) p.vy *= -1;
    }
    for (let i = 0; i < P.length; i++) {
      const a = P[i];
      for (let j = i + 1; j < P.length; j++) {
        const b = P[j],
          d = Math.hypot(a.x - b.x, a.y - b.y);
        if (d < 150) {
          x.strokeStyle = `rgba(${(i + j) % 2 ? "34,211,238" : "139,155,255"},${0.18 * (1 - d / 150)})`;
          x.beginPath();
          x.moveTo(a.x, a.y);
          x.lineTo(b.x, b.y);
          x.stroke();
        }
      }
      const dm = Math.hypot(a.x - m.x, a.y - m.y);
      x.fillStyle = dm < 140 ? "rgba(255,255,255,.9)" : "rgba(190,200,255,.55)";
      x.beginPath();
      x.arc(a.x, a.y, a.r + (dm < 140 ? 1.5 : 0), 0, 6.3);
      x.fill();
    }
    if (!matchMedia("(prefers-reduced-motion:reduce)").matches) requestAnimationFrame(f);
  }
  f();
})();
