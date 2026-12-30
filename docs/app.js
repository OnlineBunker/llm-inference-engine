/* ==========================================================================
   From-Scratch LLM Inference & Quantization Engine — Interactive Labs
   Zero-dependency vanilla JavaScript (ES6+)
   ========================================================================== */

(function () {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function formatBytesMB(bytes) {
    const mb = bytes / 1e6;
    if (mb >= 1000) return (mb / 1000).toFixed(2) + " GB";
    if (mb >= 10) return mb.toFixed(1) + " MB";
    return mb.toFixed(2) + " MB";
  }

  function formatSci(v) {
    if (v === 0) return "0.0";
    if (v >= 0.01 && v < 100) return v.toFixed(4);
    return v.toExponential(1);
  }

  /* ------------------------------------------------------------------------
     0. Scroll Progress, Active Chapter Highlight & IntersectionObserver Reveals
  ------------------------------------------------------------------------ */
  const progressBar = $("#reading-progress");
  const navLinks = $$(".chapter-nav a[data-nav]");
  const trackedSections = navLinks
    .map((a) => document.getElementById(a.dataset.nav))
    .filter(Boolean);

  function updateScrollUI() {
    const doc = document.documentElement;
    const maxScroll = Math.max(1, doc.scrollHeight - window.innerHeight);
    const pct = Math.min(100, Math.max(0, (window.scrollY / maxScroll) * 100));
    if (progressBar) progressBar.style.width = pct.toFixed(2) + "%";

    const probeY = window.scrollY + 140;
    let activeId = trackedSections[0] ? trackedSections[0].id : "";
    for (const sec of trackedSections) {
      if (sec.offsetTop <= probeY) activeId = sec.id;
    }
    for (const link of navLinks) {
      link.classList.toggle("active", link.dataset.nav === activeId);
    }
  }

  window.addEventListener("scroll", updateScrollUI, { passive: true });
  updateScrollUI();

  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            entry.target.classList.add("in-view");
            io.unobserve(entry.target);
          }
        }
      },
      { threshold: 0.08, rootMargin: "0px 0px -30px 0px" }
    );
    $$(".reveal").forEach((el) => io.observe(el));
  } else {
    $$(".reveal").forEach((el) => el.classList.add("in-view"));
  }

  /* ------------------------------------------------------------------------
     1. Module 1: Autoregressive Loop & KV Cache Playground
  ------------------------------------------------------------------------ */
  const promptTokens = ["The", "cat", "sat", "on", "the"];
  const generatedTokens = ["mat", "and", "watched", "the", "rain", "fall", "quietly", "."];

  let kvStep = 0; // 0 = initial, 1 = prefill, 2..9 = decode steps
  let naiveTotalOps = 0;
  let cacheTotalOps = 0;
  let naiveLastOps = 0;
  let cacheLastOps = 0;
  let autoTimer = null;

  const kvStepBtn = $("#kv-step-btn");
  const kvAutoBtn = $("#kv-auto-btn");
  const kvResetBtn = $("#kv-reset-btn");

  function stopAutoPlay() {
    if (autoTimer !== null) {
      window.clearInterval(autoTimer);
      autoTimer = null;
      kvAutoBtn.textContent = "Auto-Play";
    }
  }

  function renderKVPlayground() {
    const maxSteps = generatedTokens.length; // 8 generation steps (step 1 prefills prompt -> emits tok 0)
    const visibleCount = promptTokens.length + Math.max(0, kvStep - 1);
    const allTokens = promptTokens.concat(generatedTokens).slice(0, visibleCount);
    const nextIdx = kvStep > 0 ? promptTokens.length + kvStep - 1 : -1;

    $("#kv-step-count").textContent = `${kvStep} / ${maxSteps}`;
    $("#kv-naive-ops").textContent = naiveTotalOps.toLocaleString();
    $("#kv-cache-ops").textContent = cacheTotalOps.toLocaleString();

    const savedPct = naiveTotalOps > 0 ? ((naiveTotalOps - cacheTotalOps) / naiveTotalOps) * 100 : 0;
    const speedup = cacheTotalOps > 0 ? naiveTotalOps / cacheTotalOps : 1;
    $("#kv-saved-pct").textContent = `${savedPct.toFixed(1)}% (${speedup.toFixed(2)}×)`;

    $("#kv-naive-last").textContent = `${naiveLastOps} token${naiveLastOps === 1 ? "" : "s"}`;
    $("#kv-cache-last").textContent = `${cacheLastOps} token${cacheLastOps === 1 ? "" : "s"}`;

    const maxStepLen = promptTokens.length + maxSteps - 1;
    $("#kv-naive-bar").style.width = `${(naiveLastOps / maxStepLen) * 100}%`;
    $("#kv-cache-bar").style.width = `${(cacheLastOps / maxStepLen) * 100}%`;

    const naiveStrip = $("#kv-naive-tokens");
    const cacheStrip = $("#kv-cache-tokens");

    if (kvStep === 0) {
      naiveStrip.innerHTML = promptTokens
        .map((t) => `<span class="tok">${t}<small>prompt</small></span>`)
        .join("");
      cacheStrip.innerHTML = promptTokens
        .map((t) => `<span class="tok">${t}<small>prompt</small></span>`)
        .join("");
      $("#kv-log").innerHTML =
        `Press <strong>Step Next Token</strong> to run <strong>Prefill</strong> on all ${promptTokens.length} prompt tokens and emit <code>"${generatedTokens[0]}"</code>.`;
      kvStepBtn.disabled = false;
      return;
    }

    const isPrefill = kvStep === 1;
    naiveStrip.innerHTML = allTokens
      .map((t, i) => {
        const isLast = i === allTokens.length - 1;
        const tag = isLast ? (isPrefill ? "compute" : "re-run") : "re-run";
        return `<span class="tok recompute">${t}<small>${tag}</small></span>`;
      })
      .join("");

    cacheStrip.innerHTML = allTokens
      .map((t, i) => {
        if (isPrefill) {
          return `<span class="tok active-new">${t}<small>prefill</small></span>`;
        }
        const isNewest = i === allTokens.length - 1;
        if (isNewest) {
          return `<span class="tok active-new">${t}<small>new (1)</small></span>`;
        }
        return `<span class="tok cached">${t}<small>cached</small></span>`;
      })
      .join("");

    const emitted = generatedTokens[nextIdx - promptTokens.length];
    if (isPrefill) {
      $("#kv-log").innerHTML =
        `<strong>Step 1 (Prefill):</strong> Both engines process the ${promptTokens.length} prompt tokens and emit <code>"${emitted}"</code>. KV Cache saves those ${promptTokens.length} K/V pairs so they will never be computed again.`;
    } else {
      $("#kv-log").innerHTML =
        `<strong>Step ${kvStep} (Decode):</strong> Naive re-reads <strong>${naiveLastOps}</strong> tokens (wasting ${naiveLastOps - 1} redundant passes). KV Cache fetches ${naiveLastOps - 1} cached vectors and computes just <strong>1</strong> token → emits <code>"${emitted}"</code>.`;
    }

    kvStepBtn.disabled = kvStep >= maxSteps;
    if (kvStep >= maxSteps) stopAutoPlay();
  }

  function stepKV() {
    if (kvStep >= generatedTokens.length) return;
    kvStep += 1;
    const lenProcessed = promptTokens.length + kvStep - 1;
    naiveLastOps = lenProcessed;
    cacheLastOps = kvStep === 1 ? promptTokens.length : 1;
    naiveTotalOps += naiveLastOps;
    cacheTotalOps += cacheLastOps;
    renderKVPlayground();
  }

  function resetKV() {
    stopAutoPlay();
    kvStep = 0;
    naiveTotalOps = 0;
    cacheTotalOps = 0;
    naiveLastOps = 0;
    cacheLastOps = 0;
    renderKVPlayground();
  }

  kvStepBtn.addEventListener("click", stepKV);
  kvResetBtn.addEventListener("click", resetKV);
  kvAutoBtn.addEventListener("click", () => {
    if (autoTimer !== null) {
      stopAutoPlay();
      return;
    }
    if (kvStep >= generatedTokens.length) resetKV();
    kvAutoBtn.textContent = "Pause";
    stepKV();
    autoTimer = window.setInterval(() => {
      if (kvStep >= generatedTokens.length) {
        stopAutoPlay();
        return;
      }
      stepKV();
    }, 850);
  });
  renderKVPlayground();

  /* ------------------------------------------------------------------------
     2. Module 2: Interactive Tensor Shape & GQA Visualizer
  ------------------------------------------------------------------------ */
  const gqaPresets = {
    qwen05: { b: 1, s: 16, hq: 14, hkv: 2, d: 64, layers: 24 },
    qwen15: { b: 1, s: 16, hq: 12, hkv: 2, d: 128, layers: 28 },
    llama8: { b: 1, s: 16, hq: 32, hkv: 8, d: 128, layers: 32 },
  };
  const validHq = [4, 8, 12, 14, 16, 24, 32];
  const gqaState = { b: 1, s: 16, hq: 14, hkv: 2, d: 64, layers: 24, hoverKv: -1 };

  const gqaB = $("#gqa-b");
  const gqaS = $("#gqa-s");
  const gqaHqWrap = $("#gqa-hq-btns");
  const gqaHkvWrap = $("#gqa-hkv-btns");
  const gqaSvg = $("#gqa-svg");

  function divisorsOf(n) {
    const out = [];
    for (let i = 1; i <= n; i++) {
      if (n % i === 0) out.push(i);
    }
    return out;
  }

  function renderGqaButtons() {
    gqaHqWrap.innerHTML = validHq
      .map(
        (v) =>
          `<button type="button" class="seg-btn ${v === gqaState.hq ? "active" : ""}" data-hq="${v}">${v}</button>`
      )
      .join("");
    gqaHqWrap.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextHq = Number(btn.dataset.hq);
        gqaState.hq = nextHq;
        const divs = divisorsOf(nextHq);
        if (!divs.includes(gqaState.hkv)) {
          gqaState.hkv = divs.reduce((best, cur) =>
            Math.abs(cur - gqaState.hkv) < Math.abs(best - gqaState.hkv) ? cur : best
          );
        }
        gqaState.hoverKv = -1;
        clearPresetHighlight();
        renderGQA();
      });
    });

    const divs = divisorsOf(gqaState.hq);
    gqaHkvWrap.innerHTML = divs
      .map(
        (v) =>
          `<button type="button" class="seg-btn ${v === gqaState.hkv ? "active-amber" : ""}" data-hkv="${v}">${v}</button>`
      )
      .join("");
    gqaHkvWrap.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        gqaState.hkv = Number(btn.dataset.hkv);
        gqaState.hoverKv = -1;
        clearPresetHighlight();
        renderGQA();
      });
    });
  }

  function clearPresetHighlight() {
    $$("#gqa-presets .seg-btn").forEach((b) => b.classList.remove("active"));
  }

  function renderGqaSvg() {
    const { hq, hkv, hoverKv } = gqaState;
    const groupSize = hq / hkv;
    const W = 820;
    const padX = 28;
    const usableW = W - padX * 2;
    const kvY = 38;
    const kvH = 38;
    const qY = 148;
    const qH = 32;

    const kvStepX = usableW / hkv;
    const qStepX = usableW / hq;

    const kvCenters = [];
    const qCenters = [];
    for (let k = 0; k < hkv; k++) kvCenters.push(padX + (k + 0.5) * kvStepX);
    for (let q = 0; q < hq; q++) qCenters.push(padX + (q + 0.5) * qStepX);

    const palette = ["#38BDF8", "#F59E0B", "#34D399", "#2DD4BF", "#FB923C", "#60A5FA"];
    const strokeFor = (k) => (k % 2 === 0 ? "#38BDF8" : "#F59E0B");
    const colorOf = (k) => (hkv <= 2 ? strokeFor(k) : palette[k % palette.length]);

    let lines = "";
    for (let q = 0; q < hq; q++) {
      const k = Math.floor(q / groupSize);
      const dimmed = hoverKv !== -1 && hoverKv !== k;
      const col = colorOf(k);
      lines += `<path d="M ${kvCenters[k].toFixed(1)} ${kvY + kvH} C ${kvCenters[k].toFixed(1)} ${kvY + kvH + 34}, ${qCenters[q].toFixed(1)} ${qY - 34}, ${qCenters[q].toFixed(1)} ${qY}" fill="none" stroke="${col}" stroke-width="${dimmed ? 1 : 1.75}" opacity="${dimmed ? 0.14 : 0.7}" />`;
    }

    let kvBoxes = "";
    const kvW = Math.min(88, Math.max(20, kvStepX - 8));
    for (let k = 0; k < hkv; k++) {
      const x = kvCenters[k] - kvW / 2;
      const dimmed = hoverKv !== -1 && hoverKv !== k;
      const col = colorOf(k);
      const label = hkv > 16 ? `${k}` : `KV${k}`;
      kvBoxes += `<g class="kv-node" data-k="${k}" style="cursor:pointer" opacity="${dimmed ? 0.3 : 1}">`;
      kvBoxes += `<rect x="${x.toFixed(1)}" y="${kvY}" width="${kvW.toFixed(1)}" height="${kvH}" rx="7" fill="#111318" stroke="${col}" stroke-width="${hoverKv === k ? 2.4 : 1.5}" />`;
      kvBoxes += `<text x="${kvCenters[k].toFixed(1)}" y="${kvY + 23}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="${hkv > 16 ? 10 : 12}" font-weight="600" fill="#E8EAF0">${label}</text>`;
      kvBoxes += `</g>`;
    }

    let qBoxes = "";
    const qW = Math.min(44, Math.max(16, qStepX - 5));
    for (let q = 0; q < hq; q++) {
      const k = Math.floor(q / groupSize);
      const x = qCenters[q] - qW / 2;
      const dimmed = hoverKv !== -1 && hoverKv !== k;
      const col = colorOf(k);
      const label = hq > 24 ? `${q}` : `Q${q}`;
      qBoxes += `<g opacity="${dimmed ? 0.28 : 1}">`;
      qBoxes += `<rect x="${x.toFixed(1)}" y="${qY}" width="${qW.toFixed(1)}" height="${qH}" rx="5" fill="#111318" stroke="${col}" stroke-opacity="0.7" stroke-width="1.2" />`;
      qBoxes += `<text x="${qCenters[q].toFixed(1)}" y="${qY + 20}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="${hq > 24 ? 10 : 11}" fill="#E8EAF0">${label}</text>`;
      qBoxes += `</g>`;
    }

    gqaSvg.innerHTML =
      `<text x="410" y="20" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11" fill="#8B92A5">SHARED KEY / VALUE HEADS (${hkv}) — HOVER TO INSPECT GROUP</text>` +
      lines +
      kvBoxes +
      qBoxes +
      `<text x="410" y="202" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11" fill="#8B92A5">QUERY HEADS (${hq}) — ${groupSize} QUERY HEAD${groupSize > 1 ? "S" : ""} PER KV HEAD</text>`;

    gqaSvg.querySelectorAll(".kv-node").forEach((node) => {
      node.addEventListener("mouseenter", () => {
        gqaState.hoverKv = Number(node.dataset.k);
        renderGqaSvg();
      });
      node.addEventListener("mouseleave", () => {
        gqaState.hoverKv = -1;
        renderGqaSvg();
      });
      node.addEventListener("click", () => {
        const k = Number(node.dataset.k);
        gqaState.hoverKv = gqaState.hoverKv === k ? -1 : k;
        renderGqaSvg();
      });
    });
  }

  function renderGQA() {
    const { b, s, hq, hkv, d, layers } = gqaState;
    const D = hq * d;
    const groupSize = hq / hkv;

    $("#gqa-b-val").textContent = String(b);
    $("#gqa-s-val").textContent = String(s);
    $("#gqa-hq-val").textContent = String(hq);
    $("#gqa-hkv-val").textContent = String(hkv);

    $("#shape-in").textContent = `(${b}, ${s}, ${D})`;
    $("#shape-in-sub").textContent = `D = ${hq} × ${d} (head_dim)`;
    $("#shape-q").textContent = `(${b}, ${hq}, ${s}, ${d})`;
    $("#shape-kv").textContent = `(${b}, ${hkv}, ${s}, ${d})`;

    const gqaBytes = 2 * layers * b * hkv * s * d * 2; // FP16 K+V across L layers
    const mhaBytes = 2 * layers * b * hq * s * d * 2;
    const savingsPct = (1 - hkv / hq) * 100;

    $("#gqa-ratio").textContent = `${groupSize} : 1`;
    $("#gqa-ram").textContent = formatBytesMB(gqaBytes);
    $("#gqa-mha-ram").textContent = formatBytesMB(mhaBytes);
    $("#gqa-savings").textContent = `${savingsPct.toFixed(1)}%`;

    let modeNote =
      hkv === hq
        ? "Standard Multi-Head Attention (MHA): zero sharing, maximum KV cache footprint."
        : hkv === 1
          ? "Multi-Query Attention (MQA): all query heads share one single KV head for minimum cache RAM."
          : `Grouped-Query Attention (${groupSize} Q heads share each KV head across ${layers} layers).`;
    $("#gqa-caption").textContent =
      `${modeNote} Hover or tap any KV head above to highlight its Query group.`;

    renderGqaButtons();
    renderGqaSvg();
  }

  gqaB.addEventListener("input", () => {
    gqaState.b = Number(gqaB.value);
    renderGQA();
  });
  gqaS.addEventListener("input", () => {
    gqaState.s = Number(gqaS.value);
    renderGQA();
  });
  $$("#gqa-presets .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = gqaPresets[btn.dataset.preset];
      Object.assign(gqaState, p, { hoverKv: -1 });
      gqaB.value = String(p.b);
      gqaS.value = String(p.s);
      clearPresetHighlight();
      btn.classList.add("active");
      renderGQA();
    });
  });
  renderGQA();

  /* ------------------------------------------------------------------------
     3. Module 3: Quantization Precision & Memory Sandbox
  ------------------------------------------------------------------------ */
  // Exact parameter decompositions from Qwen2.5 config.json & model.safetensors:
  const quantModels = {
    "1.5b": {
      name: "Qwen2.5-1.5B",
      totalParams: 1543714304,
      linearParams: 1310195712,
      embedAndOther: 233518592, // embed (233,373,696) + norms/biases (144,896)
      int8Scales: 28 * (1536 + 256 + 256 + 1536 + 8960 + 8960 + 1536) * 2,
    },
    "0.5b": {
      name: "Qwen2.5-0.5B",
      totalParams: 494032768,
      linearParams: 357826560,
      embedAndOther: 136206208, // embed (136,134,656) + norms/biases (71,552)
      int8Scales: 24 * (896 + 128 + 128 + 896 + 4864 + 4864 + 896) * 2,
    },
  };

  let qModel = "1.5b";
  let qPrec = "int8";
  let qScope = "group";
  let qBaseWeights = [0.24, -0.41, 0.36, -0.19, 0.14, -0.32, 0.28, -0.11];

  const qOutlier = $("#q-outlier");

  function computeMemoryBreakdown(modelKey, prec) {
    const m = quantModels[modelKey];
    let linearBytes = 0;
    let scaleBytes = 0;
    let embedBytes = 0;
    let uniformBytes = 0;

    if (prec === "fp32") {
      linearBytes = m.linearParams * 4;
      embedBytes = m.embedAndOther * 4;
      uniformBytes = m.totalParams * 4;
    } else if (prec === "fp16") {
      linearBytes = m.linearParams * 2;
      embedBytes = m.embedAndOther * 2;
      uniformBytes = m.totalParams * 2;
    } else if (prec === "int8") {
      linearBytes = m.linearParams * 1;
      scaleBytes = m.int8Scales;
      embedBytes = m.embedAndOther * 2;
      uniformBytes = m.totalParams * 1 + m.int8Scales;
    } else {
      linearBytes = m.linearParams * 0.5;
      scaleBytes = (m.linearParams / 128) * 2;
      embedBytes = m.embedAndOther * 2;
      uniformBytes = m.totalParams * 0.5 + (m.totalParams / 128) * 2;
    }
    return {
      linearBytes,
      scaleBytes,
      embedBytes,
      totalBytes: linearBytes + scaleBytes + embedBytes,
      fp16Linear: m.linearParams * 2,
      fp32Total: m.totalParams * 4,
      uniformBytes,
    };
  }

  function quantizeArray(arr, prec) {
    if (prec === "fp32") {
      return arr.map((w) => ({ orig: w, q: "fp32", deq: w, err: 0, scale: 1 }));
    }
    if (prec === "fp16") {
      return arr.map((w) => {
        const rounded = Math.fround(Math.round(w * 2048) / 2048); // illustrative FP16 mantissa step
        return { orig: w, q: "fp16", deq: rounded, err: Math.abs(w - rounded), scale: 1 };
      });
    }
    const qMax = prec === "int8" ? 127 : 7;
    const maxAbs = Math.max(...arr.map(Math.abs), 1e-8);
    const scale = maxAbs / qMax;
    return arr.map((w) => {
      const q = Math.max(-qMax, Math.min(qMax, Math.round(w / scale)));
      const deq = q * scale;
      return { orig: w, q, deq, err: Math.abs(w - deq), scale };
    });
  }

  function renderQuantSandbox() {
    const m = quantModels[qModel];
    const mem = computeMemoryBreakdown(qModel, qPrec);
    const dropPct = (1 - (mem.linearBytes + mem.scaleBytes) / mem.fp16Linear) * 100;

    $("#q-linear-gb").textContent = formatBytesMB(mem.linearBytes + mem.scaleBytes);
    $("#q-total-gb").textContent = formatBytesMB(mem.totalBytes);
    $("#q-uniform-gb").textContent = formatBytesMB(mem.uniformBytes);

    const dropEl = $("#q-drop-pct");
    dropEl.textContent =
      Math.abs(dropPct) < 0.05
        ? "0.0%"
        : `${dropPct > 0 ? "-" : "+"}${Math.abs(dropPct).toFixed(1)}%`;
    dropEl.className = "metric-val " + (dropPct > 0 ? "emerald" : dropPct < 0 ? "amber" : "");

    $("#q-bar-linear").style.width = `${(mem.linearBytes / mem.fp32Total) * 100}%`;
    $("#q-bar-scales").style.width = `${Math.max(mem.scaleBytes > 0 ? 0.5 : 0, (mem.scaleBytes / mem.fp32Total) * 100)}%`;
    $("#q-bar-embed").style.width = `${(mem.embedBytes / mem.fp32Total) * 100}%`;

    $("#q-mem-legend").innerHTML =
      `<span><i class="legend-dot" style="background: var(--amber);"></i>${m.name} Linear: ${formatBytesMB(mem.linearBytes)}</span>` +
      `<span><i class="legend-dot" style="background: var(--cyan);"></i>Scales: ${formatBytesMB(mem.scaleBytes)}</span>` +
      `<span><i class="legend-dot" style="background: rgba(255,255,255,0.28);"></i>Embed + Norms: ${formatBytesMB(mem.embedBytes)}</span>` +
      `<span>Scale ref: FP32 = ${formatBytesMB(mem.fp32Total)}</span>`;

    // Sample weight array rounding table
    const weights = qBaseWeights.slice();
    if (qOutlier.checked) weights[7] = 6.4;

    const quanted =
      qScope === "group" && (qPrec === "int8" || qPrec === "int4")
        ? quantizeArray(weights.slice(0, 4), qPrec).concat(
            quantizeArray(weights.slice(4, 8), qPrec)
          )
        : quantizeArray(weights, qPrec);

    const maxErr = Math.max(...quanted.map((x) => x.err));
    const rmse = Math.sqrt(
      quanted.reduce((sum, x) => sum + x.err * x.err, 0) / quanted.length
    );

    const hdr = weights.map((_, i) => `<th class="${i === 4 && qScope === "group" ? "cell-group-sep" : ""}">w${i}</th>`).join("");
    const origRow = weights
      .map(
        (w, i) =>
          `<td class="${i === 7 && qOutlier.checked ? "cell-outlier" : ""} ${i === 4 && qScope === "group" ? "cell-group-sep" : ""}">${w.toFixed(2)}</td>`
      )
      .join("");
    const qRow = quanted
      .map((x, i) => {
        const cls =
          (x.q === 0 && Math.abs(x.orig) > 0.05 ? "cell-zeroed " : "") +
          (i === 4 && qScope === "group" ? "cell-group-sep" : "");
        return `<td class="${cls}">${x.q}</td>`;
      })
      .join("");
    const deqRow = quanted
      .map(
        (x, i) =>
          `<td class="${i === 4 && qScope === "group" ? "cell-group-sep" : ""}">${x.deq.toFixed(3)}</td>`
      )
      .join("");
    const errRow = quanted
      .map((x, i) => {
        const cls =
          (x.err > 0.15 ? "cell-zeroed " : "") +
          (i === 4 && qScope === "group" ? "cell-group-sep" : "");
        return `<td class="${cls}">${x.err.toFixed(3)}</td>`;
      })
      .join("");

    $("#q-table").innerHTML =
      `<thead><tr><th>Stage (${qPrec.toUpperCase()})</th>${hdr}</tr></thead>` +
      `<tbody>` +
      `<tr><td>Original Float</td>${origRow}</tr>` +
      `<tr><td>Quantized Value</td>${qRow}</tr>` +
      `<tr><td>Dequantized Float</td>${deqRow}</tr>` +
      `<tr><td>|Rounding Error|</td>${errRow}</tr>` +
      `</tbody>`;

    let packedNote = "";
    if (qPrec === "int4") {
      const nibbles = quanted.map((x) => (x.q & 0xf).toString(16));
      const packed = [];
      for (let i = 0; i < nibbles.length; i += 2) {
        packed.push(`0x${nibbles[i]}${nibbles[i + 1]}`);
      }
      packedNote = ` &nbsp;&middot;&nbsp; Bit-packed into 4 bytes: <code>[${packed.join(", ")}]</code> (2 weights per <code>uint8</code>!)`;
    }

    $("#q-err-summary").innerHTML =
      `Max abs error: <strong>${maxErr.toFixed(4)}</strong> &nbsp;&middot;&nbsp; RMSE: <strong>${rmse.toFixed(4)}</strong> &nbsp;&middot;&nbsp; Scope: <strong>${qScope === "group" ? "Group-4 (isolated outlier)" : "Single row (outlier stretches scale)"}</strong>${packedNote}`;
  }

  $$("#quant-model-btns .seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      qModel = b.dataset.model;
      $$("#quant-model-btns .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
      renderQuantSandbox();
    });
  });

  $$("#quant-prec-btns .seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      qPrec = b.dataset.prec;
      $$("#quant-prec-btns .seg-btn").forEach((x) => {
        x.classList.remove("active", "active-amber");
        if (x === b) x.classList.add(qPrec === "int4" || qPrec === "int8" ? "active-amber" : "active");
      });
      renderQuantSandbox();
    });
  });

  $$("#q-scope-btns .seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      qScope = b.dataset.scope;
      $$("#q-scope-btns .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
      renderQuantSandbox();
    });
  });

  qOutlier.addEventListener("change", renderQuantSandbox);
  $("#q-rand-btn").addEventListener("click", () => {
    qBaseWeights = qBaseWeights.map(() => Number(((Math.random() - 0.5) * 0.95).toFixed(2)));
    renderQuantSandbox();
  });
  renderQuantSandbox();

  /* ------------------------------------------------------------------------
     4. Module 4: Interactive 5-Phase Roadmap & Verification Gates
  ------------------------------------------------------------------------ */
  const phases = [
    {
      num: "PHASE 1",
      title: "Weight Loader & Raw Decoder Parity",
      status: "verified",
      statusLabel: "Verified",
      metric: "Logit Diff: 0.000e+00",
      why: "Prove our pure-PyTorch math matches the real Qwen2 architecture identically before attempting any caching or compression optimizations.",
      io: "Input: raw config.json + model.safetensors (290 BF16 tensors) → Output: FP32 next-token logits [B, S, 151936].",
      files: "src/llm_engine/config.py, weights.py, layers.py, model.py, scripts/inspect_weights.py, tests/test_parity.py",
      gate: "max(abs(engine_logits - hf_logits)) < 1e-4 on at least 3 distinct prompts in FP32.",
      servingMetric: "Numerical parity (max abs diff), model load time, and naive CPU baseline tok/s.",
      proof:
        "MEASURED ON Qwen/Qwen2.5-0.5B (CPU, FP32): Prompt 1 diff=0.000e+00 (' Paris') · Prompt 2 diff=0.000e+00 (' fibonacci') · Prompt 3 diff=0.000e+00 (' ') · 5-token greedy match exact · 5-tok prefill=95.81 ms · 20-tok naive decode=127.03 ms/tok (7.87 tok/s) · Params=1.976 GB FP32.",
    },
    {
      num: "PHASE 2",
      title: "KV Cache & Prefill / Decode Split",
      status: "verified",
      statusLabel: "Verified",
      metric: "12.75× Decode · 63.48 ms TPOT",
      why: "Eliminate O(N²) recomputation in naive generation by memoizing past Keys and Values in pre-allocated tensors and adding clean sampling.",
      io: "Input: prompt_ids + temperature/top_p → Output: streamed token IDs via 1-token decode steps.",
      files: "src/llm_engine/kv_cache.py, layers.py, model.py, scripts/benchmark.py, tests/test_kv_cache.py",
      gate: "Exact token-for-token parity against Phase 1 generate_naive() AND measured 5×–10× decode speedup logged in BENCHMARKS.md.",
      servingMetric: "TTFT (Time To First Token, ms) and TPOT (Time Per Output Token, ms/tok).",
      proof:
        "MEASURED ON Qwen/Qwen2.5-0.5B (CPU, FP32): 3-prompt 16-tok greedy EXACT MATCH vs generate_naive() · max per-step logit diff=2.193e-05 · P=256, G=32: TTFT=507.91 ms, TPOT=63.48 ms/tok (15.75 tok/s) vs naive 809.16 ms/tok → 12.75× decode speedup (10.46× total) · KV cache=7.08 MB.",
    },
    {
      num: "PHASE 3",
      title: "PagedAttention & Continuous Batching",
      status: "verified",
      statusLabel: "Verified",
      metric: "1.59× req/s · 65.6% Less KV",
      why: "Serve concurrent variable-length prompts without reserving huge wasted padding slots or letting short finished requests idle in a static batch.",
      io: "Input: async request queue with variable lengths → Output: interleaved multi-request token streams mapped via 16-token block tables.",
      files: "src/llm_engine/paged_attention.py, layers.py, model.py, tests/test_paged.py",
      gate: "Outputs match single-request execution, near-zero internal KV waste (<16 tokens/req), and throughput gain (req/sec) over static batching.",
      servingMetric: "Throughput (req/sec) and KV-cache utilization / fragmentation waste (%).",
      proof:
        "MEASURED ON Qwen/Qwen2.5-0.5B (CPU, FP32, 8 mixed prompts, batch=4, block=16): 8/8 EXACT MATCH vs single-req · 0 leaked blocks · Continuous: 42 iters, 4.214s, 1.898 req/s (32.51 tok/s), peak KV=4.33 MB (11 blocks), max waste=15 tok/req · Static (128 tok/slot): 62 iters, 6.698s, 1.194 req/s (20.45 tok/s), peak KV=12.58 MB → 1.59× req/s & 65.6% smaller peak KV.",
    },
    {
      num: "PHASE 4",
      title: "From-Scratch Quantization (INT8 & INT4)",
      status: "verified",
      statusLabel: "Verified",
      metric: "-74.2% Linear · 3.50× Eager Trap",
      why: "Cut model weight footprint by 50%–70% using per-channel symmetric INT8 and group-wise INT4 bit-packing—and measure the eager dequant trap honestly.",
      io: "Input: FP16/BF16 linear weights → Output: packed INT8/INT4 tensors + FP16 scales + WikiText-2 perplexity delta.",
      files: "src/llm_engine/quantize.py, tests/test_quant.py",
      gate: "Measure exact VRAM reduction (~50–70% smaller linear weights), WikiText-2 perplexity vs FP16, and document eager dequantization slowdown in BENCHMARKS.md.",
      servingMetric: "VRAM footprint (MB/GB), WikiText-2 Perplexity, and eager latency regression.",
      proof:
        "MEASURED ON Qwen/Qwen2.5-0.5B (CPU, FP16 baseline): Linear weights 715.71 MB → INT8 358.49 MB (-49.91%), INT4 g=128 184.56 MB (-74.21%), INT4 g=64 190.15 MB (-73.43%) · WikiText-2 PPL (4,096 tok): FP16 22.27 → INT8 22.39 (1.005×), INT4 g=128 30.64 (1.376×), INT4 g=64 27.53 (1.236×) · Eager decode (P=64, G=16): FP16 76.03 ms/tok → INT8 177.80 ms/tok (2.34× slower), INT4 g=128 266.29 ms/tok (3.50× slower) — proving the Phase 4 trap!",
    },
    {
      num: "PHASE 5",
      title: "Custom Triton Kernels & GPU Profiling",
      status: "verified",
      statusLabel: "Verified (L4)",
      metric: "7.03× W4A16 · 47× Paged · 1.55× E2E",
      why: "Fuse memory-bound ops (RMSNorm+RoPE, W4A16/W8A16 dequant-matmul, paged decode) inside GPU SRAM registers to turn compression into real speed.",
      io: "Input: packed quantized weights + scattered KV block pool → Output: fused GPU execution saturating HBM bandwidth.",
      files: "src/llm_engine/kernels/ (rmsnorm_rope, quant_matmul, paged_decode), tests/test_kernels.py, scripts/benchmark_triton.py",
      gate: "Higher tokens/sec and higher achieved HBM bandwidth (GB/s vs theoretical GPU peak) than our own Phase 4 eager PyTorch implementation.",
      servingMetric: "Achieved HBM bandwidth (GB/s, % of peak) and decode throughput (tok/s).",
      proof:
        "MEASURED ON NVIDIA L4 (23.7 GB, 300 GB/s peak, PyTorch 2.14.1+cu130, Triton 3.8.0): 56/56 GPU parity tests passed (17.13s) · Kernel microbenchmarks vs eager: RMSNorm+RoPE 8.49× (0.0043 ms), W8A16 4.22× (135.1 GB/s, 45.0% peak), W4A16 g=64 7.03× (0.0224 ms — 2.73× faster than FP16!), PagedAttn Decode 47.03× (0.206 ms) · End-to-end Qwen2.5-0.5B INT4: 16.13 → 24.92 tok/s (1.55×), 7.4 → 11.4 GB/s · Scale-up Qwen2.5-1.5B: FP16 3.09 GB → INT4 1.14 GB (-63.0%), Triton INT4 14.08 → 21.68 tok/s (1.54×, 24.9 GB/s) · Full Phases 1–5 GPU suite: 81 passed in 119.75s.",
    },
  ];

  const roadmapList = $("#roadmap-list");
  roadmapList.innerHTML = phases
    .map(
      (p, i) => `
      <article class="phase-item ${i === 0 ? "open" : ""}" data-phase="${i}">
        <button type="button" class="phase-trigger" aria-expanded="${i === 0 ? "true" : "false"}">
          <span class="phase-num">${p.num}</span>
          <span class="phase-title-wrap">
            <span class="phase-title">${p.title}</span>
            <span class="phase-metric-preview">${p.metric}</span>
          </span>
          <span class="phase-status ${p.status}">${p.statusLabel}</span>
          <span class="phase-chevron" aria-hidden="true">&#9656;</span>
        </button>
        <div class="phase-panel">
          <div class="phase-grid">
            <div class="phase-field">
              <h4>Why It Exists</h4>
              <p>${p.why}</p>
            </div>
            <div class="phase-field">
              <h4>Input &rarr; Output</h4>
              <p>${p.io}</p>
            </div>
            <div class="phase-field">
              <h4>Hard Verification Gate</h4>
              <p>${p.gate}</p>
            </div>
            <div class="phase-field">
              <h4>Serving Metric &amp; Files</h4>
              <p>${p.servingMetric}<br /><code>${p.files}</code></p>
            </div>
          </div>
          ${p.proof ? `<div class="phase-proof-strip">${p.proof}</div>` : ""}
        </div>
      </article>`
    )
    .join("");

  roadmapList.querySelectorAll(".phase-trigger").forEach((btn) => {
    btn.addEventListener("click", () => {
      const item = btn.closest(".phase-item");
      const open = item.classList.toggle("open");
      btn.setAttribute("aria-expanded", String(open));
    });
  });

  /* ------------------------------------------------------------------------
     5. Module 5: Layer-by-Layer Error Amplification Demo
  ------------------------------------------------------------------------ */
  const TOTAL_LAYERS = 28;
  const errLayerSlider = $("#err-layer");
  const errMagSlider = $("#err-mag");
  const errSvg = $("#err-svg");
  let errMode = "probe";

  function simulateBinarySearch(bugLayer) {
    let lo = 1;
    let hi = TOTAL_LAYERS;
    const probes = [];
    while (lo < hi) {
      const mid = Math.floor((lo + hi) / 2);
      const isClean = mid < bugLayer;
      probes.push({ layer: mid, clean: isClean });
      if (isClean) lo = mid + 1;
      else hi = mid;
    }
    probes.push({ layer: lo, clean: false, found: true });
    return probes;
  }

  function renderErrorLab() {
    const injectLayer = Number(errLayerSlider.value);
    const mag = Math.pow(10, Number(errMagSlider.value));
    $("#err-layer-val").textContent = `Layer ${injectLayer}`;
    $("#err-mag-val").textContent = mag.toExponential(1);

    const floorErr = 1e-7;
    const growthRate = 1.48; // illustrative compounding through nonlinear MLP/softmax blocks
    const values = [];
    for (let l = 1; l <= TOTAL_LAYERS; l++) {
      if (l < injectLayer) {
        values.push(floorErr * (1 + 0.15 * Math.sin(l * 1.7)));
      } else {
        const raw = mag * Math.pow(growthRate, l - injectLayer);
        values.push(Math.min(50, raw));
      }
    }

    const finalErr = values[TOTAL_LAYERS - 1];
    const ampMult = finalErr / mag;
    const probes = simulateBinarySearch(injectLayer);
    const actualProbeCount = probes.filter((p) => !p.found).length;

    $("#err-first-fail").textContent = `Layer ${injectLayer}`;
    $("#err-final-val").textContent = formatSci(finalErr);
    $("#err-amp-mult").textContent =
      ampMult >= 1000 ? `${ampMult.toExponential(1)}×` : `${ampMult.toFixed(1)}×`;
    $("#err-checks").textContent =
      errMode === "probe" ? `${actualProbeCount} probes` : "Blind (1..28)";

    // SVG Log-Scale Chart (-7 .. +2)
    const W = 820;
    const H = 260;
    const padL = 58;
    const padR = 24;
    const padT = 26;
    const padB = 40;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const logMin = -7.5;
    const logMax = 2;

    const xOf = (l) => padL + ((l - 1) / (TOTAL_LAYERS - 1)) * plotW;
    const yOf = (v) => {
      const lv = Math.max(logMin, Math.min(logMax, Math.log10(v)));
      return padT + plotH - ((lv - logMin) / (logMax - logMin)) * plotH;
    };

    // Gridlines
    const ticks = [-7, -5, -4, -2, 0, 2];
    let grid = "";
    for (const t of ticks) {
      const y = yOf(Math.pow(10, t));
      const isGate = t === -4;
      grid += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="${isGate ? "#34D399" : "rgba(255,255,255,0.06)"}" stroke-width="${isGate ? 1.4 : 1}" ${isGate ? 'stroke-dasharray="6 4"' : ""} />`;
      grid += `<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="11" fill="${isGate ? "#34D399" : "#646B7D"}">1e${t}</text>`;
    }

    const gateY = yOf(1e-4);
    grid += `<text x="${W - padR}" y="${(gateY - 6).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="10" fill="#34D399">PARITY GATE (1e-4)</text>`;

    // X-axis labels
    let xAxis = "";
    [1, 7, 14, 21, 28].forEach((l) => {
      xAxis += `<text x="${xOf(l).toFixed(1)}" y="${H - 14}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11" fill="#646B7D">L${l}</text>`;
    });

    if (errMode === "final") {
      // Only show final output bar — illustrates why blind debugging is useless!
      const lx = xOf(28);
      const ly = yOf(finalErr);
      errSvg.innerHTML =
        grid +
        xAxis +
        `<rect x="${padL}" y="${padT}" width="${plotW - 22}" height="${plotH}" fill="rgba(255,255,255,0.025)" rx="4" />` +
        `<text x="${(padL + (plotW - 22) / 2).toFixed(1)}" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" font-family="Inter, sans-serif" font-size="13" fill="#8B92A5">Layers 1–27 are hidden without teacher-forced probing — you only see the explosion at L28.</text>` +
        `<circle cx="${lx.toFixed(1)}" cy="${ly.toFixed(1)}" r="7" fill="#F87171" stroke="#0A0B0E" stroke-width="2" />` +
        `<text x="${(lx - 12).toFixed(1)}" y="${(ly - 10).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="11" font-weight="600" fill="#F87171">L28: ${formatSci(finalErr)}</text>`;

      $("#err-trace-wrap").innerHTML =
        `<span class="probe-chip fail">End-to-End Only: sees L28 = ${formatSci(finalErr)} &gt; 1e-4, with 28 suspect layers.</span>`;
      $("#err-explain").innerHTML =
        `Checking only final logits leaves you guessing among all ${TOTAL_LAYERS} layers. Switch back to <strong>Teacher-Forced Probe</strong> to feed the oracle's exact hidden state into each candidate layer and isolate Layer ${injectLayer} in just ${actualProbeCount} probes.`;
      return;
    }

    // Full layer curve
    const pts = values.map((v, i) => `${xOf(i + 1).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
    const areaPts = `${xOf(1).toFixed(1)},${yOf(Math.pow(10, logMin)).toFixed(1)} ${pts} ${xOf(TOTAL_LAYERS).toFixed(1)},${yOf(Math.pow(10, logMin)).toFixed(1)}`;

    let probeDots = "";
    for (const p of probes) {
      const px = xOf(p.layer);
      const py = yOf(values[p.layer - 1]);
      const col = p.found ? "#38BDF8" : p.clean ? "#34D399" : "#F87171";
      probeDots += `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${p.found ? 7 : 5}" fill="${col}" stroke="#0A0B0E" stroke-width="1.8" />`;
    }

    const injX = xOf(injectLayer);
    const injLine = `<line x1="${injX.toFixed(1)}" y1="${padT}" x2="${injX.toFixed(1)}" y2="${H - padB}" stroke="#F87171" stroke-width="1.2" stroke-dasharray="3 3" opacity="0.65" />`;

    errSvg.innerHTML =
      grid +
      xAxis +
      injLine +
      `<polygon points="${areaPts}" fill="rgba(248, 113, 113, 0.08)" />` +
      `<polyline points="${pts}" fill="none" stroke="#F87171" stroke-width="2.4" stroke-linejoin="round" />` +
      probeDots +
      `<text x="${injX.toFixed(1)}" y="${padT - 8}" text-anchor="${injectLayer > 22 ? "end" : "start"}" font-family="JetBrains Mono, monospace" font-size="11" fill="#F87171">Bug injected @ L${injectLayer}</text>`;

    $("#err-trace-wrap").innerHTML = probes
      .map((p, idx) => {
        if (p.found) {
          return `<span class="probe-chip found">Result: L${p.layer} ✓ root cause isolated</span>`;
        }
        return `<span class="probe-chip ${p.clean ? "clean" : "fail"}">Probe ${idx + 1}: L${p.layer} ${p.clean ? "PASS" : "FAIL"}</span>`;
      })
      .join("");

    $("#err-explain").innerHTML =
      `<strong>Teacher-forcing</strong> feeds the oracle's ground-truth input tensor into layer <em>k</em> so downstream drift cannot hide where the bug started. Binary search checks <code>${probes.filter((p) => !p.found).map((p) => "L" + p.layer).join(" → ")}</code> and pins down <strong>Layer ${injectLayer}</strong> in <strong>${actualProbeCount}</strong> probes (O(log N)).`;
  }

  errLayerSlider.addEventListener("input", renderErrorLab);
  errMagSlider.addEventListener("input", renderErrorLab);
  $$("#err-mode-btns .seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      errMode = b.dataset.mode;
      $$("#err-mode-btns .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
      renderErrorLab();
    });
  });
  renderErrorLab();
})();
