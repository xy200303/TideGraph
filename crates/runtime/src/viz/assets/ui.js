// Right-hand Floating Inspector Sheet rendering (zero innerHTML XSS)
const drawerEl = document.getElementById("drawer");
const drawerTitleEl = document.getElementById("drawer-title");
const drawerBodyEl = document.getElementById("drawer-body");
const hubsBtn = document.getElementById("btn-hubs");

function openDrawer(mode) {
  state.drawerMode = mode;
  drawerEl.classList.add("is-open");
  hubsBtn.setAttribute("aria-pressed", String(mode === "hubs"));
  renderCommBar();
  renderDrawer();
  scheduleOverlayRefresh();
}

function closeDrawer(clearSelected = true) {
  const wasNode = state.drawerMode === "node";
  state.drawerMode = "closed";
  drawerEl.classList.remove("is-open");
  hubsBtn.setAttribute("aria-pressed", "false");
  if (clearSelected && wasNode && state.selectedNode >= 0) {
    state.selectedNode = -1;
    applySceneHighlight();
  }
  renderCommBar();
  scheduleOverlayRefresh();
}

function selectNode(origIdx, switchEgoCenter = false) {
  if (origIdx < 0 || origIdx >= N) return;
  state.selectedNode = origIdx;
  if (switchEgoCenter) {
    state.egoCenter = origIdx;
    void mountActiveScene(false);
  } else if (graph && graph.isReady && currentScene && currentScene.kind === "overview") {
    const sIdx = currentScene.realToScene[origIdx];
    if (sIdx >= 0 && graph.getZoomLevel() < 1.85) {
      graph.zoomToPointByIndex(sIdx, state.motion ? 360 : 0, 2.05, false, state.motion);
    }
  }
  applySceneHighlight();
  openDrawer("node");
}

function renderDrawer() {
  drawerBodyEl.textContent = "";
  const pal = readThemePalette();

  if (state.drawerMode === "path") {
    drawerTitleEl.textContent = "探索最短路径";
    const form = document.createElement("div");
    form.className = "path-form";

    const buildPicker = (labelTxt, currentVal, onChange) => {
      const wrap = document.createElement("div");
      const lbl = document.createElement("label");
      lbl.className = "field-label";
      lbl.textContent = labelTxt;
      const sel = document.createElement("select");
      sel.className = "node-select";
      const pool = rankedNodes.slice(0, Math.min(N, 300));
      if (!pool.includes(currentVal) && currentVal < N) pool.unshift(currentVal);
      for (const idx of pool) {
        const opt = document.createElement("option");
        opt.value = String(idx);
        opt.textContent = `${labelOfNode(idx)}（度 ${nodeDeg[idx]}）`;
        if (idx === currentVal) opt.selected = true;
        sel.appendChild(opt);
      }
      sel.addEventListener("change", () => onChange(parseInt(sel.value, 10)));
      wrap.append(lbl, sel);
      return wrap;
    };

    form.appendChild(buildPicker("起点节点", state.pathStart, (val) => {
      state.pathStart = val;
      void mountActiveScene(false).then(renderDrawer);
    }));
    form.appendChild(buildPicker("目标节点", state.pathEnd, (val) => {
      state.pathEnd = val;
      void mountActiveScene(false).then(renderDrawer);
    }));

    const actions = document.createElement("div");
    actions.className = "drawer-actions";
    const swapBtn = document.createElement("button");
    swapBtn.type = "button";
    swapBtn.className = "action-btn";
    swapBtn.textContent = "交换起终点";
    swapBtn.addEventListener("click", () => {
      const tmp = state.pathStart;
      state.pathStart = state.pathEnd;
      state.pathEnd = tmp;
      void mountActiveScene(false).then(renderDrawer);
    });
    const modeBtn = document.createElement("button");
    modeBtn.type = "button";
    modeBtn.className = "action-btn";
    modeBtn.textContent = state.pathWeighted ? "当前：加权代价" : "当前：最少跳数";
    modeBtn.addEventListener("click", () => {
      state.pathWeighted = !state.pathWeighted;
      void mountActiveScene(false).then(renderDrawer);
    });
    actions.append(swapBtn, modeBtn);
    drawerBodyEl.append(form, actions);

    if (!state.activePath) {
      const empty = document.createElement("p");
      empty.className = "empty-note";
      empty.textContent = "未找到相连通的路径（两点分属不同连通分量或被边权重下限过滤）。";
      drawerBodyEl.appendChild(empty);
      return;
    }

    const head = document.createElement("div");
    head.className = "sub-heading";
    const hSpan = document.createElement("span");
    hSpan.textContent = "路径途经节点";
    const hSmall = document.createElement("small");
    hSmall.textContent = `共 ${state.activePath.nodes.length - 1} 跳`;
    head.append(hSpan, hSmall);
    drawerBodyEl.appendChild(head);

    state.activePath.nodes.forEach((orig, stepIdx) => {
      const row = document.createElement("button");
      row.type = "button";
      row.className = "atlas-row";
      const left = document.createElement("span");
      left.className = "atlas-row-left";
      const dot = document.createElement("i");
      dot.className = "atlas-comm-dot";
      dot.style.background = pal.hues[hueSlotOfNode(orig)];
      const txt = document.createElement("span");
      txt.textContent = `${stepIdx + 1}. ${labelOfNode(orig)}`;
      left.append(dot, txt);
      const right = document.createElement("b");
      right.textContent = stepIdx === 0 ? "起点" : (stepIdx === state.activePath.nodes.length - 1 ? "终点" : `第 ${stepIdx} 跳`);
      row.append(left, right);
      row.addEventListener("click", () => {
        state.egoCenter = orig;
        state.selectedNode = orig;
        switchTab("ego");
      });
      drawerBodyEl.appendChild(row);
    });
    return;
  }

  if (state.drawerMode === "node" && state.selectedNode >= 0) {
    const idx = state.selectedNode;
    drawerTitleEl.textContent = labelOfNode(idx);

    if (hasCommunities) {
      const badge = document.createElement("div");
      badge.className = "comm-badge";
      const dot = document.createElement("i");
      dot.style.background = pal.hues[hueSlotOfNode(idx)];
      const txt = document.createElement("span");
      txt.textContent = `所属群落 C${nodeComm[idx]}`;
      badge.append(dot, txt);
      drawerBodyEl.appendChild(badge);
    }

    const grid = document.createElement("div");
    grid.className = "meta-grid";
    const addBox = (k, v) => {
      const box = document.createElement("div");
      box.className = "meta-box";
      const s = document.createElement("span");
      s.textContent = k;
      const b = document.createElement("strong");
      b.textContent = v;
      box.append(s, b);
      grid.appendChild(box);
    };
    addBox("原始节点 ID", `#${nodeOrigId[idx]}`);
    addBox("节点度数", nodeDeg[idx].toLocaleString());
    if (hasScores) addBox("重要度得分", nodeScore[idx].toExponential(3));
    drawerBodyEl.appendChild(grid);

    if (nodeProps && nodeProps[idx] && Object.keys(nodeProps[idx]).length > 0) {
      const tbl = document.createElement("table");
      tbl.className = "prop-table";
      for (const [pk, pv] of Object.entries(nodeProps[idx])) {
        const tr = document.createElement("tr");
        const td1 = document.createElement("td");
        const td2 = document.createElement("td");
        td1.textContent = pk;
        td2.textContent = pv === null ? "null" : String(pv);
        tr.append(td1, td2);
        tbl.appendChild(tr);
      }
      drawerBodyEl.appendChild(tbl);
    }

    const actions = document.createElement("div");
    actions.className = "drawer-actions";
    const egoBtn = document.createElement("button");
    egoBtn.type = "button";
    egoBtn.className = "action-btn is-primary";
    egoBtn.textContent = state.tab === "ego" && state.egoCenter === idx
      ? (state.egoHops === 1 ? "扩展至 2 跳邻域" : "收拢为 1 跳邻域")
      : "聚焦局部邻域";
    egoBtn.addEventListener("click", () => {
      if (state.tab === "ego" && state.egoCenter === idx) {
        state.egoHops = state.egoHops === 1 ? 2 : 1;
        void mountActiveScene(false).then(renderDrawer);
      } else {
        state.egoCenter = idx;
        state.egoHops = 1;
        switchTab("ego");
      }
    });

    const pathBtn = document.createElement("button");
    pathBtn.type = "button";
    pathBtn.className = "action-btn";
    pathBtn.textContent = "设为路径起点";
    pathBtn.addEventListener("click", () => {
      state.pathStart = idx;
      if (state.pathEnd === idx && rankedNodes.length > 1) {
        state.pathEnd = rankedNodes[0] === idx ? rankedNodes[1] : rankedNodes[0];
      }
      switchTab("path");
    });
    actions.append(egoBtn, pathBtn);
    drawerBodyEl.appendChild(actions);

    const s = adjOffsets[idx], e = adjOffsets[idx + 1];
    const pairs = [];
    for (let p = s; p < e; p++) {
      if (adjWts[p] >= state.minWeight) pairs.push([adjNbrs[p], adjWts[p]]);
    }
    pairs.sort((a, b) => b[1] - a[1]);

    const head = document.createElement("div");
    head.className = "sub-heading";
    const h1 = document.createElement("span");
    h1.textContent = "直接相连节点";
    const h2 = document.createElement("small");
    h2.textContent = `${pairs.length} 个邻居`;
    head.append(h1, h2);
    drawerBodyEl.appendChild(head);

    for (const [nb, wt] of pairs.slice(0, 28)) {
      const row = document.createElement("button");
      row.type = "button";
      row.className = "atlas-row";
      const left = document.createElement("span");
      left.className = "atlas-row-left";
      const dot = document.createElement("i");
      dot.className = "atlas-comm-dot";
      dot.style.background = pal.hues[hueSlotOfNode(nb)];
      const nameEl = document.createElement("span");
      nameEl.textContent = labelOfNode(nb);
      left.append(dot, nameEl);
      const valEl = document.createElement("b");
      valEl.textContent = wt.toFixed(3);
      row.append(left, valEl);
      row.addEventListener("click", () => selectNode(nb, state.tab === "ego"));
      drawerBodyEl.appendChild(row);
    }
    return;
  }

  // Default drawer: Top Hubs & Community Directory
  drawerTitleEl.textContent = hasScores ? "高分核心枢纽" : "核心度数枢纽";
  if (hasCommunities) {
    const cHead = document.createElement("div");
    cHead.className = "sub-heading";
    cHead.style.marginTop = "0";
    const c1 = document.createElement("span");
    c1.textContent = `社区群落 (${communities.length})`;
    const c2 = document.createElement("small");
    c2.textContent = "点击聚焦";
    cHead.append(c1, c2);
    drawerBodyEl.appendChild(cHead);

    communities.slice(0, 16).forEach((c, idx) => {
      const row = document.createElement("button");
      row.type = "button";
      row.className = "atlas-row";
      const left = document.createElement("span");
      left.className = "atlas-row-left";
      const dot = document.createElement("i");
      dot.className = "atlas-comm-dot";
      dot.style.background = pal.hues[idx % PALETTE_SIZE];
      const txt = document.createElement("span");
      txt.textContent = c.top_hub ? `C${c.id} · ${c.top_hub}` : `社区 C${c.id}`;
      left.append(dot, txt);
      const cnt = document.createElement("b");
      cnt.textContent = `${c.count.toLocaleString()} 点`;
      row.append(left, cnt);
      row.addEventListener("click", () => {
        state.focusedComm = state.focusedComm === c.id ? null : c.id;
        state.selectedNode = -1;
        if (state.tab !== "overview") switchTab("overview");
        else {
          renderCommBar();
          applySceneHighlight();
        }
      });
      drawerBodyEl.appendChild(row);
    });
  }

  const nHead = document.createElement("div");
  nHead.className = "sub-heading";
  const n1 = document.createElement("span");
  n1.textContent = "Top 30 枢纽节点";
  const n2 = document.createElement("small");
  n2.textContent = hasScores ? "按算子得分" : "按连接度数";
  nHead.append(n1, n2);
  drawerBodyEl.appendChild(nHead);

  for (const idx of rankedNodes.slice(0, 30)) {
    const row = document.createElement("button");
    row.type = "button";
    row.className = "atlas-row";
    const left = document.createElement("span");
    left.className = "atlas-row-left";
    const dot = document.createElement("i");
    dot.className = "atlas-comm-dot";
    dot.style.background = pal.hues[hueSlotOfNode(idx)];
    const txt = document.createElement("span");
    txt.textContent = labelOfNode(idx);
    left.append(dot, txt);
    const metric = document.createElement("b");
    metric.textContent = hasScores ? nodeScore[idx].toExponential(2) : `度 ${nodeDeg[idx]}`;
    row.append(left, metric);
    row.addEventListener("click", () => selectNode(idx, false));
    drawerBodyEl.appendChild(row);
  }
}

// Top Tab Navigation
function switchTab(nextTab) {
  if (nextTab === "super" && !hasCommunities) return;
  state.tab = nextTab;
  state.hoveredPoint = -1;
  hoveredWorldPos = null;
  for (const id of ["overview", "ego", "path", "super"]) {
    const el = document.getElementById(`tab-${id}`);
    if (el) el.setAttribute("aria-selected", String(id === nextTab));
  }
  if (nextTab === "ego") {
    if (state.selectedNode >= 0) state.egoCenter = state.selectedNode;
    state.selectedNode = state.egoCenter;
    openDrawer("node");
  } else if (nextTab === "path") {
    state.selectedNode = -1;
    openDrawer("path");
  } else if (nextTab === "super") {
    state.selectedNode = -1;
    if (state.drawerMode !== "hubs") closeDrawer(false);
  } else {
    state.selectedNode = -1;
    if (state.drawerMode === "path" || state.drawerMode === "node") closeDrawer(false);
  }
  void mountActiveScene(false).then(() => {
    if (state.drawerMode !== "closed") renderDrawer();
  });
}

document.getElementById("tab-overview").addEventListener("click", () => switchTab("overview"));
document.getElementById("tab-ego").addEventListener("click", () => switchTab("ego"));
document.getElementById("tab-path").addEventListener("click", () => switchTab("path"));
document.getElementById("tab-super").addEventListener("click", () => switchTab("super"));
document.getElementById("btn-back-overview").addEventListener("click", () => {
  state.selectedNode = -1;
  switchTab("overview");
});

// Layer Density Switcher
function setDensity(nextDensity) {
  state.density = nextDensity;
  for (const d of ["backbone", "network", "nebula"]) {
    document.getElementById(`layer-${d}`).setAttribute("aria-pressed", String(d === nextDensity));
  }
  void mountActiveScene(nextDensity === "nebula");
}
for (const d of ["backbone", "network", "nebula"]) {
  document.getElementById(`layer-${d}`).setAttribute("aria-pressed", String(d === state.density));
  document.getElementById(`layer-${d}`).addEventListener("click", () => setDensity(d));
}

// Theme Switcher (深空 / 浅色)
function setTheme(themeName) {
  document.body.setAttribute("data-theme", themeName);
  syncThemeButtons();
  void mountActiveScene(false).then(() => {
    if (state.drawerMode !== "closed") renderDrawer();
  });
}
document.getElementById("theme-dark").addEventListener("click", () => setTheme("dark"));
document.getElementById("theme-light").addEventListener("click", () => setTheme("light"));

// Motion Switch
document.getElementById("btn-motion").addEventListener("click", () => {
  state.motion = !state.motion;
  syncMotionUi();
  if (graph && graph.isReady) {
    const sim = state.motion && currentScene && currentScene.kind === "overview";
    graph.setConfigPartial({ enableSimulation: sim });
    if (sim) {
      graph.start(currentScene && currentScene.hasCloud ? 0.16 : 0.22);
    } else {
      graph.pause();
    }
  }
  scheduleOverlayRefresh();
});

// Hubs Drawer Toggle
hubsBtn.addEventListener("click", () => {
  if (state.drawerMode === "hubs") closeDrawer(false);
  else openDrawer("hubs");
});
document.getElementById("btn-drawer-close").addEventListener("click", () => closeDrawer(true));

// Zoom & Fit Controls
document.getElementById("btn-zoom-in").addEventListener("click", () => {
  if (graph && graph.isReady) graph.setZoomLevel(graph.getZoomLevel() * 1.32, state.motion ? 220 : 0, state.motion);
});
document.getElementById("btn-zoom-out").addEventListener("click", () => {
  if (graph && graph.isReady) graph.setZoomLevel(graph.getZoomLevel() / 1.32, state.motion ? 220 : 0, state.motion);
});
document.getElementById("btn-fit").addEventListener("click", () => {
  if (state.tab === "overview" && state.selectedNode >= 0) {
    state.selectedNode = -1;
    if (state.drawerMode === "node") closeDrawer(false);
    applySceneHighlight();
  }
  fitActiveScene(state.motion ? 360 : 0);
});

// Visual Tuning Popover & Sliders
const tuneBtn = document.getElementById("btn-tune");
const tunePopover = document.getElementById("tune-popover");
tuneBtn.addEventListener("click", (ev) => {
  ev.stopPropagation();
  const open = tunePopover.classList.toggle("is-open");
  tuneBtn.setAttribute("aria-expanded", String(open));
});
document.addEventListener("click", (ev) => {
  if (!tunePopover.contains(ev.target) && ev.target !== tuneBtn) {
    tunePopover.classList.remove("is-open");
    tuneBtn.setAttribute("aria-expanded", "false");
  }
});

document.getElementById("ctrl-size").addEventListener("input", (ev) => {
  state.sizeScale = parseFloat(ev.target.value);
  document.getElementById("val-size").textContent = `${state.sizeScale.toFixed(1)}×`;
  void mountActiveScene(false);
});
document.getElementById("ctrl-alpha").addEventListener("input", (ev) => {
  state.edgeAlpha = parseFloat(ev.target.value);
  document.getElementById("val-alpha").textContent = state.edgeAlpha.toFixed(2);
  if (graph && graph.isReady) {
    graph.setConfigPartial({ linkOpacity: state.edgeAlpha });
    graph.render(state.motion ? undefined : 0, 0);
  }
  scheduleOverlayRefresh();
});
weightSlider.addEventListener("input", (ev) => {
  state.minWeight = parseFloat(ev.target.value);
  weightVal.textContent = state.minWeight.toFixed(2);
  void mountActiveScene(false);
});
document.getElementById("ctrl-labels").addEventListener("input", (ev) => {
  state.labelLimit = parseInt(ev.target.value, 10);
  document.getElementById("val-labels").textContent = String(state.labelLimit);
  scheduleOverlayRefresh();
});

// Composite HiDPI PNG Export (WebGL canvas + Canvas2D halos & labels)
document.getElementById("btn-png").addEventListener("click", () => {
  requestAnimationFrame((now) => {
    paintCanvasOverlay(now);
    const pal = readThemePalette();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const out = document.createElement("canvas");
    out.width = Math.floor(stageEl.clientWidth * dpr);
    out.height = Math.floor(stageEl.clientHeight * dpr);
    const ctx = out.getContext("2d");
    ctx.fillStyle = pal.sky;
    ctx.fillRect(0, 0, out.width, out.height);
    cosmoContainer.querySelectorAll("canvas").forEach((c) => ctx.drawImage(c, 0, 0, out.width, out.height));
    const fb = document.getElementById("fallback-canvas");
    if (fb.style.display === "block") ctx.drawImage(fb, 0, 0, out.width, out.height);
    ctx.drawImage(labelCanvas, 0, 0, out.width, out.height);
    const a = document.createElement("a");
    a.download = "tidegraph_atlas.png";
    a.href = out.toDataURL("image/png");
    a.click();
  });
});

// Instant Search Combobox
const searchInput = document.getElementById("search-input");
const searchResults = document.getElementById("search-results");
searchInput.addEventListener("input", () => {
  const q = searchInput.value.trim().toLowerCase();
  searchResults.textContent = "";
  if (!q) {
    searchResults.style.display = "none";
    return;
  }
  const matches = [];
  for (let k = 0; k < rankedNodes.length && matches.length < 16; k++) {
    const i = rankedNodes[k];
    if (labelOfNode(i).toLowerCase().includes(q) || String(nodeOrigId[i]) === q) {
      matches.push(i);
    }
  }
  if (!matches.length) {
    searchResults.style.display = "none";
    return;
  }
  for (const idx of matches) {
    const item = document.createElement("button");
    item.type = "button";
    item.className = "search-item";
    const s1 = document.createElement("span");
    s1.textContent = labelOfNode(idx);
    const s2 = document.createElement("small");
    s2.textContent = hasCommunities ? `C${nodeComm[idx]} · 度 ${nodeDeg[idx]}` : `度 ${nodeDeg[idx]}`;
    item.append(s1, s2);
    item.addEventListener("click", () => {
      searchResults.style.display = "none";
      searchInput.value = labelOfNode(idx);
      if (state.tab !== "overview" && state.tab !== "ego") switchTab("overview");
      selectNode(idx, state.tab === "ego");
    });
    searchResults.appendChild(item);
  }
  searchResults.style.display = "block";
});

window.addEventListener("keydown", (ev) => {
  if (ev.key === "/" && document.activeElement !== searchInput) {
    ev.preventDefault();
    searchInput.focus();
  } else if (ev.key === "Escape") {
    searchResults.style.display = "none";
    tunePopover.classList.remove("is-open");
    if (state.selectedNode >= 0) {
      state.selectedNode = -1;
      if (state.drawerMode === "node") closeDrawer(false);
      applySceneHighlight();
    }
  }
});

window.addEventListener("resize", () => {
  requestAnimationFrame(() => scheduleOverlayRefresh());
});

// 1. Instant synchronous first-paint (< 30 ms) via HiDPI Canvas2D preview
await mountActiveScene(false);

// 2. Load @cosmos.gl/graph v3.6.2 (MIT / Apache-2.0 WebGL2 GPU Nebula Engine) with single unified luma.gl bundle
async function loadCosmosGraphModule() {
  const urls = [
    "https://esm.sh/@cosmos.gl/graph@3.6.2?bundle",
    "https://esm.sh/@cosmos.gl/graph@3.6.2"
  ];
  let lastErr = null;
  for (const url of urls) {
    try {
      const mod = await import(url);
      if (mod && mod.Graph) return mod.Graph;
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr || new Error("Unable to load @cosmos.gl/graph@3.6.2");
}

try {
  GraphClass = await loadCosmosGraphModule();
} catch (_) {
  GraphClass = null;
}

if (GraphClass) {
  await mountActiveScene(true);
}
