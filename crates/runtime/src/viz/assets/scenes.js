// Populate static header & dock counts
document.getElementById("graph-title").textContent = DATA.meta.title;
document.getElementById("count-backbone").textContent = formatCompact(backboneCount);
document.getElementById("count-network").textContent = formatCompact(N);
document.getElementById("count-nebula").textContent = formatCompact(N + ambientCount);
if (hasCommunities) {
  document.getElementById("tab-super").style.display = "inline-flex";
}

const weightSlider = document.getElementById("ctrl-weight");
const weightVal = document.getElementById("val-weight");
weightSlider.min = String(minEdgeW);
weightSlider.max = String(Math.max(maxEdgeW, minEdgeW + 1e-6));
weightSlider.step = String(Math.max((maxEdgeW - minEdgeW) / 200, 1e-4));
weightSlider.value = String(minEdgeW);
weightVal.textContent = minEdgeW.toFixed(2);

function syncThemeButtons() {
  const dark = document.body.getAttribute("data-theme") === "dark";
  document.getElementById("theme-dark").setAttribute("aria-pressed", String(dark));
  document.getElementById("theme-light").setAttribute("aria-pressed", String(!dark));
}
syncThemeButtons();

function syncMotionUi() {
  const btn = document.getElementById("btn-motion");
  btn.setAttribute("aria-checked", String(state.motion));
  const dot = document.getElementById("live-dot");
  dot.classList.toggle("is-paused", !state.motion);
}
syncMotionUi();

// Sleek single-row floating community pills bar
const commBarEl = document.getElementById("comm-bar");
function renderCommBar() {
  commBarEl.textContent = "";
  if (!hasCommunities || communities.length <= 1 || state.tab !== "overview") {
    commBarEl.style.display = "none";
    return;
  }
  commBarEl.style.display = "flex";
  commBarEl.classList.toggle("has-drawer", state.drawerMode !== "closed");
  const pal = readThemePalette();
  const maxPills = Math.min(communities.length, 10);

  if (state.focusedComm !== null) {
    const allBtn = document.createElement("button");
    allBtn.type = "button";
    allBtn.className = "atlas-comm-pill";
    allBtn.textContent = "全部群落";
    allBtn.addEventListener("click", () => {
      state.focusedComm = null;
      renderCommBar();
      applySceneHighlight();
    });
    commBarEl.appendChild(allBtn);
  }

  for (let i = 0; i < maxPills; i++) {
    const c = communities[i];
    const pill = document.createElement("button");
    pill.type = "button";
    pill.className = "atlas-comm-pill" + (state.focusedComm === c.id ? " is-active" : "");
    const dot = document.createElement("i");
    dot.className = "atlas-comm-dot";
    dot.style.background = pal.hues[i % PALETTE_SIZE];
    const nameSpan = document.createElement("span");
    nameSpan.className = "atlas-comm-pill-label";
    nameSpan.textContent = c.top_hub ? `C${c.id} · ${c.top_hub}` : `社区 C${c.id}`;
    const cntSmall = document.createElement("small");
    cntSmall.textContent = formatCompact(c.count);
    pill.append(dot, nameSpan, cntSmall);
    pill.addEventListener("click", () => {
      state.focusedComm = state.focusedComm === c.id ? null : c.id;
      renderCommBar();
      applySceneHighlight();
    });
    commBarEl.appendChild(pill);
  }
}

// Active scene buffers compiled per (tab, density, theme)
let GraphClass = null;
let graph = null;
let currentScene = null;
let rafId = 0;
let heartbeatTimer = 0;
let currentAlpha = 0;
let hoveredWorldPos = null;

const stageEl = document.getElementById("stage");
const cosmoContainer = document.getElementById("cosmo-container");
const labelCanvas = document.getElementById("label-canvas");
const labelCtx = labelCanvas.getContext("2d");

function buildOverviewScene(pal) {
  const isNebula = state.density === "nebula";
  const isBackbone = state.density === "backbone";

  const visibleReal = [];
  const realToScene = new Int32Array(N);
  realToScene.fill(-1);
  for (let i = 0; i < N; i++) {
    if (isBackbone && !isBackboneNode[i]) continue;
    realToScene[i] = visibleReal.length;
    visibleReal.push(i);
  }
  const realCount = visibleReal.length;
  const extraAmbient = isNebula ? ambientCount : 0;
  const totalPoints = realCount + extraAmbient;

  const targetPos = new Float32Array(totalPoints * 2);
  const colors = new Float32Array(totalPoints * 4);
  const sizes = new Float32Array(totalPoints);
  const strokes = new Float32Array(totalPoints);
  const parentReal = new Int32Array(totalPoints);
  const beaconSceneIndices = [];

  for (let s = 0; s < realCount; s++) {
    const orig = visibleReal[s];
    parentReal[s] = orig;
    targetPos[s * 2] = baseWorldPos[orig * 2];
    targetPos[s * 2 + 1] = baseWorldPos[orig * 2 + 1];

    const rgba = pal.rgbas[hueSlotOfNode(orig)];
    const norm = Math.sqrt(Math.max(0, rankValue(orig)) / maxRank);
    const isBeacon = !isNebula || N <= 320 || isBackboneNode[orig] === 1;
    const boost = isBeacon && pal.isDark ? 0.16 : 0;

    colors[s * 4] = rgba[0] + (1 - rgba[0]) * boost;
    colors[s * 4 + 1] = rgba[1] + (1 - rgba[1]) * boost;
    colors[s * 4 + 2] = rgba[2] + (1 - rgba[2]) * boost;

    if (isBeacon) {
      colors[s * 4 + 3] = 0.98;
      sizes[s] = (isNebula ? 5.6 + 4.6 * norm : 4.8 + 9.4 * norm) * state.sizeScale;
      strokes[s] = isNebula ? 2.8 : 1.8;
      beaconSceneIndices.push(s);
    } else {
      const isSuper = ((orig * 2654435761) >>> 0) % 13 === 0;
      colors[s * 4 + 3] = isSuper ? (pal.isDark ? 0.90 : 0.78) : (pal.isDark ? 0.66 : 0.56);
      sizes[s] = (isSuper ? 2.3 : 1.65 + 0.85 * norm) * state.sizeScale;
      strokes[s] = 0;
    }
  }

  if (extraAmbient > 0) {
    const superA = pal.isDark ? 0.88 : 0.78;
    const coreA = pal.isDark ? 0.74 : 0.66;
    const midA = pal.isDark ? 0.56 : 0.50;
    const haloA = pal.isDark ? 0.38 : 0.34;

    for (let k = 0; k < extraAmbient; k++) {
      const pt = realCount + k;
      const pNode = ambientParent[k];
      parentReal[pt] = pNode;
      targetPos[pt * 2] = ambientPos[k * 2];
      targetPos[pt * 2 + 1] = ambientPos[k * 2 + 1];

      const rgba = pal.rgbas[hueSlotOfNode(pNode)];
      const tier = ambientTier[k];
      const glint = tier === 0 && pal.isDark ? 0.34 : 0;
      colors[pt * 4] = rgba[0] + (1 - rgba[0]) * glint;
      colors[pt * 4 + 1] = rgba[1] + (1 - rgba[1]) * glint;
      colors[pt * 4 + 2] = rgba[2] + (1 - rgba[2]) * glint;
      if (tier === 0) {
        colors[pt * 4 + 3] = superA;
        sizes[pt] = 2.15 * state.sizeScale;
      } else if (tier === 1) {
        colors[pt * 4 + 3] = coreA;
        sizes[pt] = 1.78 * state.sizeScale;
      } else if (tier === 2) {
        colors[pt * 4 + 3] = midA;
        sizes[pt] = 1.44 * state.sizeScale;
      } else {
        colors[pt * 4 + 3] = haloA;
        sizes[pt] = 1.16 * state.sizeScale;
      }
      strokes[pt] = 0;
    }
  }

  const linkPairs = [];
  const linkWidths = [];
  const linkOrigEdges = [];
  const pulseCandidates = [];

  for (let e = 0; e < E; e++) {
    if (edgeW[e] < state.minWeight) continue;
    const su = realToScene[edgeSrc[e]];
    const sv = realToScene[edgeDst[e]];
    if (su < 0 || sv < 0 || su === sv) continue;
    const wNorm = (edgeW[e] - minEdgeW) / edgeSpan;
    linkPairs.push(su, sv);
    linkWidths.push(isNebula ? 0.25 + wNorm * 0.65 : 0.6 + wNorm * 1.45);
    linkOrigEdges.push(e);
    pulseCandidates.push({ from: su, to: sv, weight: wNorm, hue: pal.hues[hueSlotOfNode(edgeSrc[e])] });
  }

  pulseCandidates.sort((a, b) => b.weight - a.weight);
  const pulseEdges = pulseCandidates.slice(0, 96).map((pe, idx) => ({
    from: pe.from,
    to: pe.to,
    hue: pe.hue,
    speed: 0.15 + pe.weight * 0.20 + (idx % 5) * 0.022,
    phase: (idx * 0.6180339887) % 1
  }));

  const labelOrder = [];
  for (const orig of interleavedOrder) {
    const s = realToScene[orig];
    if (s >= 0 && (isBackboneNode[orig] === 1 || !isNebula)) labelOrder.push(s);
  }
  for (const orig of interleavedOrder) {
    const s = realToScene[orig];
    if (s >= 0 && isBackboneNode[orig] === 0 && isNebula) labelOrder.push(s);
  }

  return {
    kind: "overview",
    hasCloud: isNebula && extraAmbient > 0,
    realCount,
    totalPoints,
    visibleReal,
    realToScene,
    parentReal,
    targetPos,
    colors,
    sizes,
    strokes,
    beaconSceneIndices,
    links: new Float32Array(linkPairs),
    linkWidths: new Float32Array(linkWidths),
    linkOrigEdges,
    pulseEdges,
    labelOrder,
    arrows: Boolean(DATA.meta.directed && !isNebula)
  };
}

function buildEgoScene(pal) {
  const center = Math.max(0, Math.min(N - 1, state.egoCenter));
  const hopMap = new Map([[center, 0]]);
  const queue = [center];
  for (let q = 0; q < queue.length; q++) {
    const u = queue[q];
    const d = hopMap.get(u);
    if (d >= state.egoHops) continue;
    const a = adjOffsets[u], b = adjOffsets[u + 1];
    for (let p = a; p < b; p++) {
      if (adjWts[p] < state.minWeight) continue;
      const nb = adjNbrs[p];
      if (!hopMap.has(nb) && hopMap.size < 180) {
        hopMap.set(nb, d + 1);
        queue.push(nb);
      }
    }
  }

  const visibleReal = Array.from(hopMap.keys());
  const realToScene = new Int32Array(N);
  realToScene.fill(-1);
  visibleReal.forEach((orig, idx) => { realToScene[orig] = idx; });

  const count = visibleReal.length;
  const targetPos = new Float32Array(count * 2);
  const colors = new Float32Array(count * 4);
  const sizes = new Float32Array(count);
  const strokes = new Float32Array(count);

  const ring1 = visibleReal.filter((id) => hopMap.get(id) === 1);
  const ring2 = visibleReal.filter((id) => hopMap.get(id) === 2);
  const hasRing2 = ring2.length > 0;
  const r1Base = hasRing2 ? 780 : 1080;
  const r2Base = 1480;

  visibleReal.forEach((orig, s) => {
    const hop = hopMap.get(orig);
    if (hop === 0) {
      targetPos[s * 2] = HALF_SPACE;
      targetPos[s * 2 + 1] = HALF_SPACE;
      sizes[s] = 15.5 * state.sizeScale;
      strokes[s] = 2.8;
    } else if (hop === 1) {
      const idx = ring1.indexOf(orig);
      const ang = (6.2831853 * idx) / Math.max(1, ring1.length) - 1.5708;
      const r = r1Base + (ring1.length > 8 ? (idx % 3) * 105 : 0);
      targetPos[s * 2] = HALF_SPACE + r * Math.cos(ang);
      targetPos[s * 2 + 1] = HALF_SPACE + r * Math.sin(ang);
      sizes[s] = 9.8 * state.sizeScale;
      strokes[s] = 2.2;
    } else {
      const idx = ring2.indexOf(orig);
      const ang = (6.2831853 * idx) / Math.max(1, ring2.length) - 1.39;
      const r = r2Base + (idx % 2) * 95;
      targetPos[s * 2] = HALF_SPACE + r * Math.cos(ang);
      targetPos[s * 2 + 1] = HALF_SPACE + r * Math.sin(ang);
      sizes[s] = 7.4 * state.sizeScale;
      strokes[s] = 1.8;
    }
    const rgba = pal.rgbas[hueSlotOfNode(orig)];
    colors[s * 4] = rgba[0];
    colors[s * 4 + 1] = rgba[1];
    colors[s * 4 + 2] = rgba[2];
    colors[s * 4 + 3] = 0.98;
  });

  const linkPairs = [];
  const linkWidths = [];
  const pulseEdges = [];
  for (let e = 0; e < E; e++) {
    if (edgeW[e] < state.minWeight) continue;
    const su = realToScene[edgeSrc[e]];
    const sv = realToScene[edgeDst[e]];
    if (su < 0 || sv < 0 || su === sv) continue;
    const touchesCenter = su === 0 || sv === 0;
    const wNorm = (edgeW[e] - minEdgeW) / edgeSpan;
    linkPairs.push(su, sv);
    linkWidths.push(touchesCenter ? 1.8 + wNorm * 1.9 : 0.8 + wNorm * 0.9);
    if (touchesCenter) {
      pulseEdges.push({
        from: su,
        to: sv,
        hue: pal.hues[hueSlotOfNode(visibleReal[su === 0 ? sv : su])],
        speed: 0.24 + wNorm * 0.18,
        phase: (pulseEdges.length * 0.37) % 1
      });
    }
  }

  return {
    kind: "ego",
    hasCloud: false,
    realCount: count,
    totalPoints: count,
    visibleReal,
    realToScene,
    parentReal: Int32Array.from(visibleReal),
    targetPos,
    colors,
    sizes,
    strokes,
    beaconSceneIndices: Array.from({ length: count }, (_, i) => i),
    links: new Float32Array(linkPairs),
    linkWidths: new Float32Array(linkWidths),
    linkOrigEdges: [],
    pulseEdges,
    labelOrder: Array.from({ length: count }, (_, i) => i),
    egoRings: hasRing2 ? [r1Base, r2Base] : [r1Base],
    arrows: Boolean(DATA.meta.directed)
  };
}

function buildPathScene(pal) {
  state.activePath = findShortestPath(state.pathStart, state.pathEnd, state.pathWeighted);
  const pathNodes = state.activePath
    ? state.activePath.nodes
    : [state.pathStart, state.pathEnd].filter((v, i, a) => v >= 0 && v < N && a.indexOf(v) === i);
  const count = pathNodes.length;
  const realToScene = new Int32Array(N);
  realToScene.fill(-1);
  pathNodes.forEach((orig, s) => { realToScene[orig] = s; });

  const targetPos = new Float32Array(count * 2);
  const colors = new Float32Array(count * 4);
  const sizes = new Float32Array(count);
  const strokes = new Float32Array(count);
  const span = Math.min(2680, Math.max(1520, (count - 1) * 640));

  pathNodes.forEach((orig, s) => {
    const t = count <= 1 ? 0.5 : s / (count - 1);
    targetPos[s * 2] = HALF_SPACE - span * 0.5 + t * span;
    targetPos[s * 2 + 1] = HALF_SPACE + (count > 2 ? Math.sin(t * Math.PI) * -210 + (s % 2 === 0 ? 55 : -55) : 0);
    const rgba = pal.rgbas[hueSlotOfNode(orig)];
    colors[s * 4] = rgba[0];
    colors[s * 4 + 1] = rgba[1];
    colors[s * 4 + 2] = rgba[2];
    colors[s * 4 + 3] = 0.99;
    sizes[s] = (s === 0 || s === count - 1 ? 14.5 : 11.0) * state.sizeScale;
    strokes[s] = 2.8;
  });

  const linkPairs = [];
  const linkWidths = [];
  const pulseEdges = [];
  if (state.activePath && state.activePath.nodes.length > 1) {
    for (let i = 0; i + 1 < count; i++) {
      linkPairs.push(i, i + 1);
      linkWidths.push(3.4);
      pulseEdges.push({
        from: i,
        to: i + 1,
        hue: pal.hues[hueSlotOfNode(pathNodes[i])],
        speed: 0.34,
        phase: (i * 0.25) % 1
      });
    }
  }

  return {
    kind: "path",
    hasCloud: false,
    realCount: count,
    totalPoints: count,
    visibleReal: pathNodes,
    realToScene,
    parentReal: Int32Array.from(pathNodes),
    targetPos,
    colors,
    sizes,
    strokes,
    beaconSceneIndices: Array.from({ length: count }, (_, i) => i),
    links: new Float32Array(linkPairs),
    linkWidths: new Float32Array(linkWidths),
    linkOrigEdges: [],
    pulseEdges,
    labelOrder: Array.from({ length: count }, (_, i) => i),
    arrows: true
  };
}

function buildSuperScene(pal) {
  const count = communities.length;
  const targetPos = new Float32Array(count * 2);
  const colors = new Float32Array(count * 4);
  const sizes = new Float32Array(count);
  const strokes = new Float32Array(count);
  let maxMembers = 1, maxCut = 1e-6;
  for (const c of communities) if (c.count > maxMembers) maxMembers = c.count;
  for (const se of superEdges) if (se.weight > maxCut) maxCut = se.weight;

  // Normalize community centroid display span so super-nodes fill ~65% of the viewport cleanly
  let cx0 = Infinity, cx1 = -Infinity, cy0 = Infinity, cy1 = -Infinity;
  for (const c of communities) {
    if (c.cx < cx0) cx0 = c.cx;
    if (c.cx > cx1) cx1 = c.cx;
    if (c.cy < cy0) cy0 = c.cy;
    if (c.cy > cy1) cy1 = c.cy;
  }
  const cmx = (cx0 + cx1) * 0.5, cmy = (cy0 + cy1) * 0.5;
  const csp = Math.max(cx1 - cx0, cy1 - cy0, 0.25) * 0.5;
  const superScale = 1220 / csp;

  communities.forEach((c, idx) => {
    targetPos[idx * 2] = HALF_SPACE + (c.cx - cmx) * superScale;
    targetPos[idx * 2 + 1] = HALF_SPACE + (c.cy - cmy) * superScale;
    const rgba = pal.rgbas[idx % PALETTE_SIZE];
    colors[idx * 4] = rgba[0];
    colors[idx * 4 + 1] = rgba[1];
    colors[idx * 4 + 2] = rgba[2];
    colors[idx * 4 + 3] = 0.96;
    sizes[idx] = (14 + 26 * Math.sqrt(c.count / maxMembers)) * state.sizeScale;
    strokes[idx] = 2.8;
  });

  const linkPairs = [];
  const linkWidths = [];
  const pulseEdges = [];
  superEdges.forEach((se, idx) => {
    const ia = commIndexById.get(se.src);
    const ib = commIndexById.get(se.dst);
    if (ia === undefined || ib === undefined || ia === ib) return;
    const ratio = Math.sqrt(se.weight / maxCut);
    linkPairs.push(ia, ib);
    linkWidths.push(1.2 + 5.0 * ratio);
    if (idx < 60) {
      pulseEdges.push({
        from: ia,
        to: ib,
        hue: pal.hues[ia % PALETTE_SIZE],
        speed: 0.18 + ratio * 0.2,
        phase: (idx * 0.618) % 1
      });
    }
  });

  return {
    kind: "super",
    hasCloud: false,
    realCount: count,
    totalPoints: count,
    visibleReal: communities.map((_, i) => i),
    realToScene: new Int32Array(0),
    parentReal: Int32Array.from({ length: count }, (_, i) => i),
    targetPos,
    colors,
    sizes,
    strokes,
    beaconSceneIndices: Array.from({ length: count }, (_, i) => i),
    links: new Float32Array(linkPairs),
    linkWidths: new Float32Array(linkWidths),
    linkOrigEdges: [],
    pulseEdges,
    labelOrder: Array.from({ length: count }, (_, i) => i),
    arrows: false
  };
}

function updateStatsReceipt() {
  const receiptEl = document.getElementById("stats-receipt");
  const ctxPill = document.getElementById("context-pill");
  const ctxText = document.getElementById("context-pill-text");
  const densityGroup = document.getElementById("density-group");

  densityGroup.style.display = state.tab === "overview" ? "inline-flex" : "none";

  if (state.tab === "ego" && currentScene) {
    ctxPill.classList.add("is-open");
    ctxText.textContent = `局部邻域 · ${labelOfNode(state.egoCenter)}（${state.egoHops} 跳，${Math.max(0, currentScene.realCount - 1)} 个邻接点）`;
    receiptEl.textContent = `${currentScene.realCount} 可见节点 · ${currentScene.links.length / 2} 条邻域边`;
    return;
  }
  if (state.tab === "path" && currentScene) {
    ctxPill.classList.add("is-open");
    ctxText.textContent = state.activePath
      ? `路径探索 · ${labelOfNode(state.pathStart)} → ${labelOfNode(state.pathEnd)}（${state.activePath.nodes.length - 1} 跳）`
      : `路径探索 · 未找到连通路径`;
    receiptEl.textContent = state.activePath
      ? `最短路径 ${state.activePath.nodes.length} 节点 · 累计代价 ${state.activePath.totalCost.toFixed(3)}`
      : `两点间不可达`;
    return;
  }
  if (state.tab === "super") {
    ctxPill.classList.add("is-open");
    ctxText.textContent = `社区超图 · ${communities.length} 个社区团簇，点击任意团簇下钻`;
    receiptEl.textContent = `${communities.length} 个社区 · ${superEdges.length} 条跨社区耦合边`;
    return;
  }

  ctxPill.classList.remove("is-open");
  const dirLabel = DATA.meta.directed ? "有向图" : "无向图";
  const commPart = hasCommunities ? ` · ${communities.length} 个社区` : "";
  if (state.density === "nebula" && currentScene && currentScene.totalPoints > N) {
    receiptEl.textContent = `${DATA.meta.total_nodes.toLocaleString()} 节点 · ${DATA.meta.total_edges.toLocaleString()} 边${commPart} · ${currentScene.totalPoints.toLocaleString()} 活跃粒子`;
  } else if (state.density === "backbone" && currentScene) {
    receiptEl.textContent = `核心骨架 ${currentScene.realCount.toLocaleString()} / ${DATA.meta.total_nodes.toLocaleString()} 节点 · ${(currentScene.links.length / 2).toLocaleString()} 边`;
  } else {
    receiptEl.textContent = `${DATA.meta.total_nodes.toLocaleString()} 节点 · ${DATA.meta.total_edges.toLocaleString()} 边 · ${dirLabel}${commPart}`;
  }
}
