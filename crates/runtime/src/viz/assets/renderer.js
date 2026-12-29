// HiDPI Canvas2D painter: sub-view guide splines + breathing beacon halos + Bezier comet pulses + halo typography
function paintCanvasOverlay(now) {
  if (!currentScene) return;
  const width = stageEl.clientWidth;
  const height = stageEl.clientHeight;
  if (width <= 0 || height <= 0) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (labelCanvas.width !== Math.round(width * dpr) || labelCanvas.height !== Math.round(height * dpr)) {
    labelCanvas.width = Math.round(width * dpr);
    labelCanvas.height = Math.round(height * dpr);
  }
  labelCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  labelCtx.clearRect(0, 0, width, height);

  const pal = readThemePalette();
  const tracked = graph && graph.isReady ? graph.getTrackedPointPositionsMap({ nonBlocking: true }) : null;

  const worldToScreen = (wx, wy) => {
    if (graph && graph.isReady) return graph.spaceToScreenPosition([wx, wy]);
    const s = Math.min(width, height) / SPACE_SIZE * 0.96;
    return [width * 0.5 + (wx - HALF_SPACE) * s, height * 0.5 + (wy - HALF_SPACE) * s];
  };

  const screenPosOf = (sceneIdx) => {
    if (graph && graph.isReady) {
      const trackedPt = tracked ? tracked.get(sceneIdx) : undefined;
      if (trackedPt) return graph.spaceToScreenPosition(trackedPt);
      if (sceneIdx === state.hoveredPoint && hoveredWorldPos) {
        return graph.spaceToScreenPosition(hoveredWorldPos);
      }
      if (sceneIdx * 2 + 1 < currentScene.targetPos.length) {
        return graph.spaceToScreenPosition([
          currentScene.targetPos[sceneIdx * 2],
          currentScene.targetPos[sceneIdx * 2 + 1]
        ]);
      }
      return null;
    }
    return worldToScreen(currentScene.targetPos[sceneIdx * 2], currentScene.targetPos[sceneIdx * 2 + 1]);
  };

  // 1. Sub-view structural guides: concentric orbit rings in Ego mode & high-contrast Bezier corridor in Path mode
  if (currentScene.kind === "ego" && currentScene.realCount > 0 && currentScene.egoRings) {
    const cPt = screenPosOf(0);
    if (cPt) {
      labelCtx.save();
      labelCtx.setLineDash([4, 6]);
      labelCtx.strokeStyle = pal.isDark ? "rgba(148, 163, 184, 0.22)" : "rgba(15, 23, 42, 0.13)";
      labelCtx.lineWidth = 1.2;
      for (const rWorld of currentScene.egoRings) {
        const edgePt = worldToScreen(HALF_SPACE + rWorld, HALF_SPACE);
        const rPx = Math.abs(edgePt[0] - cPt[0]);
        if (rPx > 18) {
          labelCtx.beginPath();
          labelCtx.arc(cPt[0], cPt[1], rPx, 0, Math.PI * 2);
          labelCtx.stroke();
        }
      }
      labelCtx.setLineDash([]);
      labelCtx.beginPath();
      labelCtx.arc(cPt[0], cPt[1], currentScene.sizes[0] + 5, 0, Math.PI * 2);
      labelCtx.strokeStyle = pal.hues[hueSlotOfNode(currentScene.visibleReal[0])];
      labelCtx.lineWidth = 5;
      labelCtx.globalAlpha = 0.28;
      labelCtx.stroke();
      labelCtx.restore();
    }
  } else if (currentScene.kind === "path" && state.activePath && currentScene.realCount > 1) {
    labelCtx.save();
    for (let i = 0; i + 1 < currentScene.realCount; i++) {
      const p1 = screenPosOf(i);
      const p2 = screenPosOf(i + 1);
      if (!p1 || !p2) continue;
      const [x1, y1] = p1, [x2, y2] = p2;
      const dx = x2 - x1, dy = y2 - y1;
      const mx = (x1 + x2) * 0.5 - dy * 0.16;
      const my = (y1 + y2) * 0.5 + dx * 0.16;
      const grad = labelCtx.createLinearGradient(x1, y1, x2, y2);
      grad.addColorStop(0, pal.hues[hueSlotOfNode(currentScene.visibleReal[i])]);
      grad.addColorStop(1, pal.hues[hueSlotOfNode(currentScene.visibleReal[i + 1])]);
      labelCtx.strokeStyle = grad;
      labelCtx.lineWidth = 3.2;
      labelCtx.globalAlpha = pal.isDark ? 0.90 : 0.82;
      labelCtx.beginPath();
      labelCtx.moveTo(x1, y1);
      labelCtx.quadraticCurveTo(mx, my, x2, y2);
      labelCtx.stroke();
    }
    labelCtx.restore();
  }

  // 2. Breathing star-core radial glows & flowing Bezier comet pulses
  const glowBeacons = currentScene.beaconSceneIndices.slice(0, 42);
  labelCtx.save();
  if (pal.isDark) labelCtx.globalCompositeOperation = "lighter";

  for (const sIdx of glowBeacons) {
    const orig = currentScene.parentReal[sIdx];
    if (state.tab === "overview" && hasCommunities && state.focusedComm !== null && nodeComm[orig] !== state.focusedComm) {
      continue;
    }
    if (state.tab === "overview" && state.selectedNode >= 0 && orig !== state.selectedNode) {
      continue;
    }
    const pt = screenPosOf(sIdx);
    if (!pt) continue;
    const [bx, by] = pt;
    if (bx < -50 || bx > width + 50 || by < -50 || by > height + 50) continue;
    const pulse = state.motion ? 1 + 0.20 * Math.sin(now * 0.0022 + sIdx * 0.9) : 1;
    const r = (currentScene.sizes[sIdx] * 2.3 + 6) * pulse;
    const hueSlot = currentScene.kind === "super" ? (sIdx % PALETTE_SIZE) : hueSlotOfNode(orig);
    const hue = pal.hues[hueSlot];
    const grad = labelCtx.createRadialGradient(bx, by, 0, bx, by, r);
    grad.addColorStop(0, hue);
    grad.addColorStop(1, "rgba(0,0,0,0)");
    labelCtx.globalAlpha = pal.isDark ? 0.22 : 0.11;
    labelCtx.fillStyle = grad;
    labelCtx.beginPath();
    labelCtx.arc(bx, by, r, 0, Math.PI * 2);
    labelCtx.fill();
  }

  if (state.motion && currentScene.pulseEdges.length > 0) {
    const sec = now * 0.001;
    const curveFactor = currentScene.kind === "ego" || currentScene.kind === "path" ? 0.16 : 0.12;
    for (const edge of currentScene.pulseEdges) {
      if (state.tab === "overview" && hasCommunities && state.focusedComm !== null) {
        const ou = currentScene.parentReal[edge.from];
        const ov = currentScene.parentReal[edge.to];
        if (nodeComm[ou] !== state.focusedComm && nodeComm[ov] !== state.focusedComm) continue;
      }
      if (state.tab === "overview" && state.selectedNode >= 0) {
        const ou = currentScene.parentReal[edge.from];
        const ov = currentScene.parentReal[edge.to];
        if (ou !== state.selectedNode && ov !== state.selectedNode) continue;
      }
      const p1 = screenPosOf(edge.from);
      const p2 = screenPosOf(edge.to);
      if (!p1 || !p2) continue;
      const [x1, y1] = p1;
      const [x2, y2] = p2;
      if ((x1 < -60 && x2 < -60) || (x1 > width + 60 && x2 > width + 60) || (y1 < -60 && y2 < -60) || (y1 > height + 60 && y2 > height + 60)) {
        continue;
      }
      const dx = x2 - x1, dy = y2 - y1;
      if (Math.hypot(dx, dy) < 18) continue;

      const mx = (x1 + x2) * 0.5 - dy * curveFactor;
      const my = (y1 + y2) * 0.5 + dx * curveFactor;
      const t = (sec * edge.speed + edge.phase) % 1;
      const inv = 1 - t;
      const cx = inv * inv * x1 + 2 * inv * t * mx + t * t * x2;
      const cy = inv * inv * y1 + 2 * inv * t * my + t * t * y2;

      labelCtx.globalAlpha = pal.isDark ? 0.36 : 0.24;
      labelCtx.fillStyle = edge.hue;
      labelCtx.beginPath();
      labelCtx.arc(cx, cy, 4.2, 0, Math.PI * 2);
      labelCtx.fill();

      labelCtx.globalAlpha = pal.isDark ? 0.92 : 0.80;
      labelCtx.fillStyle = pal.isDark ? "#ffffff" : edge.hue;
      labelCtx.beginPath();
      labelCtx.arc(cx, cy, 1.7, 0, Math.PI * 2);
      labelCtx.fill();
    }
  }
  labelCtx.restore();

  // 3. Collision-free background-haloed typography (CareerAtlas signature look)
  const fontFamily = getComputedStyle(document.body).fontFamily;
  labelCtx.textAlign = "center";
  labelCtx.lineJoin = "round";
  labelCtx.lineCap = "round";
  labelCtx.miterLimit = 2;

  const rightSafe = state.drawerMode !== "closed" && width > 860 ? width - 354 : width - 16;
  const limit = currentScene.kind === "overview"
    ? state.labelLimit
    : Math.min(currentScene.realCount, 48);
  const hovScene = state.hoveredPoint >= 0 && state.hoveredPoint < currentScene.realCount ? state.hoveredPoint : -1;
  const selScene = state.selectedNode >= 0 && currentScene.realToScene.length > state.selectedNode
    ? currentScene.realToScene[state.selectedNode]
    : -1;

  const orderedCandidates = [];
  if (hovScene >= 0) orderedCandidates.push(hovScene);
  if (selScene >= 0 && selScene !== hovScene) orderedCandidates.push(selScene);
  for (const sIdx of currentScene.labelOrder) {
    if (sIdx !== hovScene && sIdx !== selScene) orderedCandidates.push(sIdx);
  }

  const occupied = [];
  for (const sIdx of orderedCandidates) {
    if (occupied.length >= limit && sIdx !== hovScene && sIdx !== selScene) break;
    const orig = currentScene.parentReal[sIdx];
    const isPriority = sIdx === hovScene || sIdx === selScene || (currentScene.kind === "ego" && sIdx === 0);
    if (!isPriority && state.tab === "overview" && hasCommunities && state.focusedComm !== null && nodeComm[orig] !== state.focusedComm) {
      continue;
    }

    const pt = screenPosOf(sIdx);
    if (!pt) continue;
    const [sx, sy] = pt;
    if (sx < 18 || sx > rightSafe || sy < 44 || sy > height - 62) continue;

    const caption = currentScene.kind === "super"
      ? (communities[sIdx].top_hub
          ? `C${communities[sIdx].id} · ${communities[sIdx].top_hub} (${formatCompact(communities[sIdx].count)})`
          : `社区 C${communities[sIdx].id} (${formatCompact(communities[sIdx].count)})`)
      : labelOfNode(orig);

    labelCtx.font = `${isPriority ? "600 13.5px" : "600 12px"} ${fontFamily}`;
    const textW = Math.min(labelCtx.measureText(caption).width, 220);
    const half = textW * 0.5;
    const cx = Math.min(rightSafe - half, Math.max(half + 12, sx));
    const rad = currentScene.sizes[sIdx];
    const aboveY = sy - rad - 8;
    const belowY = sy + rad + 15;
    const candidateYs = aboveY < 48 ? [belowY] : [aboveY, belowY];

    let chosenY = null;
    for (const cy of candidateYs) {
      if (isPriority) {
        chosenY = cy;
        break;
      }
      if (cy < 46 || cy > height - 60) continue;
      let hit = false;
      for (const box of occupied) {
        if (Math.abs(box.y - cy) < 28 && cx + half + 13 > box.l && cx - half - 13 < box.r) {
          hit = true;
          break;
        }
      }
      if (!hit) {
        chosenY = cy;
        break;
      }
    }
    if (chosenY === null) continue;

    occupied.push({ l: cx - half, r: cx + half, y: chosenY });
    labelCtx.lineWidth = pal.isDark ? 5.0 : 5.4;
    labelCtx.strokeStyle = pal.isDark ? "rgba(5, 9, 22, 0.94)" : "rgba(255, 255, 255, 0.96)";
    labelCtx.fillStyle = isPriority
      ? (pal.isDark ? "#ffffff" : pal.hues[currentScene.kind === "super" ? (sIdx % PALETTE_SIZE) : hueSlotOfNode(orig)])
      : pal.ink;
    labelCtx.strokeText(caption, cx, chosenY, 220);
    labelCtx.fillText(caption, cx, chosenY, 220);
  }

  // 4. Hovered ambient micro-star tooltip caption
  if (state.hoveredPoint >= currentScene.realCount && state.hoveredPoint < currentScene.totalPoints) {
    const pt = screenPosOf(state.hoveredPoint);
    if (pt) {
      const parentOrig = currentScene.parentReal[state.hoveredPoint];
      const tag = `${labelOfNode(parentOrig)} · 星云邻域`;
      labelCtx.font = `600 12px ${fontFamily}`;
      const half = Math.min(labelCtx.measureText(tag).width, 220) * 0.5;
      const cx = Math.min(rightSafe - half, Math.max(half + 12, pt[0]));
      const cy = pt[1] > 54 ? pt[1] - 10 : pt[1] + 18;
      labelCtx.lineWidth = 5.2;
      labelCtx.strokeStyle = pal.isDark ? "rgba(5, 9, 22, 0.94)" : "rgba(255, 255, 255, 0.96)";
      labelCtx.fillStyle = pal.hues[hueSlotOfNode(parentOrig)];
      labelCtx.strokeText(tag, cx, cy, 220);
      labelCtx.fillText(tag, cx, cy, 220);
    }
  }
}

function scheduleOverlayRefresh() {
  if (rafId) return;
  rafId = requestAnimationFrame((now) => {
    rafId = 0;
    if (window.__tgDrawFallback) window.__tgDrawFallback();
    paintCanvasOverlay(now);
    if (state.motion && !document.hidden) {
      scheduleOverlayRefresh();
    }
  });
}

function applySceneHighlight() {
  if (!graph || !graph.isReady || !currentScene) {
    scheduleOverlayRefresh();
    return;
  }

  if (currentScene.kind === "super") {
    const hov = state.hoveredPoint >= 0 && state.hoveredPoint < currentScene.realCount ? state.hoveredPoint : undefined;
    if (hov !== undefined) {
      graph.setConfigPartial({
        focusedPointIndex: hov,
        highlightedPointIndices: [hov, ...graph.getNeighboringPointIndices(hov)],
        highlightedLinkIndices: graph.getConnectedLinkIndices(hov)
      });
    } else {
      graph.setConfigPartial({
        focusedPointIndex: undefined,
        highlightedPointIndices: undefined,
        highlightedLinkIndices: undefined
      });
    }
    scheduleOverlayRefresh();
    return;
  }

  const activeOrig = state.selectedNode >= 0
    ? state.selectedNode
    : (state.hoveredPoint >= 0 && state.hoveredPoint < currentScene.totalPoints
        ? currentScene.parentReal[state.hoveredPoint]
        : -1);

  if (activeOrig >= 0 && currentScene.kind === "overview") {
    const activeScene = currentScene.realToScene[activeOrig];
    if (activeScene >= 0) {
      const hiPts = [activeScene];
      const a = adjOffsets[activeOrig], b = adjOffsets[activeOrig + 1];
      for (let p = a; p < b; p++) {
        if (adjWts[p] < state.minWeight) continue;
        const nb = adjNbrs[p];
        const sNb = currentScene.realToScene[nb];
        if (sNb >= 0) hiPts.push(sNb);
      }
      if (currentScene.hasCloud) {
        for (let pt = currentScene.realCount; pt < currentScene.totalPoints; pt++) {
          if (currentScene.parentReal[pt] === activeOrig) hiPts.push(pt);
        }
      }
      const connLinks = graph.getConnectedLinkIndices(activeScene);
      graph.setConfigPartial({
        focusedPointIndex: activeScene,
        highlightedPointIndices: hiPts,
        highlightedLinkIndices: connLinks
      });
      scheduleOverlayRefresh();
      return;
    }
  }

  if (currentScene.kind === "overview" && hasCommunities && state.focusedComm !== null) {
    const hiPts = [];
    const realInComm = new Set();
    for (let s = 0; s < currentScene.realCount; s++) {
      const orig = currentScene.visibleReal[s];
      if (nodeComm[orig] === state.focusedComm) {
        hiPts.push(s);
        realInComm.add(s);
      }
    }
    for (let pt = currentScene.realCount; pt < currentScene.totalPoints; pt++) {
      if (nodeComm[currentScene.parentReal[pt]] === state.focusedComm) {
        hiPts.push(pt);
      }
    }
    const hiLinks = [];
    const linksArr = currentScene.links;
    for (let l = 0; l * 2 + 1 < linksArr.length; l++) {
      if (realInComm.has(linksArr[l * 2]) && realInComm.has(linksArr[l * 2 + 1])) {
        hiLinks.push(l);
      }
    }
    graph.setConfigPartial({
      focusedPointIndex: undefined,
      highlightedPointIndices: hiPts.length ? hiPts : undefined,
      highlightedLinkIndices: hiLinks.length ? hiLinks : undefined
    });
    scheduleOverlayRefresh();
    return;
  }

  graph.setConfigPartial({
    focusedPointIndex: undefined,
    highlightedPointIndices: undefined,
    highlightedLinkIndices: undefined
  });
  scheduleOverlayRefresh();
}

function fitActiveScene(duration) {
  if (!graph || !graph.isReady || !currentScene) return;
  if (currentScene.totalPoints <= 1) {
    graph.fitView(duration, 0.25, state.motion);
    return;
  }
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  const boundCount = currentScene.realCount > 0 ? currentScene.realCount : currentScene.totalPoints;
  for (let i = 0; i < boundCount; i++) {
    const x = currentScene.targetPos[i * 2];
    const y = currentScene.targetPos[i * 2 + 1];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const pad = currentScene.hasCloud ? 320 : 240;
  let rightMaxX = maxX + pad;
  if (state.drawerMode !== "closed" && !currentScene.hasCloud && stageEl.clientWidth > 860) {
    const availW = Math.max(360, stageEl.clientWidth - 352);
    const boxW = (maxX + pad) - (minX - pad);
    rightMaxX += boxW * (352 / availW);
  }
  graph.fitViewByPointPositions([minX - pad, minY - pad, rightMaxX, maxY + pad], duration, 0.08, state.motion);
}

async function mountActiveScene(animateBloom = false) {
  const pal = readThemePalette();
  if (state.tab === "ego") currentScene = buildEgoScene(pal);
  else if (state.tab === "path") currentScene = buildPathScene(pal);
  else if (state.tab === "super" && hasCommunities) currentScene = buildSuperScene(pal);
  else currentScene = buildOverviewScene(pal);

  renderCommBar();
  updateStatsReceipt();

  if (N === 0) {
    document.getElementById("stats-receipt").textContent = "空图（0 节点）";
    return;
  }

  if (!GraphClass) {
    installOfflineFallback();
    scheduleOverlayRefresh();
    return;
  }

  // Upgrade cleanly from instant Canvas2D first-paint preview to WebGL2 stage without display-toggling cosmoContainer
  const fb = document.getElementById("fallback-canvas");
  if (fb.style.display === "block") {
    fb.style.display = "none";
    window.__tgDrawFallback = null;
  }

  if (graph) {
    clearInterval(heartbeatTimer);
    graph.destroy();
    graph = null;
    cosmoContainer.replaceChildren();
  }

  const sc = currentScene;
  const isDetail = sc.kind === "ego" || sc.kind === "path" || sc.kind === "super";
  const linkAlpha = sc.kind === "path"
    ? 0.85
    : (isDetail ? Math.max(0.56, state.edgeAlpha) : (sc.hasCloud ? Math.min(state.edgeAlpha, pal.isDark ? 0.12 : 0.06) : state.edgeAlpha));

  graph = new GraphClass(cosmoContainer, {
    spaceSize: SPACE_SIZE,
    backgroundColor: pal.sky,
    rescalePositions: false,
    transitionDuration: 0,
    enableDrag: !sc.hasCloud,
    enableRightClickRepulsion: true,
    simulationRepulsionFromMouse: 3.2,
    scalePointsOnZoom: false,
    scaleLinksOnZoom: false,
    pointOcclusionCulling: !sc.hasCloud,
    pointGreyoutOpacity: sc.hasCloud ? 0.08 : 0.16,
    linkGreyoutOpacity: 0.04,
    renderHoveredPointRing: true,
    hoveredPointCursor: "pointer",
    hoveredPointRingColor: pal.ink,
    focusedPointRingColor: pal.ink,
    pointDefaultStrokeWidth: 0,
    pointDefaultStrokeColor: pal.ring,
    linkColorInterpolateFromEndpoints: true,
    linkOpacity: linkAlpha,
    linkDefaultArrows: sc.arrows,
    curvedLinks: true,
    curvedLinkWeight: isDetail ? 0.16 : 0.12,
    simulationAttractor: sc.hasCloud ? 0.24 : 0.18,
    simulationGravity: sc.hasCloud ? 0 : (isDetail ? 0.02 : 0.02),
    simulationRepulsion: sc.hasCloud ? 0.26 : (sc.kind === "ego" ? 1.4 : 1.1),
    simulationRepulsionSamples: sc.hasCloud ? 4 : undefined,
    simulationRepulsionQuality: sc.hasCloud ? "fast" : "auto",
    simulationLinkDistance: sc.kind === "ego" ? 140 : 34,
    simulationLinkSpring: sc.hasCloud ? 0 : (sc.kind === "ego" ? 0.16 : 0.20),
    simulationFriction: 0.87,
    simulationDecay: sc.hasCloud ? 75000 : 14000,
    simulationCollision: sc.hasCloud ? 0 : 0.65,
    enableSimulation: state.motion && sc.kind === "overview",
    fitViewOnInit: false,
    randomSeed: 42,
    onSimulationTick: (alpha, hovIdx, hovPos) => {
      currentAlpha = alpha;
      if (hovIdx !== undefined && hovPos) hoveredWorldPos = hovPos;
      scheduleOverlayRefresh();
    },
    onSimulationEnd: () => {
      currentAlpha = 0;
      scheduleOverlayRefresh();
    },
    onZoom: () => scheduleOverlayRefresh(),
    onDrag: () => scheduleOverlayRefresh(),
    onPointMouseOver: (index, pos) => {
      state.hoveredPoint = index;
      hoveredWorldPos = pos || null;
      applySceneHighlight();
    },
    onPointMouseOut: () => {
      state.hoveredPoint = -1;
      hoveredWorldPos = null;
      applySceneHighlight();
    },
    onPointClick: (index) => {
      if (sc.kind === "super") {
        const comm = communities[index];
        if (comm) {
          state.focusedComm = comm.id;
          switchTab("overview");
        }
        return;
      }
      const orig = sc.parentReal[index];
      if (orig !== undefined && orig >= 0) {
        selectNode(orig, sc.kind === "ego" && index !== 0);
      }
    },
    onBackgroundClick: () => {
      if (state.selectedNode >= 0) {
        state.selectedNode = -1;
        applySceneHighlight();
        if (state.drawerMode === "node") closeDrawer();
      }
    }
  });

  await graph.ready;

  if (sc.hasCloud && animateBloom && state.motion) {
    // Protostellar vortex bloom: particles unfurl smoothly into the galaxy field
    const spawn = new Float32Array(sc.totalPoints * 2);
    spawn.set(sc.targetPos.subarray(0, sc.realCount * 2), 0);
    const cosA = Math.cos(-0.46), sinA = Math.sin(-0.46);
    for (let i = sc.realCount; i < sc.totalPoints; i++) {
      const dx = (sc.targetPos[i * 2] - HALF_SPACE) * 0.56;
      const dy = (sc.targetPos[i * 2 + 1] - HALF_SPACE) * 0.56;
      spawn[i * 2] = HALF_SPACE + dx * cosA - dy * sinA;
      spawn[i * 2 + 1] = HALF_SPACE + dx * sinA + dy * cosA;
    }
    graph.setPointPositions(spawn, true);
  } else {
    graph.setPointPositions(sc.targetPos, true);
  }

  if (sc.hasCloud) {
    graph.setPointAttractors(sc.targetPos);
    const strengths = new Float32Array(sc.totalPoints);
    strengths.fill(1.0, 0, sc.realCount);
    for (let i = sc.realCount; i < sc.totalPoints; i++) {
      const tier = ambientTier[i - sc.realCount];
      strengths[i] = tier <= 1 ? 1.24 : (tier === 2 ? 0.96 : 0.76);
    }
    graph.setPointAttractorStrength(strengths);
    graph.setPinnedPoints(sc.beaconSceneIndices);
    graph.setPointRenderOrder(sc.beaconSceneIndices);
  } else if (sc.kind === "ego" && sc.realCount > 0) {
    graph.setPinnedPoints([0]);
  } else if (sc.kind === "overview") {
    graph.setPointAttractors(sc.targetPos);
    const strengths = new Float32Array(sc.totalPoints);
    strengths.fill(0.45);
    graph.setPointAttractorStrength(strengths);
  }

  graph.setPointStrokeWidths(sc.strokes);
  graph.setPointColors(sc.colors);
  graph.setPointSizes(sc.sizes);
  graph.setLinks(sc.links);
  graph.setLinkWidths(sc.linkWidths);

  const trackList = sc.labelOrder.slice(0, Math.min(sc.labelOrder.length, 96));
  graph.trackPointPositionsByIndices(trackList);
  graph.render(state.motion && sc.kind === "overview" ? (sc.hasCloud ? 0.72 : 0.24) : 0, 0);
  fitActiveScene(0);
  applySceneHighlight();

  heartbeatTimer = window.setInterval(() => {
    if (!graph || !graph.isReady || !state.motion || document.hidden) return;
    if (sc.hasCloud && currentAlpha < 0.08) {
      graph.start(0.072);
    }
  }, 1600);
}

// Instant first-paint & offline / non-WebGL2 Canvas2D renderer with ringed beacons & translucent nebula cloud
function installOfflineFallback() {
  const fb = document.getElementById("fallback-canvas");
  fb.style.display = "block";
  const ctx = fb.getContext("2d");
  window.__tgDrawFallback = () => {
    if (!currentScene) return;
    const pal = readThemePalette();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = stageEl.clientWidth, h = stageEl.clientHeight;
    if (w <= 0 || h <= 0) return;
    if (fb.width !== Math.round(w * dpr) || fb.height !== Math.round(h * dpr)) {
      fb.width = Math.round(w * dpr);
      fb.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = pal.sky;
    ctx.fillRect(0, 0, w, h);

    const sc = currentScene;
    const scale = Math.min(w, h) / SPACE_SIZE * 0.96;
    const proj = (idx) => [
      w * 0.5 + (sc.targetPos[idx * 2] - HALF_SPACE) * scale,
      h * 0.5 + (sc.targetPos[idx * 2 + 1] - HALF_SPACE) * scale
    ];

    const step = sc.totalPoints - sc.realCount > 45000 ? 2 : 1;
    for (let i = sc.realCount; i < sc.totalPoints; i += step) {
      const [px, py] = proj(i);
      const r = Math.max(0.85, sc.sizes[i] * 0.58);
      const c0 = Math.round(sc.colors[i * 4] * 255);
      const c1 = Math.round(sc.colors[i * 4 + 1] * 255);
      const c2 = Math.round(sc.colors[i * 4 + 2] * 255);
      ctx.fillStyle = `rgba(${c0},${c1},${c2},${sc.colors[i * 4 + 3].toFixed(2)})`;
      ctx.fillRect(px - r, py - r, r * 2, r * 2);
    }

    if (!sc.hasCloud) {
      ctx.lineWidth = 0.8;
      for (let l = 0; l * 2 + 1 < sc.links.length; l++) {
        const u = sc.links[l * 2], v = sc.links[l * 2 + 1];
        const [x1, y1] = proj(u), [x2, y2] = proj(v);
        const dx = x2 - x1, dy = y2 - y1;
        ctx.strokeStyle = pal.hues[hueSlotOfNode(sc.parentReal[u])];
        ctx.globalAlpha = state.edgeAlpha;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.quadraticCurveTo((x1 + x2) * 0.5 - dy * 0.1, (y1 + y2) * 0.5 + dx * 0.1, x2, y2);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    for (let i = 0; i < sc.realCount; i++) {
      const [px, py] = proj(i);
      const r = Math.max(2.4, sc.sizes[i] * 0.62);
      const c0 = Math.round(sc.colors[i * 4] * 255);
      const c1 = Math.round(sc.colors[i * 4 + 1] * 255);
      const c2 = Math.round(sc.colors[i * 4 + 2] * 255);
      ctx.fillStyle = `rgb(${c0},${c1},${c2})`;
      ctx.beginPath();
      ctx.arc(px, py, r, 0, Math.PI * 2);
      ctx.fill();
      if (sc.strokes[i] > 0) {
        ctx.lineWidth = 1.8;
        ctx.strokeStyle = pal.ring;
        ctx.stroke();
      }
    }
  };
  window.__tgDrawFallback();
}
