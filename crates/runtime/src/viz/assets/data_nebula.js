const SPACE_SIZE = 4096;
const HALF_SPACE = 2048;
const COORD_SPAN = 1340;
const PALETTE_SIZE = 10;

const DATA = JSON.parse(document.getElementById("tg-graph-data").textContent);
const N = DATA.nodes.x.length;
const E = DATA.edges.src.length;
const nodeX = DATA.nodes.x;
const nodeY = DATA.nodes.y;
const nodeDeg = DATA.nodes.degree;
const nodeOrigId = DATA.nodes.orig_id;
const nodeNames = DATA.nodes.names || null;
const nodeProps = DATA.nodes.props || null;
const hasCoords = Boolean(DATA.meta.has_coords);
const hasCommunities = Boolean(
  DATA.meta.has_communities && Array.isArray(DATA.nodes.comm) && DATA.communities.length > 0
);
const hasScores = Boolean(DATA.meta.has_scores && Array.isArray(DATA.nodes.score));
const nodeComm = hasCommunities ? DATA.nodes.comm : null;
const nodeScore = hasScores ? DATA.nodes.score : null;
const edgeSrc = DATA.edges.src;
const edgeDst = DATA.edges.dst;
const edgeW = DATA.edges.weight;
const communities = hasCommunities ? DATA.communities : [];
const superEdges = hasCommunities ? DATA.super_edges : [];

function formatCompact(num) {
  if (num < 10000) return num.toLocaleString();
  return (num / 10000).toFixed(1).replace(/\.0$/, "") + "万";
}

function labelOfNode(i) {
  if (nodeNames && nodeNames[i]) return String(nodeNames[i]);
  return `#${nodeOrigId[i]}`;
}

function rankValue(i) {
  return hasScores ? nodeScore[i] : nodeDeg[i];
}

// Deterministic fast PRNG (Mulberry32) so nebula particle clouds stay stable across redraws
function createRng(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const commIndexById = new Map();
communities.forEach((c, idx) => commIndexById.set(c.id, idx));

function hueSlotOfNode(i) {
  if (hasCommunities) {
    const cid = nodeComm[i];
    const slot = commIndexById.has(cid) ? commIndexById.get(cid) : (cid >>> 0);
    return slot % PALETTE_SIZE;
  }
  const s = labelOfNode(i);
  let h = 2166136261 >>> 0;
  for (let k = 0; k < s.length; k++) {
    h ^= s.charCodeAt(k);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h % PALETTE_SIZE;
}

function readThemePalette() {
  const style = getComputedStyle(document.body);
  const sky = style.getPropertyValue("--atlas-sky").trim() || "#050916";
  const ink = style.getPropertyValue("--atlas-ink").trim() || "#f1f5f9";
  const ring = style.getPropertyValue("--atlas-ring").trim() || "#ffffff";
  const isDark = document.body.getAttribute("data-theme") === "dark";
  const hues = Array.from({ length: PALETTE_SIZE }, (_, idx) =>
    style.getPropertyValue(`--atlas-hue${idx}`).trim() || "#38bdf8"
  );
  const swatch = document.createElement("canvas").getContext("2d");
  const rgbas = hues.map((h) => {
    swatch.clearRect(0, 0, 1, 1);
    swatch.fillStyle = h;
    swatch.fillRect(0, 0, 1, 1);
    const d = swatch.getImageData(0, 0, 1, 1).data;
    return [d[0] / 255, d[1] / 255, d[2] / 255, 1];
  });
  return { sky, ink, ring, isDark, hues, rgbas };
}

// Build CSR symmetric adjacency table for O(d) 1-hop ego, nebula filament synthesis & shortest-path exploration
const adjOffsets = new Uint32Array(N + 1);
const degCount = new Uint32Array(N);
for (let e = 0; e < E; e++) {
  const u = edgeSrc[e], v = edgeDst[e];
  if (u < N && v < N) {
    degCount[u]++;
    if (u !== v) degCount[v]++;
  }
}
for (let i = 0; i < N; i++) adjOffsets[i + 1] = adjOffsets[i] + degCount[i];
const adjNbrs = new Uint32Array(adjOffsets[N]);
const adjWts = new Float32Array(adjOffsets[N]);
const adjEdgeIdx = new Uint32Array(adjOffsets[N]);
const cursor = new Uint32Array(adjOffsets.subarray(0, N));
for (let e = 0; e < E; e++) {
  const u = edgeSrc[e], v = edgeDst[e], w = edgeW[e];
  if (u >= N || v >= N) continue;
  const pu = cursor[u]++;
  adjNbrs[pu] = v;
  adjWts[pu] = w;
  adjEdgeIdx[pu] = e;
  if (u !== v) {
    const pv = cursor[v]++;
    adjNbrs[pv] = u;
    adjWts[pv] = w;
    adjEdgeIdx[pv] = e;
  }
}

let maxRank = 1e-9, minEdgeW = Infinity, maxEdgeW = -Infinity;
for (let i = 0; i < N; i++) {
  const rv = rankValue(i);
  if (rv > maxRank) maxRank = rv;
}
for (let e = 0; e < E; e++) {
  if (edgeW[e] < minEdgeW) minEdgeW = edgeW[e];
  if (edgeW[e] > maxEdgeW) maxEdgeW = edgeW[e];
}
if (!Number.isFinite(minEdgeW)) {
  minEdgeW = 0;
  maxEdgeW = 1;
}
const edgeSpan = Math.max(maxEdgeW - minEdgeW, 1e-6);

// Base world positions in [0, 4096]
const baseWorldPos = new Float32Array(N * 2);
for (let i = 0; i < N; i++) {
  baseWorldPos[i * 2] = HALF_SPACE + nodeX[i] * COORD_SPAN;
  baseWorldPos[i * 2 + 1] = HALF_SPACE + nodeY[i] * COORD_SPAN;
}

function normalizeWorldPositions() {
  if (N <= 1) return;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let i = 0; i < N; i++) {
    const px = baseWorldPos[i * 2], py = baseWorldPos[i * 2 + 1];
    if (px < x0) x0 = px;
    if (px > x1) x1 = px;
    if (py < y0) y0 = py;
    if (py > y1) y1 = py;
  }
  const mx = (x0 + x1) * 0.5, my = (y0 + y1) * 0.5;
  const sp = Math.max(x1 - x0, y1 - y0, 1e-3) * 0.5;
  const sc = COORD_SPAN / sp;
  for (let i = 0; i < N; i++) {
    baseWorldPos[i * 2] = HALF_SPACE + (baseWorldPos[i * 2] - mx) * sc;
    baseWorldPos[i * 2 + 1] = HALF_SPACE + (baseWorldPos[i * 2 + 1] - my) * sc;
  }
}

// Fast 36-step client spring settle when caller omitted precomputed coordinates on small/medium graphs
if (!hasCoords && N > 2 && N <= 1400) {
  const delta = new Float32Array(N * 2);
  const sampleLinks = Math.min(E, 12000);
  for (let step = 0; step < 36; step++) {
    delta.fill(0);
    for (let e = 0; e < sampleLinks; e++) {
      const u = edgeSrc[e], v = edgeDst[e];
      if (u === v) continue;
      const wNorm = 0.35 + 0.65 * ((edgeW[e] - minEdgeW) / edgeSpan);
      const sameC = hasCommunities && nodeComm[u] === nodeComm[v] ? 1.14 : 0.86;
      const fx = (baseWorldPos[v * 2] - baseWorldPos[u * 2]) * 0.011 * wNorm * sameC;
      const fy = (baseWorldPos[v * 2 + 1] - baseWorldPos[u * 2 + 1]) * 0.011 * wNorm * sameC;
      delta[u * 2] += fx;
      delta[u * 2 + 1] += fy;
      delta[v * 2] -= fx;
      delta[v * 2 + 1] -= fy;
    }
    for (let i = 0; i < N; i++) {
      for (let s = 1; s <= 18; s++) {
        const j = (i + step * 31 + s * 97) % N;
        if (i === j) continue;
        const dx = baseWorldPos[i * 2] - baseWorldPos[j * 2];
        const dy = baseWorldPos[i * 2 + 1] - baseWorldPos[j * 2 + 1];
        const rep = 1400 / (dx * dx + dy * dy + 160);
        delta[i * 2] += dx * rep;
        delta[i * 2 + 1] += dy * rep;
      }
      delta[i * 2] += (HALF_SPACE - baseWorldPos[i * 2]) * 0.014;
      delta[i * 2 + 1] += (HALF_SPACE - baseWorldPos[i * 2 + 1]) * 0.014;
    }
    for (let k = 0; k < N * 2; k++) {
      baseWorldPos[k] += Math.max(-30, Math.min(30, delta[k]));
    }
  }
  normalizeWorldPositions();
}

// Minimum-separation anti-clumping pass so ringed hub markers (○) never overlap like soap bubbles
if (N > 2 && N <= 2200) {
  const minSep = Math.max(26, Math.min(92, 1180 / Math.sqrt(N)));
  const minSepSq = minSep * minSep;
  for (let pass = 0; pass < 14; pass++) {
    let moved = false;
    for (let i = 0; i < N; i++) {
      let xi = baseWorldPos[i * 2], yi = baseWorldPos[i * 2 + 1];
      for (let j = i + 1; j < N; j++) {
        let dx = xi - baseWorldPos[j * 2];
        let dy = yi - baseWorldPos[j * 2 + 1];
        const d2 = dx * dx + dy * dy;
        if (d2 < minSepSq) {
          moved = true;
          const d = Math.sqrt(d2) || 0.01;
          if (d < 0.05) {
            const ang = ((i * 73 + j * 137) % 360) * 0.0174533;
            dx = Math.cos(ang);
            dy = Math.sin(ang);
          } else {
            dx /= d;
            dy /= d;
          }
          const push = (minSep - d) * 0.44;
          xi += dx * push;
          yi += dy * push;
          baseWorldPos[j * 2] -= dx * push;
          baseWorldPos[j * 2 + 1] -= dy * push;
        }
      }
      baseWorldPos[i * 2] = xi;
      baseWorldPos[i * 2 + 1] = yi;
    }
    if (!moved) break;
  }
  normalizeWorldPositions();
}

// Rank nodes globally AND interleave across communities so labels & beacons represent every cluster evenly
const rankedNodes = Array.from({ length: N }, (_, i) => i);
rankedNodes.sort((a, b) => rankValue(b) - rankValue(a) || a - b);

const interleavedOrder = (() => {
  if (!hasCommunities) return rankedNodes.slice();
  const buckets = new Map();
  for (const idx of rankedNodes) {
    const cid = nodeComm[idx];
    if (!buckets.has(cid)) buckets.set(cid, []);
    buckets.get(cid).push(idx);
  }
  const out = [];
  let round = 0, added = true;
  while (added) {
    added = false;
    for (const list of buckets.values()) {
      if (round < list.length) {
        out.push(list[round]);
        added = true;
      }
    }
    round++;
  }
  return out;
})();

// Identify Backbone / Beacon nodes (ringed star-cores)
const backboneCount = N <= 80
  ? Math.min(N, Math.max(12, Math.ceil(N * 0.45)))
  : Math.min(N, Math.max(48, Math.min(220, Math.round(Math.sqrt(N) * 2.8))));
const isBackboneNode = new Uint8Array(N);
for (let k = 0; k < backboneCount; k++) {
  isBackboneNode[interleavedOrder[k]] = 1;
}

// Synthesize continuous swirling cosmic nebula field (3-arm logarithmic spirals + cross-edge filament streams)
const TARGET_NEBULA_POINTS = N === 0 ? 0 : (N >= 240000 ? N : Math.min(248000, Math.max(72000, N * 1320)));
const ambientCount = Math.max(0, TARGET_NEBULA_POINTS - N);
const ambientPos = new Float32Array(ambientCount * 2);
const ambientParent = new Uint32Array(ambientCount);
const ambientTier = new Uint8Array(ambientCount); // 0=supergiant glint, 1=core, 2=mid, 3=halo

if (ambientCount > 0 && N > 0) {
  const rng = createRng(0x5447_0541 ^ N ^ (E << 3));

  // Precompute top weighted neighbors + multi-neighbor barycenter offset for each node
  const nodeNbrs = new Array(N);
  const nodeBaryX = new Float32Array(N);
  const nodeBaryY = new Float32Array(N);
  const nodeRad = new Float32Array(N);
  const radScale = Math.max(0.55, Math.min(1.18, 8.8 / Math.pow(Math.max(N, 16), 0.36)));

  for (let u = 0; u < N; u++) {
    const ux = baseWorldPos[u * 2], uy = baseWorldPos[u * 2 + 1];
    const normW = Math.sqrt(Math.max(0, rankValue(u)) / maxRank);
    nodeRad[u] = Math.min(430, (175 + 185 * normW) * radScale);

    const a = adjOffsets[u], b = adjOffsets[u + 1];
    const list = [];
    for (let p = a; p < b; p++) {
      const v = adjNbrs[p];
      if (v === u) continue;
      const crossBoost = hasCommunities && nodeComm[u] !== nodeComm[v] ? 1.38 : 1.0;
      const wNorm = (0.25 + 0.75 * ((adjWts[p] - minEdgeW) / edgeSpan)) * crossBoost;
      list.push({
        v,
        w: wNorm,
        dx: baseWorldPos[v * 2] - ux,
        dy: baseWorldPos[v * 2 + 1] - uy,
        cross: hasCommunities && nodeComm[u] !== nodeComm[v]
      });
    }
    list.sort((x, y) => y.w - x.w);
    const top = list.slice(0, 10);
    let sumW = 0, bx = 0, by = 0;
    for (const item of top) {
      sumW += item.w;
      bx += item.dx * item.w;
      by += item.dy * item.w;
      item.cumW = sumW;
    }
    nodeNbrs[u] = top;
    if (sumW > 0) {
      nodeBaryX[u] = bx / sumW;
      nodeBaryY[u] = by / sumW;
    }
  }

  const cumWeights = new Float64Array(N);
  let weightSum = 0;
  for (let i = 0; i < N; i++) {
    const w = 0.55 + Math.sqrt(Math.max(0, rankValue(i)) / maxRank) * 2.1;
    weightSum += w;
    cumWeights[i] = weightSum;
  }
  const pickWeightedNode = () => {
    const target = rng() * weightSum;
    let lo = 0, hi = N - 1;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (cumWeights[mid] < target) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  };

  for (let k = 0; k < ambientCount; k++) {
    const u = pickWeightedNode();
    const ux = baseWorldPos[u * 2], uy = baseWorldPos[u * 2 + 1];
    const rad = nodeRad[u];
    const nbrs = nodeNbrs[u];

    const u1 = Math.max(1e-6, rng());
    const u2 = rng() * 6.2831853;
    const gaussMag = Math.min(2.6, Math.sqrt(-2.0 * Math.log(u1)) * 0.64);
    const gx = gaussMag * Math.cos(u2);
    const gy = gaussMag * Math.sin(u2);

    const streamChance = nbrs.length >= 3 ? 0.58 : (nbrs.length > 0 ? 0.44 : 0);
    let px, py, parent = u;

    if (nbrs.length > 0 && rng() < streamChance) {
      // Inter-node & cross-community filament stream (fills galaxy channels and blends neighboring cluster hues)
      const pick = rng() * nbrs[nbrs.length - 1].cumW;
      let chosen = nbrs[0];
      for (let m = 0; m < nbrs.length; m++) {
        if (pick <= nbrs[m].cumW) {
          chosen = nbrs[m];
          break;
        }
      }
      const streamT = 0.05 + Math.pow(rng(), 0.86) * 0.86;
      const alongX = chosen.dx * 0.76 + nodeBaryX[u] * 0.24;
      const alongY = chosen.dy * 0.76 + nodeBaryY[u] * 0.24;
      const alongLen = Math.hypot(alongX, alongY);

      if (alongLen > 12) {
        const perpX = -alongY / alongLen;
        const perpY = alongX / alongLen;
        const archSign = ((u + chosen.v) & 1) === 0 ? 1 : -1;
        const arch = Math.sin(streamT * Math.PI) * Math.min(92, alongLen * 0.14) * archSign;
        const ribbonW = Math.max(54, Math.min(185, rad * 0.52)) * (0.44 + 0.56 * Math.sin(streamT * Math.PI));
        px = ux + alongX * streamT + perpX * arch + gx * ribbonW + (alongX / alongLen) * (gy * ribbonW * 0.34);
        py = uy + alongY * streamT + perpY * arch + gy * ribbonW * 0.85;
        if (chosen.cross && streamT > 0.52 && rng() < (streamT - 0.24)) {
          parent = chosen.v;
        }
      } else {
        px = ux + gx * rad * 0.52;
        py = uy + gy * rad * 0.52;
      }
    } else {
      // 3-Arm Logarithmic Spiral Galaxy Nebula around anchor node u
      const armIdx = k % 3;
      const rho = Math.min(1.38, 0.04 + 0.94 * Math.pow(rng(), 0.62));
      const twistDir = (u & 1) === 0 ? 1 : -1;
      const basePhase = (hueSlotOfNode(u) * 0.97 + u * 0.43) % 6.2831853;
      const theta = basePhase + armIdx * 2.0943951 + rho * 1.92 * twistDir + (rng() - 0.5) * 0.54;
      const armSpread = rad * (0.24 + 0.35 * rho);
      px = ux + Math.cos(theta) * (rad * rho) + gx * armSpread;
      py = uy + Math.sin(theta) * (rad * rho) + gy * armSpread;
    }

    // Soft organic radial boundary damping so outer dust stays inside the 4096 space without flat rectangular clipping
    const cdx = px - HALF_SPACE, cdy = py - HALF_SPACE;
    const cDist = Math.hypot(cdx, cdy);
    const maxGalaxyR = HALF_SPACE - 110;
    if (cDist > maxGalaxyR) {
      const pull = (maxGalaxyR - 60 + 60 * Math.tanh((cDist - maxGalaxyR + 60) / 180)) / cDist;
      px = HALF_SPACE + cdx * pull;
      py = HALF_SPACE + cdy * pull;
    }

    ambientPos[k * 2] = px;
    ambientPos[k * 2 + 1] = py;
    ambientParent[k] = parent;
    ambientTier[k] = ((k * 2654435761) >>> 0) % 16 === 0
      ? 0
      : (gaussMag < 0.72 ? 1 : (gaussMag < 1.38 ? 2 : 3));
  }
}

// Dijkstra / BFS shortest path solver on CSR for Path Explorer tab
function findShortestPath(startIdx, endIdx, useWeights) {
  if (startIdx < 0 || endIdx < 0 || startIdx >= N || endIdx >= N) return null;
  if (startIdx === endIdx) return { nodes: [startIdx], edges: [], totalCost: 0 };
  const dist = new Float64Array(N);
  dist.fill(Infinity);
  const prevNode = new Int32Array(N);
  const prevEdge = new Int32Array(N);
  prevNode.fill(-1);
  prevEdge.fill(-1);
  const visited = new Uint8Array(N);
  dist[startIdx] = 0;

  if (!useWeights) {
    const queue = new Int32Array(N);
    let head = 0, tail = 0;
    queue[tail++] = startIdx;
    visited[startIdx] = 1;
    while (head < tail) {
      const u = queue[head++];
      if (u === endIdx) break;
      const a = adjOffsets[u], b = adjOffsets[u + 1];
      for (let p = a; p < b; p++) {
        if (adjWts[p] < state.minWeight) continue;
        const v = adjNbrs[p];
        if (!visited[v]) {
          visited[v] = 1;
          dist[v] = dist[u] + 1;
          prevNode[v] = u;
          prevEdge[v] = adjEdgeIdx[p];
          queue[tail++] = v;
        }
      }
    }
  } else {
    const heapNodes = [];
    const heapCosts = [];
    const push = (node, cost) => {
      let i = heapNodes.length;
      heapNodes.push(node);
      heapCosts.push(cost);
      while (i > 0) {
        const p = (i - 1) >> 1;
        if (heapCosts[p] <= cost) break;
        heapNodes[i] = heapNodes[p];
        heapCosts[i] = heapCosts[p];
        i = p;
      }
      heapNodes[i] = node;
      heapCosts[i] = cost;
    };
    const pop = () => {
      const topN = heapNodes[0];
      const lastN = heapNodes.pop();
      const lastC = heapCosts.pop();
      if (heapNodes.length > 0) {
        let i = 0;
        const len = heapNodes.length;
        while (true) {
          let l = i * 2 + 1, r = l + 1, sm = i;
          if (l < len && heapCosts[l] < (sm === i ? lastC : heapCosts[sm])) sm = l;
          if (r < len && heapCosts[r] < (sm === i ? lastC : heapCosts[sm])) sm = r;
          if (sm === i) break;
          heapNodes[i] = heapNodes[sm];
          heapCosts[i] = heapCosts[sm];
          i = sm;
        }
        heapNodes[i] = lastN;
        heapCosts[i] = lastC;
      }
      return topN;
    };
    push(startIdx, 0);
    while (heapNodes.length > 0) {
      const u = pop();
      if (visited[u]) continue;
      visited[u] = 1;
      if (u === endIdx) break;
      const a = adjOffsets[u], b = adjOffsets[u + 1];
      for (let p = a; p < b; p++) {
        if (adjWts[p] < state.minWeight) continue;
        const v = adjNbrs[p];
        if (visited[v]) continue;
        const stepCost = Math.max(1e-4, adjWts[p]);
        const nd = dist[u] + stepCost;
        if (nd < dist[v]) {
          dist[v] = nd;
          prevNode[v] = u;
          prevEdge[v] = adjEdgeIdx[p];
          push(v, nd);
        }
      }
    }
  }

  if (!Number.isFinite(dist[endIdx])) return null;
  const pathNodes = [];
  const pathEdges = [];
  for (let cur = endIdx; cur !== -1; cur = prevNode[cur]) {
    pathNodes.push(cur);
    if (prevEdge[cur] !== -1) pathEdges.push(prevEdge[cur]);
  }
  pathNodes.reverse();
  pathEdges.reverse();
  return { nodes: pathNodes, edges: pathEdges, totalCost: dist[endIdx] };
}

const prefersReducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const state = {
  tab: "overview",               // "overview" | "ego" | "path" | "super"
  density: N >= 6 ? "nebula" : "network", // "backbone" | "network" | "nebula"
  motion: !prefersReducedMotion,
  sizeScale: 1.0,
  edgeAlpha: 0.22,
  minWeight: minEdgeW,
  labelLimit: Math.min(24, Math.max(12, N)),
  focusedComm: null,
  hoveredPoint: -1,
  selectedNode: -1,
  egoCenter: rankedNodes[0] ?? 0,
  egoHops: 1,
  pathStart: rankedNodes[0] ?? 0,
  pathEnd: rankedNodes[Math.min(Math.max(1, Math.floor(N * 0.35)), Math.max(0, N - 1))] ?? 0,
  pathWeighted: false,
  activePath: null,
  drawerMode: "closed"           // "closed" | "hubs" | "node" | "path"
};
