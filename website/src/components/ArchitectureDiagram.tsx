import { asMarkdown, md } from 'fumapress/markdown'

export function ArchitectureDiagram({ lang }: { lang: 'zh' | 'en' }) {
  const en = lang === 'en'
  const t = (zh: string, enText: string) => (en ? enText : zh)
  const title = t('分层架构与单向依赖边界', 'Layered architecture and one-way dependency flow')
  const sdks = t('多语言接入层', 'Language SDKs')
  const runtime = t('双态 Graph 与路由层', 'Dual-state Graph & Router')
  const cpuTrack = t('纯 CPU 计算轨（默认）', 'CPU Track (Default)')
  const gpuTrack = t('物理 GPU 计算轨（可选）', 'GPU Track (Optional)')
  const distTrack = t('轻量分布式轨', 'Distributed Mesh')
  const storage = t('零拷贝内存与分块存储', 'Zero-Copy CSR & Chunked Disk')

  const paths = [
    [sdks, 'tg-ffi / PyO3', t('141 个 C99 接口与 Arrow 零拷贝移交', '141 C99 symbols + Arrow C Data handoff')],
    [runtime, cpuTrack, t('SIMD 交集剪枝、35 种原生 CSR 图算法、核外双缓冲流', 'SIMD pruning, 35 native CSR operators, <1 MB out-of-core streaming')],
    [runtime, gpuTrack, t('wgpu (Vulkan/DX12/Metal) 与动态 CUDA PTX', 'wgpu shaders & dynamic CUDA PTX (fail-fast)')],
    [runtime, distTrack, t('单端口 tidegraphd Arrow Flight 网格与 GraphScope 桥接', 'Single-port tidegraphd Arrow Flight mesh & GraphScope')],
    ['tg-core', storage, t('64B 对齐 CSR、CSV 分桶、GraphAr Parquet 与 Arrow IPC', '64B-aligned CSR, CSV bucketing, GraphAr & Arrow IPC')],
  ]
  if (asMarkdown()) {
    return md`**${title}**\n\n- ${paths.map(([a, b, c]) => `${a} → ${b} · ${c}`).join('\n- ')}\n`
  }

  const block = (x: number, y: number, w: number, name: string, note: string) => (
    <g transform={`translate(${x},${y})`}>
      <rect width={w} height="70" rx="12" className="tg-box" />
      <text x={w / 2} y="29" className="tg-node">{name}</text>
      <text x={w / 2} y="52">{note}</text>
    </g>
  )

  return (
    <figure className="tg-flow tg-map not-prose my-6 rounded-xl border bg-fd-card">
      <figcaption>{title}</figcaption>
      <svg viewBox="0 0 720 420" aria-hidden="true">
        <defs>
          <marker id="tg-tip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0L10 5L0 10Z" fill="context-stroke" />
          </marker>
        </defs>
        {block(16, 8, 688, sdks, 'Python (PyO3 abi3)  ·  Rust (tidegraph)  ·  Go (cgo / gRPC+Flight)  ·  C++20 / C99 ABI')}
        <g className="tg-core">
          <path d="M360 78V114" />
        </g>
        {block(86, 118, 548, runtime, 'tg-runtime · InMemory CSR + <1 MB DiskScanned · BackendRegistry')}
        <g className="tg-compute">
          <path d="M210 188V226" />
          <path d="M360 188V226" />
          <path d="M510 188V226" />
          <rect x="16" y="230" width="218" height="86" rx="12" />
          <text x="125" y="259" className="tg-node">{cpuTrack}</text>
          <text x="125" y="283">tg-kernels-cpu</text>
          <text x="125" y="303">tg-analytics-cpu</text>

          <rect x="251" y="230" width="218" height="86" rx="12" />
          <text x="360" y="259" className="tg-node">{gpuTrack}</text>
          <text x="360" y="283">wgpu WGSL · CUDA PTX</text>
          <text x="360" y="303">17 GPU Operators</text>

          <rect x="486" y="230" width="218" height="86" rx="12" />
          <text x="595" y="259" className="tg-node">{distTrack}</text>
          <text x="595" y="283">tidegraphd (gRPC + Flight)</text>
          <text x="595" y="303">GraphScope Bridge</text>
        </g>
        <g className="tg-core">
          <path d="M360 316V342" />
        </g>
        {block(46, 344, 628, storage, 'tg-core · 64B Arrow CSR · CSV External Sort · Apache GraphAr · Arrow IPC mmap')}
      </svg>
      <ol>
        {paths.map(([from, to, label], i) => (
          <li key={i}><strong>{from} → {to}</strong>{label}</li>
        ))}
      </ol>
    </figure>
  )
}
