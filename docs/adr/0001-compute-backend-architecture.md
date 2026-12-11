# ADR 0001：计算后端抽象与 CPU/GPU 分层

- 状态：提议（待决策项见文末）
- 适用版本：0.4.0
- 影响范围：`crates/analytics`、`crates/kernels`、`crates/runtime`，以及 `sdks/python` 的可选后端

## 1. 为什么要做

`crates/runtime/src/graph_handle.rs` 有 2027 行，单个算子的分派长这样：

```rust
pub fn triangles_on(&self, engine: Engine) -> Result<TriangleResult> {
    let use_gpu = self.should_use_gpu(&engine, self.num_edges())?;
    match &self.backing {
        GraphBacking::InMemory { csr, .. } => { /* gpu 分支 + cpu 分支 */ }
        GraphBacking::DiskScanned { catalog } => { /* 再一套 */ }
    }
}
```

全仓现状：

| 指标 | 数量 |
| --- | ---: |
| `graph_handle.rs` 里 `Engine::` 分派点 | 16 |
| `graph_handle.rs` 里 `should_use_gpu()` 调用 | 16 |
| `crates/runtime` 中 `#[cfg(feature = "gpu")]` | 29 |
| 全仓 `#[cfg(feature = "gpu")]` | 49 |
| `analytics/gpu_analytics.rs` | 1123 行 |
| `kernels/gpu_wgpu.rs` + `gpu_cuda.rs` | 665 + 446 行 |

这套结构的直接后果，是 0.3.0 之后修掉的三个 bug：`triangles`、`lpa`、`k_core` 三个方法名叫 `*_gpu_wgpu`，函数体却是 CPU 调用。原因不是谁马虎，而是**没有任何一处强制一个后端声明"我不支持这个算子"**——「哪个后端支持哪些算子」这个事实被拆散在 16 个别墅式的 if 分支里。

再往下走有两个方向：接 GraphScope 做分布式后端，或自研 BSP 引擎。按现在的结构，两条路都意味着在 16 个方法里再加一层 `if backend == ...`，等于把刚修掉的问题换个地方重写。

## 2. 目标与非目标

目标：

1. 「后端能力」只有一处事实来源，可枚举、可测试、可由脚本生成文档矩阵。
2. CPU 与 GPU 在**代码结构**上分离：不编 `gpu` feature 时，GPU 相关 crate 完全不进依赖图。
3. 新增后端（GraphScope、自研分布式、cuGraph 插件）只新增实现，不改 `graph_handle.rs`。
4. 数据模型向 GraphScope 对齐：GraphAr schema、fragment 语义、列名约定，减少一层翻译。

非目标：

- 不在本次改用户可见 API（`g.pagerank()` / `pagerank_on(Engine)` 保持不变）。
- 不动 C ABI（72 个符号不变）。
- 不实现真正的分布式迭代（那是阶段 4，且只做骨架）。
- 不追求 GPU 性能提升；本次只保证「不再有假实现、不再静默降级」。

## 3. 目标结构

```text
crates/
  core/            # 不变：CSR、GraphAr、CSV/Parquet、catalog、error
  model/           # 新增：Schema、Fragment、GraphView、Partitioning
  kernels-cpu/     # 从 kernels 拆出：exact_join / approx_minhash / cosine_knn / topk_heap
  kernels-gpu/     # 从 kernels 拆出：wgpu + cudarc（feature = "gpu"）
  analytics-cpu/   # 从 analytics 拆出：centrality / community / traversal / implicit_bi
  analytics-gpu/   # 从 analytics 拆出：现 gpu_analytics.rs
  backend/         # 新增：Analytics tile 契约、Operator 枚举、Support、成本模型、BackendKind
  backend-local/   # 新增：LocalCpu、LocalGpu 两个实现
  runtime/         # Graph 句柄、核外流、Ring、checkpoint（逐步只做编排，不做算法分派）
  ffi/ tidegraph/  # 不变
```

依赖方向（单向，`cargo tree` 可验证）：

```text
backend → analytics-cpu / analytics-gpu → kernels-cpu / kernels-gpu → model → core
runtime → backend，且 runtime 不直接依赖 analytics-*
```

`tg-ffi`、`tidegraph`、`tg-server` 的依赖路径不变，SDK 无感知。

## 4. 契约

```rust
// backend/src/lib.rs
pub enum BackendKind { LocalCpu, LocalGpu(GpuApi), GraphScope, NativeDistributed }

pub enum Support {
    Full,
    Partial(&'static str),  // 支持但有约束，例如只支持无向图
    None(&'static str),     // 不支持，附原因
}

pub enum Operator { PageRank, Ppr, Hits, Bfs, Sssp, Wcc, /* ... 共 25 个 */ }

pub trait Analytics: Send + Sync {
    fn kind(&self) -> BackendKind;
    fn supports(&self, op: Operator) -> Support;

    fn pagerank(&self, g: &GraphView, req: &PagerankReq) -> Result<PagerankResult> {
        Err(unsupported(self.kind(), Operator::PageRank))
    }
    // 其余 24 个算子同样给默认实现；后端只覆盖自己真有的
}
```

路由规则保持不变（四级优先级：单次调用 > `use_engine` > `set_engine` > `TIDEGRAPH_ENGINE` > `Auto`）：

```rust
let backend: Arc<dyn Analytics> = router.resolve(engine, &graph)?;
backend.pagerank(&graph.view(), &req)?
```

`router.resolve` 的职责与红线一一对应：

| 请求 | 行为 |
| --- | --- |
| `Engine::Cpu` | 必须解析为 `LocalCpu`；否则 `BackendUnavailable` |
| `Engine::Gpu` / `Cuda` / `Wgpu` | 必须解析为 `LocalGpu`；未编 feature、无物理卡、`supports() == None` → 类型化错误 |
| `Engine::Ring` | 只有构图算子解析到 Ring；分析算子返回 `BackendUnsupported`（0.3.0 已按此行为修复） |
| `Engine::Auto` | 按成本模型选择；**只有 Auto 允许回落 CPU** |

成本模型（`Auto`）输入：边数、平均度、度数偏斜（max_degree / avg_degree）、设备类型（iGPU 直接排除）、是否有显存缓存。输出：`BackendKind`。规则写在 `backend/src/cost.rs`，附单元测试。

## 5. 数据模型对齐

| GraphScope 概念 | 本仓库对应 | 说明 |
| --- | --- | --- |
| `Schema`（vertex/edge label + properties） | 新增 `model::Schema` | GraphAr 导出时写入 `_metadata`，GraphScope 可直接 `load_from` |
| `Fragment`（inner/outer + 出 CSR + 入 CSC + Arrow 列） | 新增 `model::Fragment` | 单机图 = 只含 1 个 fragment，现有路径不变 |
| 属性列 | 新增（先只读写，算子仍只读拓扑） | 与 GraphAr property group 对齐 |

列名映射（减少翻译层的关键）：

| 现有参数 | GraphScope 对应 | 处理 |
| --- | --- | --- |
| `src_col` / `dst_col` | `src_column` / `dst_column` | 保留旧名，新增 `vertex_label` / `edge_label` |
| `weight_col` | 边属性之一 | 视为 `properties` 里的普通一列 |
| `node_col` / `nodes_csv` | `load_vertices(label, columns)` | 统一为 `vertex_label` |

阶段 3 完成后，`export_graphar` 的产物应能被 `graphscope.load_from()` 直接读取，不需要中间脚本。

## 6. GraphScope 后端放在 Python 侧

GraphScope 没有稳定的 C/Rust ABI：客户端是 Python，引擎是本地进程或容器。硬在 Rust 里接只能依赖私有 gRPC 协议或起子进程，脆弱且不可测。

因此：

- Rust 侧保留 `BackendKind::GraphScope` 与一个占位实现，`supports()` 返回 `None("route through the Python bridge")`；
- Python 侧新增 `tidegraph/backends/graphscope.py`，负责 session、`load_from`、调用 PIE 算法、结果转换；
- `engine="graphscope"` 在 Python 里走适配器，在 Rust/C/Go 里明确报「需要 Python 桥」。

这条边界要写进 README 的 SDK 矩阵，避免使用者以为 C++ 也能直接调 GraphScope。

## 7. 分阶段计划

每个阶段独立可合并、可回滚；任一阶段不通过验收就不进入下一阶段。

### 阶段 0：契约与模型骨架（2 人日）

改动：
- 新增 `docs/adr/0001`（本文）；
- 新增 `crates/model`：`Schema`、`Fragment`、`GraphView`，`Fragment` 内部复用现有 `CsrGraph`，单机图包一个 fragment；
- 新增 `backend` crate 的类型定义（`BackendKind`、`Operator`、`Support`），暂不接路由；
- 写列名映射表与 GraphAr schema 草案。

验收：
- `cargo test --workspace` 全绿，行为零变化；
- `cargo tree` 显示新增 crate 不引入新第三方依赖；
- `gpu` feature 关闭时依赖图里没有 GPU crate。

回滚：删除两个新 crate，无代码改动风险。

### 阶段 1：拆 CPU 侧 + 引入路由（5 人日）

改动：
- `analytics` 拆为 `analytics-cpu`（内容不变）+ `analytics-gpu`（`gpu_analytics.rs` 迁入，`feature = "gpu"` 才进依赖图）；
- `kernels` 同样拆分；
- 定义 `Analytics` trait（25 个方法 + 默认实现），实现 `LocalCpu`；
- `graph_handle.rs` 的 16 处 `Engine::` 分派替换为一次 `router.resolve` + 方法调用；
- 删除 `should_use_gpu` 与 `reject_if_unsupported_cpu_only`（职责并入 `LocalCpu::supports` 与 router）。

验收：
- parity 测试（8 个）全绿；
- `graph_handle.rs` 行数下降到 900 以内，`crates/runtime` 里 `#[cfg(feature = "gpu")]` 归零；
- `benchmarks/competitor_bench` 在 CPU 轨的耗时前后差异 < 3%；
- 显式 `Engine::Gpu` 的每个算子都返回类型化错误（现有 fail-fast 测试扩展到全部 25 个）。

回滚：revert 该提交；由于对外接口未变，用户无感知。

### 阶段 2：LocalGpu 接入契约（5 人日）

改动：
- `LocalGpu` 实现 `Analytics`，只覆盖真有 wgpu 核的算子（PageRank/PPR、eigenvector、katz、hits、bfs、sssp、wcc）；
- `supports()` 成为唯一的能力表，其它算子返回 `None`；
- 补 GPU CI：自托管 runner 或 nightly 定时任务，跑 CPU-vs-GPU parity + 误差界（迭代类 `L∞ < 1e-5`）；
- README 的「算子 × 后端」矩阵由 `supports()` 生成（脚本 `scripts/gen_backend_matrix.py`）。

验收：
- GPU runner 上 7 个算子与 CPU 结果一致；
- 无 GPU 机器上 `Engine::Gpu` 全部报 `BackendNotAvailable`；
- 矩阵脚本输出与 README 一致（CI 校验）。

回滚：删除 `LocalGpu` 注册，路由回落到阶段 1 的状态。

### 阶段 3：GraphAr schema 与列名对齐（4 人日）

改动：
- `model::Schema` 落到 `export_graphar` / `import_graphar`；
- CSV 读取新增 `vertex_label` / `edge_label`，旧参数保留为别名；
- `sdks/python` 新增 `backends/graphscope.py` 与 `engine="graphscope"` 分支；
- 用 100k / 1M 两张图跑通 `export_graphar → load_from → pagerank/wcc/bfs`。

验收：
- GraphScope 读我们导出的 GraphAr 不需要中间脚本；
- pagerank 结果与本地 `L∞ < 1e-5`（归一化口径差异写进脚本注释）；
- README 增加「分布式：GraphScope 后端」一节，写明只有 Python 能直接用。

回滚：`engine="graphscope"` 默认关闭，删除适配器即可。

### 阶段 4：自研分布式骨架（10 人日，可与阶段 3 并行）

改动：
- `NativeDistributed` 实现 `Analytics`，先只做 PageRank + WCC;
- fragment + outer 顶点模型，BSP 轮次屏障，环式 all-reduce 收敛判定；
- 传输默认走现有 Flight，`max_net_bw_bps = 0` 表示不限速；
- 每轮状态写 `CheckpointManifest`（失败从上一轮重启）。

验收（写进 issue 的硬指标）：
- 3 个本机进程、10M 边幂律图：PageRank 与单机 `L∞ < 1e-6`；
- 3 节点总耗时 ≤ 单机 1.5 倍；
- 每轮跨机字节数随节点数线性增长（记录在测试输出里）。

回滚：`NativeDistributed` 注册置空，用户侧仍可用 CPU/GraphScope。

### 汇总

| 阶段 | 人日 | 主要风险 |
| --- | ---: | --- |
| 0 契约与模型 | 2 | 过度设计 model crate |
| 1 拆 CPU + 路由 | 5 | 大范围移动导致 parity 回归 |
| 2 LocalGpu | 5 | GPU CI 基础设施 |
| 3 GraphAr / GraphScope | 4 | 上游版本与语义差异 |
| 4 分布式骨架 | 10 | 分区质量与失败语义 |
| **合计** | **26** | |

## 8. 不变量（必须一直成立）

1. 默认 `cargo build` 不含任何 GPU 依赖，无显卡机器零驱动报错。
2. 显式后端永不静默降级；`Auto` 是唯一允许回落的模式。
3. 25 个算子的 Rust/Python/Go/C++ API 不变；C ABI 72 个符号不变。
4. `scripts/check_versions.py`、`scripts/check_abi.py` 在每阶段结束前通过。
5. 两个 `Cargo.lock` 都提交，构建一律 `--locked`。

## 9. 风险

| 风险 | 影响 | 缓解 |
| --- | --- | --- |
| 阶段 1 大范围移动代码 | 行为回归 | 先移动不改逻辑；parity + benchmark 前后对比作为门禁 |
| trait 方法过多导致样板 | 维护成本 | 用宏生成 25 个默认方法；`Operator` 枚举与 trait 方法一一对应，由测试校验 |
| `dyn Analytics` 动态分发 | 微秒级开销 | 算法耗时在百毫秒量级，可忽略；热点算子可保留静态分发入口 |
| GraphScope 版本漂移 | 适配器失效 | 适配器锁版本并记录踩坑（见 `benchmarks/head_to_head/README.md`） |
| GPU CI 不可得 | 阶段 2 验收不了 | 先用定时任务 + 自托管 runner；否则阶段 2 降级为「证书 + 手动验收」 |

## 10. 待决策

1. **`Auto` 的默认路由**：在我们实测的 100k 图上 GPU 全面落后 CPU，是否让 `Auto` 在 `max_degree/avg_degree` 超过阈值前永不选 GPU？
2. **是否引入 CubeCL**：用它统一 WGSL 与 PTX 两份内核源码，可砍掉一半内核维护量，但引入新依赖，需要评估它是否覆盖我们用的 shared-memory 与 reduction 原语。
3. **`Engine::Ring` 的去留**：若阶段 4 的 `NativeDistributed` 成型，Ring 是否退化为内部实现细节，不再作为公开 `Engine` 变体。
4. **属性列的范围**：只做到 GraphAr 读写 + GraphScope 互操作，还是要让算子真正读取边权重以外的属性（后者会改动 CSR 结构，工作量翻倍）。
