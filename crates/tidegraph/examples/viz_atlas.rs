//! Generate an interactive Cosmos.gl WebGL Nebula Atlas HTML file from a multi-community graph.
//!
//! Usage:
//!   cargo run -p tidegraph --example viz_atlas -- [output.html]

use std::path::PathBuf;

use tg_core::CsrGraph;
use tidegraph::{self as tg, VizOpts};

const CLUSTER_SEEDS: &[(&str, &[&str])] = &[
    (
        "图计算与存储内核",
        &[
            "分布式图计算",
            "64B 对齐 CSR",
            "核外双缓冲流",
            "Arrow IPC 直映",
            "GraphAr 分块存储",
            "RoaringBitmap 掩码",
            "无锁 MVCC 快照",
            "增量 Delta 归并",
            "双指针有序求交",
            "外部归并分桶",
            "内存水位休眠",
            "二级索引裁剪",
            "列式零拷贝桥接",
            "稀疏矩阵压缩",
            "顶点字典编码",
            "分片边界路由",
            "超步同步屏障",
            "断点状态持久化",
            "流式二进制协议",
            "页缓存预取调度",
            "拓扑度数直方图",
            "动态子图投影",
            "高维特征哈希",
        ],
    ),
    (
        "图论与组合优化算法",
        &[
            "Leiden 社区发现",
            "PageRank 中心度",
            "个性化随机游走",
            "Brandes 介数中心度",
            "HITS 枢纽权威度",
            "Edmonds Blossom 匹配",
            "Dinic 最大流最小割",
            "Yen 前 K 短路",
            "Bellman-Ford 负权路",
            "Steiner 最小生成树",
            "K-Truss 三角剥离",
            "K-Core 核分解",
            "Welsh-Powell 着色",
            "Tarjan 强连通分量",
            "双向启发式 A*",
            "Delta-Stepping 最短路",
            "割点与桥脆弱度",
            "局部聚类系数",
            "链路预测评分",
            "广义半环消息传播",
            "特征向量中心度",
            "Katz 衰减路径",
            "最小生成森林",
        ],
    ),
    (
        "大模型与 GraphRAG",
        &[
            "防爆窗核心子图",
            "多锚点推理桥",
            "大户节点度惩罚",
            "时序因果路径追踪",
            "社区层次摘要",
            "实体关系抽取",
            "跨文档指代消解",
            "向量锚点重排",
            "知识本体掩码",
            "上下文 Token 预算",
            "混合语义检索",
            "多跳证据溯源",
            "事实时效半衰期",
            "幻觉校验图谱",
            "工具调用编排",
            "多智能体记忆库",
            "结构化知识注入",
            "意图子图路由",
            "增量知识蒸馏",
            "因果反事实推演",
            "长程依赖压缩",
            "领域术语对齐",
            "问答置信度评估",
        ],
    ),
    (
        "GPU 与异构硬件加速",
        &[
            "物理 GPU 着色器",
            "CUDA 动态 PTX",
            "跨厂商 wgpu 核",
            "64 线程协作组",
            "片上共享内存归约",
            "AVX-512 向量化",
            "f16 混合精度余弦",
            "显存常驻缓存",
            "2D 工作组派发",
            "Warp 分支收敛",
            "寄存器小顶堆",
            "流式显存换入",
            "分块矩阵乘 GEMM",
            "SIMD 前缀剪枝",
            "原子位图前沿",
            "硬件代价路由器",
            "零驱动按需加载",
            "带宽受限核融合",
            "异步传输重叠",
            "多核工作窃取",
            "指令级并行展开",
            "缓存行对齐分配",
            "显式失败保护",
        ],
    ),
    (
        "数据库与云原生架构",
        &[
            "PostgreSQL 事实源",
            "pgvector 向量流",
            "COPY 二进制通道",
            "Arrow Flight 网格",
            "单端口 HTTP/2 同源",
            "强类型 Protobuf 契约",
            "读时水位强一致",
            "多租户空间隔离",
            "分级短密钥鉴权",
            "集群 Join Token",
            "对象存储 S3 直读",
            "Prometheus 指标暴露",
            "平滑优雅停机",
            "路径沙箱防护",
            "云元数据 SSRF 拦截",
            "多架构容器镜像",
            "无中心对等集群",
            "连接池多路复用",
            "背压流控通道",
            "健康就绪探针",
            "嵌入式 redb 字典",
            "跨机两阶段洗牌",
            "零停机密钥吊销",
        ],
    ),
    (
        "多语言 SDK 与工程质量",
        &[
            "141 符号 C99 ABI",
            "异常捕获边界",
            "PyO3 abi3 绑定",
            "释放 GIL 并发",
            "CGO_ENABLED=0 客户端",
            "C++20 RAII 封装",
            "DLPack 零拷贝张量",
            "PyG 图神经网络桥",
            "SciPy 稀疏矩阵视图",
            "跨后端一致性对拍",
            "脏数据投毒防护",
            "异形病态图压测",
            "显式栈防溢出",
            "单一版本源同步",
            "双锁文件可复现",
            "零未检查 unwrap",
            "属性模糊随机测试",
            "符号逐字节对齐",
            "预编译多平台轮子",
            "静态类型严格检查",
            "语义化版本门禁",
            "端到端容器联调",
            "基准复现流水线",
        ],
    ),
    (
        "风控、推荐与安全分析",
        &[
            "实时资金链路追踪",
            "团伙欺诈环路检测",
            "黑产设备指纹聚类",
            "二部图隐式协同",
            "高危风险传染评估",
            "供应链脆弱点识别",
            "社交影响最大化",
            "洗钱多层嵌套识别",
            "异常交易脉冲预警",
            "冷启动相似扩散",
            "多维关系亲密度",
            "跨域实体关联",
            "时序爆发点定位",
            "核心意见领袖挖掘",
            "权限越权路径审计",
            "攻击面横向移动",
            "告警根因收敛",
            "依赖故障爆炸半径",
            "商品互补关系网",
            "用户兴趣演化图",
            "信用担保传导链",
            "僵尸网络社团剥离",
            "合规审计追踪链",
        ],
    ),
    (
        "交互可视化与数字星图",
        &[
            "WebGL 星云渲染",
            "Barnes-Hut 力导向",
            "流光脉冲走廊",
            "防碰撞光晕排版",
            "深空观星台主题",
            "浅色纸感图谱",
            "一度邻域聚焦",
            "最短路径交互探索",
            "社区超图下钻",
            "引力波右键交互",
            "星核呼吸光环",
            "多层密度切换",
            "高清合成截图",
            "离线 Canvas 兜底",
            "实时关键词检索",
            "响应式抽屉检视",
            "曲线端点混色",
            "无障碍键盘导航",
            "动态帧率节流",
            "百万粒子视锥裁剪",
            "群落色彩编码",
            "拓扑骨架抽稀",
            "零隐藏计算导出",
        ],
    ),
];

fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn main() -> tg::Result<()> {
    let out_path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("tidegraph_atlas_demo.html"));

    let mut names: Vec<String> = Vec::new();
    let mut cluster_of: Vec<usize> = Vec::new();
    for (c_idx, &(_c_name, items)) in CLUSTER_SEEDS.iter().enumerate() {
        for &item in items {
            names.push(item.to_string());
            cluster_of.push(c_idx);
        }
    }
    let n = names.len();
    let mut rng = 0x2026_1226_5447_u64;
    let mut edges: Vec<(u32, u32, f32)> = Vec::new();

    // Intra-cluster scale-free hub + triad structure
    for c_idx in 0..CLUSTER_SEEDS.len() {
        let members: Vec<usize> = (0..n).filter(|&i| cluster_of[i] == c_idx).collect();
        let hub0 = members[0];
        let hub1 = members[1];
        let hub2 = members[2];
        edges.push((hub0 as u32, hub1 as u32, 0.96));
        edges.push((hub0 as u32, hub2 as u32, 0.92));
        edges.push((hub1 as u32, hub2 as u32, 0.88));

        for (local_pos, &u) in members.iter().enumerate().skip(3) {
            let target_hub = match local_pos % 3 {
                0 => hub0,
                1 => hub1,
                _ => hub2,
            };
            let w_hub = 0.62 + ((next_u64(&mut rng) % 35) as f32) * 0.01;
            edges.push((u as u32, target_hub as u32, w_hub));

            let peer_a = members[(next_u64(&mut rng) as usize) % local_pos];
            if peer_a != u && peer_a != target_hub {
                let w_peer = 0.35 + ((next_u64(&mut rng) % 45) as f32) * 0.01;
                edges.push((u as u32, peer_a as u32, w_peer));
            }
            if local_pos % 2 == 0 {
                let peer_b = members[(next_u64(&mut rng) as usize) % local_pos];
                if peer_b != u && peer_b != peer_a {
                    edges.push((u as u32, peer_b as u32, 0.30));
                }
            }
        }
    }

    // Cross-cluster bridge corridors connecting neighboring & complementary domains
    let num_c = CLUSTER_SEEDS.len();
    for c_idx in 0..num_c {
        let next_c = (c_idx + 1) % num_c;
        let skip_c = (c_idx + 2) % num_c;
        let opp_c = (c_idx + 3) % num_c;
        let m_cur: Vec<usize> = (0..n).filter(|&i| cluster_of[i] == c_idx).collect();
        let m_next: Vec<usize> = (0..n).filter(|&i| cluster_of[i] == next_c).collect();
        let m_skip: Vec<usize> = (0..n).filter(|&i| cluster_of[i] == skip_c).collect();
        let m_opp: Vec<usize> = (0..n).filter(|&i| cluster_of[i] == opp_c).collect();

        edges.push((m_cur[0] as u32, m_next[0] as u32, 0.74));
        edges.push((m_cur[1] as u32, m_next[2] as u32, 0.56));
        edges.push((m_cur[4] as u32, m_next[5] as u32, 0.42));
        edges.push((m_cur[7] as u32, m_next[9] as u32, 0.36));
        edges.push((m_cur[3] as u32, m_skip[6] as u32, 0.40));
        edges.push((m_cur[11] as u32, m_skip[12] as u32, 0.34));
        edges.push((m_cur[2] as u32, m_opp[1] as u32, 0.46));
        edges.push((m_cur[8] as u32, m_opp[10] as u32, 0.33));
    }

    let raw_g = tg::import_edges(Some(n), &edges, false)?;
    let mut csr: CsrGraph = (*raw_g.as_csr()?).clone();
    csr.node_names = Some(names);
    let g = tg::Graph::from_csr(csr);

    let comm = g.leiden(1.0)?;
    let pr = g.pagerank(0.85, 60, 1e-6)?;
    let layout = g.layout_forceatlas2_with(140, Some(&comm.labels))?;

    let opts = VizOpts::new()
        .with_title("TideGraph 技术生态星云图谱")
        .with_layout(&layout)
        .with_communities(comm.labels.into_vec())
        .with_node_scores(pr.scores.into_vec())
        .with_dark_mode(false);

    g.export_html_with(&out_path, &opts)?;
    println!(
        "Exported TideGraph Atlas ({} nodes, {} edges, {} communities) -> {}",
        g.num_nodes(),
        g.num_edges(),
        comm.num_communities,
        out_path.display()
    );
    Ok(())
}
