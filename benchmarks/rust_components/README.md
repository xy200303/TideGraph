# Rust 计算组件复测

[测试方法、环境和原始样本](../../docs/benchmarks/Rust计算组件实测.md) · [选型边界](../../docs/architecture/Rust计算组件选型.md)

两个独立、不可发布的 Cargo 工程分别测量 [BFS 单层成员查询](frontier/)和 [Rayon 任务初始化](rayon_jobs/)。生产构建无需此目录。原始样本只读，新测量写入新的输出目录。

从仓库根目录检查归档或重新采集。

```shell
python benchmarks/rust_components/check.py
python benchmarks/rust_components/check.py --run benchmarks/rust_components/runs/local-01
```
