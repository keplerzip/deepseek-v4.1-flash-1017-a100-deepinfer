# R10 性能测量

在已经出现 Ready 的 R10 目录执行。

```bash
bash performance.sh
```

沿用 R9 的 thinking off/high、单请求、C32 和文本/代码诊断口径。在 API 对外服务的同时测量，其他请求可能影响计数和吞吐，报告会记录污染情况。脚本结束时打印本次报告目录。

```bash
ls -dt runtime/perf-only-* | head -1
```

采样路径另有独立入口。

```bash
bash sampling-performance.sh
```

R10 的首 token 延迟取决于是否命中主存、命中多少以及主存到 GPU 的传输耗时。本包没有 R10 目标机 TPS、实际 512K 回读延迟或六小时驻留率的测量。
