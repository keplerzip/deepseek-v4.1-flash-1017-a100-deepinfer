# R10 更新记录

- 从 R9 出发加入主存 KV、整机预留、短读短写恢复、内存压力回收以及 1024 token 前缀检查点。
- 对 1017 的原生 CPU 暂存区使用容器私有 tmpfs，并按完整 TP 行限制 CUDA 注册分段大小。
- 启用并发长 prefill 的自适应分块。
- 合入 vLLM #66792 中针对精确 nucleus 和缓存 launch 对齐的两项修复，以及 #70067 的视觉 gather 改动。

代码来源和固定提交见 SOURCE-PROVENANCE.json，离线验证见 validation/BUILD-VALIDATION.json。
