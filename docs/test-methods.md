# R10 测试入口

模型健康就绪时开放 8005。以下命令由部署者按需执行。

| 命令 | 用途 |
| --- | --- |
| bash performance.sh | thinking off/high，单发解码、TTFT、C32 聚合吞吐、请求 P95 及诊断 |
| bash sampling-performance.sh | temperature 0.6、top_p 0.95 的独立性能对照 |
| bash tools-test.sh | 官方工具调用的流式行为与参数完整性 |
| bash quality.sh | 质量测试，参数见 scripts/quality_suite.py |
| bash acceptance.sh --label R10 --baseline /state/quality-R9.json | 配对模型质量、工具和 512K；先将对应 R9 报告放入 runtime |

查看主存回读可使用 runtime/host-kv-status.json 的 restored_rows 和引擎的 host 来源计数。比较两轮时保留相同的历史消息、工具定义、模型配置和采样参数，分别记录 hit tokens 和首 token 延迟。
