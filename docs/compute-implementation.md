# R10 计算和缓存路径

模型、量化、TP8/PP1、原生 SM80 专化和 DSpark k5 来自冻结的 R9。显存利用率 0.94，C32，最大上下文 524288，decode 使用原有 CUDA Graph 配置。预填充分块预算仍为 8192，当有竞争时以 2048 和每个活跃请求可分得的预算共同决定长 prefill 上限。

NVFP4 MLA KV 和 MXFP4 索引格式沿用 R9。主存缓存按原生物理行传输，保留组标识和 packed BLHNC 布局。视图使用 vLLM 的统一布局元数据，二级缓存处理已完成写入的原始字节。Engram 参数表继续按 R9 的 cpu_offload 设置加载。

采样更新纠正 top-p 候选精化不足的情形，缓存的快速 launch 仅用于指针对齐组合匹配的请求。视觉更新将图像行与分隔符的组装改为按索引 gather，覆盖 eager 与批量组装路径。本次交付沿用 vLLM 的 SM80 indexer；SGLang 的独立 paged-indexer 微基准缺少对应本引擎 DSpark 分组路径的验证。
