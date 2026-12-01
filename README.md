# DeepSeek-Flash 1017 · 8×A100 · R10

R10 为 1017 增加主存 KV。多轮对话在显存前缀被逐出后，仍有机会从主存恢复相同的历史前缀，缩短下一轮的首 token 等待时间。

| 运行项 | 配置 |
| --- | --- |
| 模型和上下文 | DeepSeek-V4.1-Flash-1017，最大 524288 token，C32 |
| 引擎 | R9 的 SM80 计算路径，TP8 / PP1 / DP1，显存利用率 0.94，DSpark k5 |
| 主存 KV | 整机上限 768 GiB。默认最多 32 GiB 传输缓冲 + 736 GiB 按需缓存 |
| 主存预留 | 500 GiB 的 MemAvailable 目标，另设 8 GiB 波动余量 |
| 连接 | http://127.0.0.1:8005/v1，模型名 DeepSeek-Flash。Docker 网桥访问策略沿用 R9 |
| 工具协议 | 官方 deepseek-recipe 0.2.0，支持 Responses、Chat Completions、Anthropic Messages 和流式工具调用 |

## 启动

在解压后的 R10 目录执行。权重软链接沿用 1017 的原目录。

```bash
bash install.sh
ln -s /实际的/DeepSeek-V4.1-Flash-1017 models/DeepSeek-V4.1-Flash-1017
bash start.sh
```

已有软链接可直接启动。也可以执行 `bash start.sh --model-dir /实际的/DeepSeek-V4.1-Flash-1017`。启动日志出现 `Ready: http://127.0.0.1:8005/v1` 后即可使用。R9 在线时请从 R9 原目录停止它。[R9 切换到 R10 的完整命令](docs/deployment.md)

## 查看主存 KV

```bash
cat runtime/host-kv-plan.json runtime/host-kv-status.json
```

`ACTIVE` 表示主存缓存已初始化。`written_rows` 是向大容量主存池写入的行数，`restored_rows` 是从该池读回传输缓冲的行数，`bulk_allocated_bytes` 是 Linux 为缓存数据分配的字节数。新服务从零开始，缓存逐渐增长。[预算、回读和回收](docs/host-kv.md)

## 测试

```bash
bash performance.sh
```

性能测试沿用 R9 单发与 C32 口径，运行时 API 持续开放。工具调用、质量和 512K 测试另行执行。R10 当前验证覆盖离线镜像、缓存读写和协议回归，目标机实测数据待产生。[测试方法](docs/test-methods.md)

## 本次更新

- 1017 混合 KV 组按引擎原生布局做主存存取，启用每 1024 token 的滑窗前缀检查点。
- 当多条请求争用 prefill 时，调度器按剩余预算给长请求分块。单独运行的长请求可以使用全部 8192 token 的批预算。
- 更新精确 top-p 的候选集判定和 Triton 指针对齐分派。视觉预处理改用 gather 汇集图像行与分隔符。[采样改动](https://github.com/vllm-project/vllm/pull/66792) · [视觉改动](https://github.com/vllm-project/vllm/pull/70067)

离线包包含 Docker 镜像、原生运行库、离线 wheels、适配源码及测试。模型权重复用已有目录。[依赖](docs/DEPENDENCIES.md) · [致谢](ACKNOWLEDGMENTS.md)
