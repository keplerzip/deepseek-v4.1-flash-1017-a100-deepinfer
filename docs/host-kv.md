# 1017 主存 KV

一次完整命中要求新请求携带与历史相同的 token 前缀、缓存命名空间和模态输入。若客户端改写系统消息、工具定义或旧消息，命中会在首个不同的块处停止。服务重启会释放缓存。运行期间采用 LRU 淘汰，六小时前的历史能否命中取决于这段时间内的流量和内存压力。

## 容量

768 GiB 是 8 张卡共享的缓存预算。默认最多 32 GiB 用作 CPU 与 GPU 的传输缓冲，另有 736 GiB 的私有 Linux memfd 用来保留 KV。缓冲在引擎容器的独立 tmpfs 中，注册时沿完整行切分，每段以 256 MiB 为目标上限。若单行超过该大小，整行作为一段。memfd 随写入占用页，内核可按系统的 swap 策略管理这些页。缓存没有持久化副本。

加载前按 Linux MemAvailable 和容器内存限额计算计划。权重加载后的 KV 初始化阶段再确定实际可分配量，所有 rank 和调度器使用同一结果。缓存以 500 GiB 可用主存为预留目标，并预留 8 GiB 波动余量。接近预留线时暂停新增分配，回收较久未使用且没有读者的行。其他进程同时大量申请主存时，整机可用量可能短暂下穿目标。若预算连一个完整的中转行都容纳不了，引擎使用零主存缓存槽并继续推理。

```bash
cat runtime/host-kv-plan.json
cat runtime/host-kv-status.json
```

| 状态字段 | 含义 |
| --- | --- |
| status | INITIALIZING 为初始化中，ACTIVE 为运行中，DISABLED 为启动计划关闭，DISABLED_FOR_RESERVE 为加载后预算不足 |
| staging_bytes / bulk_limit_bytes | 运行时实际传输缓冲字节数 / 主存池字节上限 |
| bulk_allocated_bytes | memfd 已分配的数据页字节数，可与上限相差很大 |
| written_rows / restored_rows | 已完整写入池 / 已从池完整读回一级缓冲的行数。一个请求可以包含多行 |
| evicted_rows / pressure_evicted_rows | 因容量复用 / 主存压力而逐出的行数 |
| skipped_rows / io_errors | 受预算限制等原因跳过的写入 / 底层 I/O 错误数 |

主存读取计数证明发生了实际回读。请求最终是否利用这些数据，还可以结合引擎的 host 来源 prompt token 计数与本次请求的首 token 延迟判断。只看到 GPU 前缀命中或状态 ACTIVE 时，还没有证明一次主存复用。

## 数据路径

R10 使用 vLLM 自带的 OffloadingConnector 和 TieringOffloadingSpec。GPU 到 CPU 的传输保留原生对齐、TP 协调和完成事件，二级存储按完整行读写 memfd。就绪键带有内容前缀哈希与缓存组编号。短写不能发布新键，短读会作废该键，正在回读的行受保护。引擎采用失败重算策略。显式清除缓存后，旧键随之失效。

每个缓存组以 8 个物理块为一个传输单元，组间可以有不同的 token 块长。引擎从可做前缀缓存的组推导哈希粒度，压缩器的临时环形状态由模型自身管理。每 1024 token 的检查点提高了滑窗历史边界可复用的机会。主存对命中历史前缀的首 token 等待时间最有帮助；冷请求仍需要 prefill，高并发搬运和中转空间也会影响收益。

## 调整容量

默认启动即可启用。要做对照，应先用本目录的 stop.sh 停止 R10，再执行下列任一命令。Engram 参数表沿用 R9 的主存配置。

```bash
bash start.sh --cpu-kv-gib 512
# 或做 GPU 前缀缓存对照
bash start.sh --cpu-kv-gib 0
```
