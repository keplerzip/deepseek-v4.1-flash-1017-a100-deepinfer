# 离线验证范围

validation/BUILD-VALIDATION.json 是本包的验证记录。测试使用内置的 vLLM 多级缓存管理器、真实 Linux memfd、TP8 主存视图、官方 recipe 和模拟生成数据。覆盖缓存写入、主存回读、逐出、竞争、内存预留、短读短写、模型加载参数以及既有协议和网络用例。

SM80 采样算子已交叉编译为 PTX/CUBIN，近似并列的 top-p 回归用例也在 Triton CPU 解释器上与全量排序结果比较。真实 A100 DMA、满 768 GiB、实际 512K 会话、模型质量与 R10 单发/C32 性能尚待目标机实测。
