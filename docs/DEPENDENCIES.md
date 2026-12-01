# 离线运行依赖

images/runtime-image.tar 已包含启动所需的所有 Linux 用户态运行库。install.sh 使用本地 docker load。目标机使用现有 Docker、NVIDIA 驱动和容器运行工具；模型复用已有官方 1017 权重。

vendor/r8-wheels 与 vendor/wheels 携带原有离线 Python 包。vLLM 基础 wheel 固定 ace415c06，标记 0.34.0rc1.dev253+gace415c06，Python 3.12、PyTorch 2.14.0、deepseek-recipe 0.2.0。R10 主存池仅使用 Linux 内存文件及 Python 标准库，通过镜像内已有的 vLLM 传输接口工作。预编译的原生库和 SM80 构建产物随包提供；模型加载时仍会按实际形状完成必要的 JIT 和图初始化。
