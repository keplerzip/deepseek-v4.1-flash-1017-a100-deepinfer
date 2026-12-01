# 连接和工具调用

API 模型名 DeepSeek-Flash，本机入口 http://127.0.0.1:8005/v1。Docker 网桥来源 ACL、默认关闭 API key、前端到引擎的 Unix socket、以及可选的请求优先级头均沿用 R9。

DeepSeek 官方 deepseek-recipe 0.2.0 和原始 server-py 负责协议转换、消息编码和工具解析。服务支持 Responses、Chat Completions、Anthropic Messages 和 SSE。引擎侧沿用 R9 的输出完整性、finish 语义和 token usage 处理。已对官方协议源码、适配器和网络入口做字节比对，实际 agent 在目标机上的工具成功率仍待测量。
