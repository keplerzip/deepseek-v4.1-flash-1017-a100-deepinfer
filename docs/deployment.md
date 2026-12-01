# 从 R9 切换到 R10

下面按 poweruser 现有目录组织。先将完整包复制到 /ai/services/deepseek-v4.1-flash-1017-a100-deepinfer-r10；R9 可以在解压和导入镜像期间继续运行。若 R9 曾解压到其他目录，调整 OLD。

```bash
bash <<'BASH'
set -euo pipefail
BASE=/ai/services/deepseek-v4.1-flash-1017-a100-deepinfer-r10
OLD=/ai/services/deepseek-v4.1-flash-1017-a100-deepinfer-r9/deepseek-v4.1-flash-1017-a100-deepinfer-r9
NEW="$BASE/deepseek-v4.1-flash-1017-a100-deepinfer-r10"
cd "$BASE"
tar -xzf DeepSeek-Flash-1017-A100-DeepInfer-20261201-R10-runtime.tar.gz
if [[ -s "$OLD/runtime/model.path" ]]; then
  WEIGHTS=$(cat "$OLD/runtime/model.path")
else
  WEIGHTS=$(realpath -e -- "$OLD/models/DeepSeek-V4.1-Flash-1017")
fi
WEIGHTS=$(realpath -e -- "$WEIGHTS")
LINK="$NEW/models/DeepSeek-V4.1-Flash-1017"
if [[ ! -e "$LINK" && ! -L "$LINK" ]]; then
  ln -s -- "$WEIGHTS" "$LINK"
fi
[[ "$(realpath -e -- "$LINK")" == "$WEIGHTS" ]]
bash "$NEW/install.sh"
bash "$OLD/stop.sh"
bash "$NEW/start.sh"
BASH
```

出现 Ready 后，访问原有 API 地址即可。默认使用 8005，API 模型名 DeepSeek-Flash。R10 使用自己的容器名和运行目录。

```bash
cd /ai/services/deepseek-v4.1-flash-1017-a100-deepinfer-r10/deepseek-v4.1-flash-1017-a100-deepinfer-r10
bash status.sh
curl -fsS http://127.0.0.1:8005/v1/models
cat runtime/host-kv-plan.json runtime/host-kv-status.json
docker logs --tail 80 -f dsv411017-deepinfer-r10-engine
```

## 切回 R9

```bash
bash <<'BASH'
set -euo pipefail
NEW=/ai/services/deepseek-v4.1-flash-1017-a100-deepinfer-r10/deepseek-v4.1-flash-1017-a100-deepinfer-r10
OLD=/ai/services/deepseek-v4.1-flash-1017-a100-deepinfer-r9/deepseek-v4.1-flash-1017-a100-deepinfer-r9
WEIGHTS=$(cat "$NEW/runtime/model.path")
bash "$NEW/stop.sh"
bash "$OLD/start.sh" --model-dir "$WEIGHTS"
BASH
```

stop.sh 按安装目录和 owner 标签操作自己的容器。若旧部署仍占用这 8 张卡或监听端口，R10 会在加载前给出提示。
