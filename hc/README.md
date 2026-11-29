# HC 融合内核与调试代码

这里是 G292 上 v0.3 使用的两个 Triton 内核、配置补丁和调试脚本。适用模型为 Swift Flash-Next，对应 HC 分支数 4、低秩维度 320、隐藏维度 2,560。候选路径用于 SM75 上单 token 的 FP16 解码，其他形状回退到该构建的原算子。

| 文件 | 用途 |
|---|---|
| [hc_fusion.py](hc_fusion.py) | 融合下投影和缩放 SiLU，保留原有 FP16 舍入点、注入分支和填充行。 |
| [hc_up_fusion.py](hc_up_fusion.py) | 融合上投影和四个隐藏状态分支的加权混合。发布版使用每组 4 行、4 个 warp。 |
| [patch_hc.py](patch_hc.py) | 校验三份上游文件的 SHA-256，向模型的两处 HC 调用路径接入融合内核。 |
| [bench_hc_fusion.py](bench_hc_fusion.py) · [bench_hc_up.py](bench_hc_up.py) | 轮换真实层权重，先逐位核对 FP16 结果，再以 CUDA Graph 和 CUDA event 做交替计时。 |
| [analyze_trace.py](analyze_trace.py) · [test_analyze_trace.py](test_analyze_trace.py) | 分析八个 rank 的 Kineto trace；测试覆盖活动区间重叠、图重放边界和缺少调度标记的情况。 |

### 运行微基准

需要 Tesla T10、与本例匹配的定制 SM75 vLLM、PyTorch、Triton、safetensors，以及相应的 Swift safetensors 权重。微基准在**原始基础镜像**里执行，将本目录作为工作目录，并让容器能读取模型。基础镜像应提供 `vllm.models.qwen4_exp.nvidia.hc_gemv_next` 和 `vllm.models.qwen4_exp.nvidia.ops.hc`；仅核对 vLLM 版本号不能确定兼容。

```sh
python3 bench_hc_fusion.py --model "$MODEL_DIR" --output down.json
python3 bench_hc_up.py --model "$MODEL_DIR" --output up.json
```

`MODEL_DIR` 指向含 `model.safetensors.index.json` 的模型目录。输出路径应使用新文件名。在下投影的两组形状、上投影的 `rows=4, warps=4` 一行查看 `bit_mismatches`、`original_us` 和 `fused_us`。本例选定配置共检查 102,912 个 FP16 输出，差异数为 0。微基准数据与完整模型 A/B/A 结果见[主文](../README.md)。

### 在独立镜像中应用

从本目录构建，`BASE_IMAGE` 填入已有的兼容 SM75 vLLM 基础镜像名或摘要。

```sh
docker build --build-arg BASE_IMAGE="$BASE_IMAGE" -t swift-hc-sm75:review .
```

[Dockerfile](Dockerfile) 继承基础镜像的入口。补丁会检查原文件再生成新模块，构建阶段还会核对生成文件及两个内核的 SHA-256。启动时沿用原模型的 TP8 参数，确认 worker 收到 `VLLM_SM75_QWEN38_HC_GEMV=1` 和 `G292_HC_FUSION=1`。发出真实单 token 解码请求后，逐 rank 查找 `G292_HC_FUSED_DOWN_ACTIVE` 和 `G292_HC_FUSED_UP_ACTIVE`。在同一镜像中将 `G292_HC_FUSION` 设为 `0` 并重新启动引擎，可复测原路径。

### 分析八卡 trace

这一步只需 Python 标准库。每个场景单独放一个目录，文件按 `rank0.trace.json.gz` 到 `rank7.trace.json.gz` 命名，也可使用未压缩的 JSON。

```sh
python3 -m unittest -v test_analyze_trace
python3 analyze_trace.py traces/c1 --scenario c1 --output c1-summary.json
```

其他场景取值为 `c4`、`prefill`。先检查输出中的 `missing_ranks` 和图重放关联情况，再比较各卡的步间隔及内核耗时。正式报告吞吐时关闭 profiler。

### 上游来源

投影参考实现来自 VLLM-SM75 的 `hc_gemv_next.py`；SiLU 和四分支混合的计算语义来自该模型的 vLLM HC 实现。vLLM 源文件署名为 Copyright contributors to the vLLM project。这里的修改包括在 B1 下投影保留 FP16 舍入并融合激活，以及在上投影融合四分支加权混合。适配器在构建时修改本地基础镜像中的模块，并保留其原文件头。[上游 GEMV 源文件](https://github.com/fishensw/VLLM-SM75/blob/v0.1.7-beta2/docker/next/overlay/vllm/models/qwen4_exp/nvidia/hc_gemv_next.py) · [上游 Apache-2.0 许可证](Apache-2.0.txt)
