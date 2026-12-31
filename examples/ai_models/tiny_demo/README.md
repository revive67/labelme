# tiny_demo：离线联调与验收用确定性 ONNX 模型

本目录的 `encoder.onnx` / `decoder.onnx` 是课程实践最终版的**测试与演示模型**，不是语义分割大模型。
它用固定的几何规则响应交互提示，适合在没有真实 SAM 权重、没有网络的环境下验证完整链路：

- 点提示（标签 1）：在提示点附近生成一个正方形候选掩膜；
- 框提示（标签 2/3 的两个角点）：在矩形框中心附近生成正方形候选掩膜；
- `auto_prompt: grid`：对 4×4 网格逐点推理并合并，用于批量预标注流程测试。

`tiny_demo` 仅按前景点和框角点的均值确定中心，忽略背景点；单独添加背景点不会排除误检区域。
要验证背景点修正效果，请使用确实处理负提示的模型。此示例的固定得分 `0.95` 也不代表分割精度。

安装到本地模型目录的方法（Windows PowerShell）：

```powershell
New-Item -ItemType Directory -Force "$HOME\.labelme\models" | Out-Null
Copy-Item -Recurse -Force "examples\ai_models\tiny_demo" "$HOME\.labelme\models"
```

模型文件由 `scripts/generate_tiny_demo_model.py` 生成；重新生成需要安装开发依赖中的 `onnx`：

```bash
python scripts/generate_tiny_demo_model.py
```

部署真实模型时，请保持同样的目录约定：`~/.labelme/models/<模型名>/manifest.json` 加上其引用的 ONNX 文件。
manifest 的必备字段为 `name`、`type`、`encoder`、`decoder`、`input_size`、`prompt_types`；
可选字段包括 `threshold`、`score_threshold`、`auto_prompt`（`grid` / `full` / `null`）、`grid_size`、
`mean`（3 个数）、`std`（3 个数）。`type: sam_onnx` 的接口约定如下：

- 编码器输入为 NCHW 浮点图像。先将长边等比缩放到 `input_size`，按 `(RGB / 255 - mean) / std` 归一化，再在右侧或底部补零到正方形。
- 解码器接收 `image_embeddings`、`point_coords`、`point_labels` 等输入。界面和 JSON 用 `1/-1` 表示前景/背景，传给 SAM 时改为 `1/0`；框角点为 `2/3`，`-1` 仅用于填充。动态点数且无框时追加一个填充点。
- 解码器浮点 `masks` 按 logits 处理；若模型已输出概率，输出名请包含 `prob`（如 `mask_probs`）。可选得分 `iou_predictions` 用于选择最高分候选，低于 `score_threshold` 时返回空掩膜。
- 优先使用原图尺寸的 `masks`；仅有低分辨率正方形输出时，先还原到输入尺寸、去除补边，再缩放到原图。非正方形输出视为已去补边。`threshold` 是概率阈值（默认 `0.5`，相当于 logits 大于 `0`）。
