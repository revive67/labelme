# tiny_demo：离线联调与验收用确定性 ONNX 模型

本目录的 `encoder.onnx` / `decoder.onnx` 是课程实践最终版的**测试与演示模型**，不是语义分割大模型。
它用固定的几何规则响应交互提示，适合在没有真实 SAM 权重、没有网络的环境下验证完整链路：

- 点提示（标签 1）：在提示点附近生成一个正方形候选掩膜；
- 框提示（标签 2/3 的两个角点）：在矩形框中心附近生成正方形候选掩膜；
- `auto_prompt: grid`：对 4×4 网格逐点推理并合并，用于批量预标注流程测试。

安装到本地模型目录的方法（Windows PowerShell）：

```powershell
New-Item -ItemType Directory -Force "$HOME\.labelme\models" | Out-Null
Copy-Item -Recurse -Force "examples\ai_models\tiny_demo" "$HOME\.labelme\models\tiny_demo"
```

模型文件由 `scripts/generate_tiny_demo_model.py` 生成；重新生成需要安装开发依赖中的 `onnx`：

```bash
python scripts/generate_tiny_demo_model.py
```

部署真实模型时，请保持同样的目录约定：`~/.labelme/models/<模型名>/manifest.json` 加上其引用的 ONNX 文件。
manifest 的必备字段为 `name`、`type`、`encoder`、`decoder`、`input_size`、`prompt_types`；
可选字段包括 `threshold`、`score_threshold`、`auto_prompt`（`grid` / `full` / `null`）、`grid_size`、
`mean`（3 个数）、`std`（3 个数）。编码器输入为 NCHW 浮点图像，默认先长边等比缩放到 `input_size`
并补零到正方形；解码器需要接受 `image_embeddings` 及 `point_coords` / `point_labels` 等提示输入，
输出掩膜与可选得分（支持标准 SAM ONNX 导出常见的 `masks` / `iou_predictions` 命名）。
