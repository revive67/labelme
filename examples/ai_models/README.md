# AI 模型示例

- [color_demo](color_demo/README.md)：按颜色距离区分前景、背景，附双目标样图。用于复现补点前后的掩膜差异。
- [tiny_demo](tiny_demo/README.md)：按几何规则返回方形，验证点、框、缓存和批处理；不根据图片语义或背景点分割。

从源码根目录按[主说明](../../README.md)安装并复制两个目录到 `~/.labelme/models/`。如果本机已有同名自定义模型，请先备份。也可以在 `~/.labelmerc` 中将 `ai.model_dir` 设为本目录的绝对路径（Windows 建议用正斜杠）。真实 SAM 权重不随包分发，接入约定见 tiny_demo 说明。

开发验证（已安装 `.[ai]`，Windows PowerShell）：

```powershell
.\.venv\Scripts\python.exe -m pip install pytest pytest-qt
$env:QT_QPA_PLATFORM = 'offscreen'
.\.venv\Scripts\python.exe -m pytest -q -s tests/labelme_tests/ai_tests/test_ai_examples.py
# 仅在 Windows 克隆仓库且未启用符号链接时，在独立副本中展开基线夹具；交付 ZIP 已展开。
.\.venv\Scripts\python.exe scripts/materialize_test_fixtures.py
.\.venv\Scripts\python.exe -m pytest -q
```
