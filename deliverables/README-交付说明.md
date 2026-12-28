# labelme 最终交付说明

- 项目：labelme（图像标注工具），个人实践项目最终交付
- 作者：202426204040 熊福霖
- 日期：2026-12-28
- 代码版本：labelme v5.2.1 基线（b68871f）+ AI 辅助标注模块（提交 c3c75705d9b768cd1e3f4e5c6ccb9c2cfda042d5）
- 个人 Fork：https://github.com/revive67/labelme

## 上传学习通的三份核心材料

1. `202426204040熊福霖-labelme最终源码包.zip`：最终源码包（顶层目录 labelme-5.2.1-ai，含源码、36 项 AI 测试、原有测试、tiny_demo 演示模型与脚本；已预先展开 Windows 测试夹具，可直接运行测试）。
2. `202426204040熊福霖-软件测试报告.docx`（同名 PDF 可一并上传或作为预览版）：18 页，含测试环境、36+16 项实测结果、AC 验收对照、NFR 对照、缺陷记录与限制说明。
3. `202426204040熊福霖-软件用户手册.docx`（同名 PDF 可一并上传或作为预览版）：19 页，含安装、手动标注、模型准备、交互式 AI 标注、批量预标注、配置与常见问题。

## 已完成的验证

- 从最终源码 zip 重新解压到独立目录后运行完整测试套件：52 passed, 1 warning（上游测试函数返回窗口对象提示，不是失败）；源码导入路径确认来自解压目录。
- AI 模块专项测试：36 passed；含真实主窗口点击→预览→接受→保存→撤销、框选提示、批量对话框与 JSON 兼容性测试。
- 带 ai_* 字段的 JSON 已由未修改的 v5.2.1 LabelFile 成功读取，labelme_json_to_dataset 导出成功。
- 原版前三阶段文档未做任何改动。

## 源码包与演示模型说明

源码包不包含 .venv 与真实 SAM 权重。`examples/ai_models/tiny_demo` 是确定性 ONNX 演示/测试模型（点/框提示附近生成方形掩膜），用于离线验证完整 AI 链路；真实语义分割需按用户手册 4.2 节 manifest 约定放置兼容 ONNX 模型。

## GitHub 仓库

最终源代码、测试、演示模型与最终交付文档已提交到 https://github.com/revive67/labelme （最终代码提交 c3c7570；交付文档位于仓库 `deliverables/` 目录）。

## 文件校验

见同目录 `SHA256SUMS.txt`。其中最终源码包校验值：

- SHA-256：`2ab9bf2f3380e54261b60fa81b9c09f668e052ae739ff115f2a050471fe6cba5`
- 大小：14,023,120 字节；276 个文件；ZIP 完整性检查通过。

`assets/` 为生成用户手册/测试报告所用的 Windows 实机截图（manual_main.png、manual_ai_preview.png、manual_ai_batch.png）。