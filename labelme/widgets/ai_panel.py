import os.path as osp

from qtpy import QtCore
from qtpy import QtWidgets

from labelme.ai.batch import BatchAnnotator
from labelme.ai.models import AiState


class AiPanel(QtWidgets.QWidget):
    """Left-side AI assistant controls."""

    aiModeToggled = QtCore.Signal(bool)
    modelChanged = QtCore.Signal(str)
    promptModeChanged = QtCore.Signal(str)
    acceptClicked = QtCore.Signal()
    discardClicked = QtCore.Signal()
    clearClicked = QtCore.Signal()
    batchClicked = QtCore.Signal()

    def __init__(self, parent=None):
        super(AiPanel, self).__init__(parent)
        self.setObjectName("AiPanel")
        self._models = []
        self._mode_on = False
        self._state = AiState.IDLE.value
        self._updating = False
        self._batch_text = None

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        title = QtWidgets.QLabel("AI 辅助标注")
        font = title.font()
        font.setBold(True)
        title.setFont(font)
        layout.addWidget(title)

        self.modeButton = QtWidgets.QPushButton("AI 标注")
        self.modeButton.setObjectName("aiModeButton")
        self.modeButton.setCheckable(True)
        self.modeButton.setToolTip("开启/关闭 AI 辅助标注模式")
        self.modeButton.toggled.connect(self._on_mode_toggled)
        layout.addWidget(self.modeButton)

        model_label = QtWidgets.QLabel("模型")
        layout.addWidget(model_label)
        self.modelCombo = QtWidgets.QComboBox()
        self.modelCombo.setObjectName("aiModelCombo")
        self.modelCombo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToContents
        )
        self.modelCombo.setMinimumWidth(140)
        self.modelCombo.currentTextChanged.connect(self._on_model_changed)
        layout.addWidget(self.modelCombo)

        prompt_row = QtWidgets.QHBoxLayout()
        prompt_row.setSpacing(2)
        self.promptButtons = {}
        self.promptGroup = QtWidgets.QButtonGroup(self)
        self.promptGroup.setExclusive(True)
        specs = (
            ("foreground", "前景", "前景点：点击目标内部", "aiForegroundButton"),
            ("background", "背景", "背景点：点击需要排除的区域", "aiBackgroundButton"),
            ("box", "矩形", "矩形框：在目标周围拖拽", "aiBoxButton"),
        )
        for mode, text, tip, obj_name in specs:
            button = QtWidgets.QPushButton(text)
            button.setObjectName(obj_name)
            button.setCheckable(True)
            button.setToolTip(tip)
            button.clicked.connect(
                lambda checked, m=mode: self.promptModeChanged.emit(m)
                if checked
                else None
            )
            self.promptGroup.addButton(button)
            self.promptButtons[mode] = button
            prompt_row.addWidget(button)
        self.promptButtons["foreground"].setChecked(True)
        layout.addLayout(prompt_row)

        action_row = QtWidgets.QHBoxLayout()
        action_row.setSpacing(2)
        self.acceptButton = QtWidgets.QPushButton("接受")
        self.acceptButton.setObjectName("aiAcceptButton")
        self.acceptButton.setToolTip("接受当前掩膜预览（Enter）")
        self.acceptButton.clicked.connect(self.acceptClicked.emit)
        self.discardButton = QtWidgets.QPushButton("放弃")
        self.discardButton.setObjectName("aiDiscardButton")
        self.discardButton.setToolTip("放弃当前掩膜预览，保留提示（Esc）")
        self.discardButton.clicked.connect(self.discardClicked.emit)
        self.clearButton = QtWidgets.QPushButton("清除")
        self.clearButton.setObjectName("aiClearButton")
        self.clearButton.setToolTip("清除全部提示和预览")
        self.clearButton.clicked.connect(self.clearClicked.emit)
        for button in (
            self.acceptButton,
            self.discardButton,
            self.clearButton,
        ):
            action_row.addWidget(button)
        layout.addLayout(action_row)

        self.batchButton = QtWidgets.QPushButton("批量预标注…")
        self.batchButton.setObjectName("aiBatchButton")
        self.batchButton.setToolTip("对目录中的图片批量生成初始标注 JSON")
        self.batchButton.clicked.connect(self.batchClicked.emit)
        layout.addWidget(self.batchButton)

        self.statusLabel = QtWidgets.QLabel("未开启")
        self.statusLabel.setObjectName("aiStatusLabel")
        self.statusLabel.setWordWrap(True)
        layout.addWidget(self.statusLabel)

        self.progressBar = QtWidgets.QProgressBar()
        self.progressBar.setObjectName("aiProgressBar")
        self.progressBar.setVisible(False)
        layout.addWidget(self.progressBar)
        layout.addStretch(1)
        self._update_controls()

    def set_models(self, models, current=None):
        self._models = list(models)
        self._updating = True
        self.modelCombo.blockSignals(True)
        self.modelCombo.clear()
        if self._models:
            for spec in self._models:
                tip = "{} | 输入尺寸 {} | 提示类型 {} | 自动提示 {}".format(
                    spec.name,
                    spec.input_size,
                    "/".join(spec.prompt_types),
                    spec.auto_prompt or "无",
                )
                self.modelCombo.addItem(spec.name, spec.name)
                self.modelCombo.setItemData(
                    self.modelCombo.count() - 1,
                    tip,
                    QtCore.Qt.ToolTipRole,
                )
            idx = 0
            if current:
                found = self.modelCombo.findText(current)
                if found >= 0:
                    idx = found
            self.modelCombo.setCurrentIndex(idx)
            self.modelCombo.setToolTip(self.modelCombo.itemData(
                idx, QtCore.Qt.ToolTipRole
            ) or "")
        else:
            self.modelCombo.addItem("未找到模型", None)
            self.modelCombo.setToolTip(
                "请将模型目录放入 ~/.labelme/models，详见用户手册"
            )
        self.modelCombo.blockSignals(False)
        self._updating = False
        self.modelCombo.setEnabled(bool(self._models) and not self._mode_on)
        if self._mode_on and self._models:
            self.modelCombo.setEnabled(True)
        self._update_controls()

    def current_model_name(self):
        data = self.modelCombo.currentData()
        return None if data is None else str(data)

    def set_mode(self, on):
        self._mode_on = bool(on)
        self.modeButton.blockSignals(True)
        self.modeButton.setChecked(self._mode_on)
        self.modeButton.blockSignals(False)
        self.modelCombo.setEnabled(bool(self._models))
        self._update_controls()

    def set_state(self, state):
        if isinstance(state, AiState):
            state = state.value
        self._state = str(state)
        self._update_controls()

    def set_prompt_mode(self, mode):
        button = self.promptButtons.get(mode)
        if button is not None and not button.isChecked():
            button.setChecked(True)

    def set_progress(self, done, total, text=""):
        if total and total > 0:
            self.progressBar.setVisible(True)
            self.progressBar.setRange(0, int(total))
            self.progressBar.setValue(int(done))
            self._batch_text = "批量预标注：{}/{} {}".format(
                int(done), int(total), text or ""
            ).strip()
        else:
            self.progressBar.setVisible(False)
            self._batch_text = None
        self._update_controls()

    def _on_mode_toggled(self, checked):
        self.aiModeToggled.emit(bool(checked))

    def _on_model_changed(self, name):
        if self._updating:
            return
        if name and self.modelCombo.currentData() is not None:
            self.modelChanged.emit(name)

    def _update_controls(self):
        has_models = bool(self._models)
        self.modeButton.setEnabled(True)
        self.modelCombo.setEnabled(has_models)
        for button in self.promptButtons.values():
            button.setEnabled(self._mode_on and has_models)
        is_preview = self._state == AiState.PREVIEW.value
        self.acceptButton.setEnabled(self._mode_on and is_preview)
        self.discardButton.setEnabled(
            self._mode_on
            and self._state in (AiState.PREVIEW.value, AiState.INFERRING.value)
        )
        self.clearButton.setEnabled(self._mode_on)
        self.batchButton.setEnabled(has_models)
        if self._batch_text:
            self.statusLabel.setText(self._batch_text)
            return
        if not has_models:
            text = "未找到可用模型（请查看用户手册）"
        elif self._state == AiState.PROMPTING.value:
            text = "AI 已就绪：点击图像添加提示"
        elif self._state == AiState.INFERRING.value:
            text = "推理中…（界面可继续操作）"
        elif self._state == AiState.PREVIEW.value:
            text = "预览就绪：接受（Enter）或放弃（Esc）"
        elif self._state == AiState.ERROR.value:
            text = "发生错误，已回到手动标注"
        else:
            text = "未开启"
        self.statusLabel.setText(text)


class BatchDialog(QtWidgets.QDialog):
    """Directory pre-annotation dialog with a background worker."""

    def __init__(self, parent=None, config=None, models=None):
        super(BatchDialog, self).__init__(parent)
        self.setObjectName("AiBatchDialog")
        self.setWindowTitle("AI 批量预标注")
        self.resize(620, 460)
        self._config = config or {}
        self._ai_cfg = dict(self._config.get("ai") or {})
        self._models = list(models or [])
        self._thread = None
        self._worker = None
        self._running = False
        self._close_pending = False

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        input_row = QtWidgets.QHBoxLayout()
        self.inputEdit = QtWidgets.QLineEdit()
        self.inputEdit.setObjectName("aiBatchInputDir")
        self.inputEdit.setPlaceholderText("选择包含待标注图片的目录")
        input_browse = QtWidgets.QPushButton("浏览…")
        input_browse.clicked.connect(self._browse_input)
        input_row.addWidget(self.inputEdit)
        input_row.addWidget(input_browse)
        form.addRow("输入目录", input_row)

        output_row = QtWidgets.QHBoxLayout()
        self.outputEdit = QtWidgets.QLineEdit()
        self.outputEdit.setObjectName("aiBatchOutputDir")
        self.outputEdit.setPlaceholderText("留空则保存到输入目录")
        output_browse = QtWidgets.QPushButton("浏览…")
        output_browse.clicked.connect(self._browse_output)
        output_row.addWidget(self.outputEdit)
        output_row.addWidget(output_browse)
        form.addRow("输出目录", output_row)

        self.modelCombo = QtWidgets.QComboBox()
        self.modelCombo.setObjectName("aiBatchModelCombo")
        if self._models:
            for spec in self._models:
                self.modelCombo.addItem(spec.name, spec.name)
                self.modelCombo.setItemData(
                    self.modelCombo.count() - 1,
                    "自动提示策略：{}".format(spec.auto_prompt or "无"),
                    QtCore.Qt.ToolTipRole,
                )
        else:
            self.modelCombo.addItem("未找到模型", None)
        form.addRow("模型", self.modelCombo)

        self.skipCheck = QtWidgets.QCheckBox("跳过已有同名 JSON 的图片")
        self.skipCheck.setObjectName("aiBatchSkipExisting")
        self.skipCheck.setChecked(
            bool(self._ai_cfg.get("keep_existing", True))
        )
        form.addRow("", self.skipCheck)
        layout.addLayout(form)

        note = QtWidgets.QLabel(
            "模型需在 manifest.json 中声明 auto_prompt（例如 grid），"
            "生成结果为同名 JSON，可在 labelme 中继续复核修改。"
        )
        note.setWordWrap(True)
        layout.addWidget(note)

        button_row = QtWidgets.QHBoxLayout()
        self.startButton = QtWidgets.QPushButton("开始")
        self.startButton.setObjectName("aiBatchStartButton")
        self.startButton.clicked.connect(self._start)
        self.cancelButton = QtWidgets.QPushButton("取消任务")
        self.cancelButton.setObjectName("aiBatchCancelButton")
        self.cancelButton.setEnabled(False)
        self.cancelButton.clicked.connect(self._cancel)
        self.closeButton = QtWidgets.QPushButton("关闭")
        self.closeButton.clicked.connect(self.close)
        button_row.addWidget(self.startButton)
        button_row.addWidget(self.cancelButton)
        button_row.addStretch(1)
        button_row.addWidget(self.closeButton)
        layout.addLayout(button_row)

        self.progressBar = QtWidgets.QProgressBar()
        self.progressBar.setObjectName("aiBatchProgress")
        layout.addWidget(self.progressBar)
        self.logEdit = QtWidgets.QPlainTextEdit()
        self.logEdit.setReadOnly(True)
        layout.addWidget(self.logEdit, 1)

    def _browse_input(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "选择输入图片目录"
        )
        if path:
            self.inputEdit.setText(path)

    def _browse_output(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "选择输出目录"
        )
        if path:
            self.outputEdit.setText(path)

    def _selected_spec(self):
        name = self.modelCombo.currentData()
        if name is None:
            return None
        return next((m for m in self._models if m.name == name), None)

    def _start(self):
        if self._running:
            return
        input_dir = self.inputEdit.text().strip()
        output_dir = self.outputEdit.text().strip() or input_dir
        if not input_dir or not osp.isdir(input_dir):
            QtWidgets.QMessageBox.warning(
                self, "AI 批量预标注", "请选择存在的输入目录"
            )
            return
        spec = self._selected_spec()
        if spec is None:
            QtWidgets.QMessageBox.warning(
                self, "AI 批量预标注", "AI-E001: 未找到可用模型"
            )
            return
        if not spec.auto_prompt:
            QtWidgets.QMessageBox.warning(
                self,
                "AI 批量预标注",
                "AI-E009: 该模型未声明 auto_prompt，无法批量预标注。\n"
                "请更换支持自动提示的模型，或使用交互式 AI 标注。",
            )
            return
        cfg = {
            "input_dir": input_dir,
            "output_dir": output_dir,
            "model_spec": spec,
            "device": self._ai_cfg.get("device", "cpu"),
            "threshold": float(self._ai_cfg.get("threshold", 0.5)),
            "epsilon": float(self._ai_cfg.get("polygon_epsilon", 1.5)),
            "min_area": float(self._ai_cfg.get("min_polygon_area", 16)),
            "default_label": self._ai_cfg.get("default_label", "object"),
            "skip_existing": self.skipCheck.isChecked(),
        }
        self.logEdit.clear()
        self.progressBar.setRange(0, 0)
        self._thread = QtCore.QThread(self)
        self._worker = BatchAnnotator()
        self._worker.moveToThread(self._thread)
        self._worker.configure(cfg)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._thread.finished.connect(self._worker.deleteLater)
        self._thread.started.connect(self._worker.start)
        self._set_running(True)
        self.logEdit.appendPlainText("开始任务：{}".format(input_dir))
        self._thread.start()

    def _cancel(self):
        if self._worker is not None:
            self._worker.cancel()
            self.logEdit.appendPlainText("正在取消：当前图片处理完成后停止…")
            self.cancelButton.setEnabled(False)

    def _on_progress(self, done, total, name):
        self.progressBar.setRange(0, max(1, total))
        self.progressBar.setValue(done)
        self.logEdit.appendPlainText("[{}/{}] {}".format(done, total, name))

    def _on_finished(self, summary):
        self.logEdit.appendPlainText(
            "任务结束：成功 {}，跳过 {}，失败 {}，取消 {}".format(
                summary.get("success", 0),
                summary.get("skipped", 0),
                summary.get("failed", 0),
                summary.get("cancelled", False),
            )
        )
        for item in summary.get("failed_files", []):
            self.logEdit.appendPlainText(
                "失败：{} — {}".format(item.get("file"), item.get("error"))
            )
        self._set_running(False)
        self._cleanup_thread()
        if self._close_pending:
            self.close()
            return
        QtWidgets.QMessageBox.information(
            self, "AI 批量预标注", "任务结束，请查看日志汇总。"
        )

    def _on_failed(self, message):
        self.logEdit.appendPlainText("任务失败：{}".format(message))
        self._set_running(False)
        self._cleanup_thread()
        if self._close_pending:
            self.close()
            return
        QtWidgets.QMessageBox.warning(
            self, "AI 批量预标注", message
        )

    def _set_running(self, running):
        self._running = bool(running)
        self.startButton.setEnabled(not running)
        self.cancelButton.setEnabled(running)
        for w in (
            self.inputEdit,
            self.outputEdit,
            self.modelCombo,
            self.skipCheck,
        ):
            w.setEnabled(not running)

    def _cleanup_thread(self):
        thread = self._thread
        # Only called after the worker emitted its final result. Never kill a
        # native inference call or an in-flight annotation write.
        if thread is not None:
            thread.quit()
            thread.wait()
            thread.deleteLater()
        self._thread = None
        self._worker = None

    def reject(self):
        # QDialog handles Esc via reject(), bypassing closeEvent.
        if self._running:
            self.close()
            return
        super(BatchDialog, self).reject()

    def closeEvent(self, event):
        if self._running:
            if not self._close_pending:
                self._close_pending = True
                self._cancel()
            event.ignore()
            return
        self._close_pending = False
        super(BatchDialog, self).closeEvent(event)
