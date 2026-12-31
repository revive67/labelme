import threading

from qtpy import QtCore

from .models import AiError
from .predictor import OnnxPredictor


class AiWorker(QtCore.QObject):
    """Inference worker living in a QThread."""

    resultReady = QtCore.Signal(int, object)
    failed = QtCore.Signal(int, str)
    progress = QtCore.Signal(int, int, str)
    _wakeup = QtCore.Signal()

    def __init__(self, parent=None):
        super(AiWorker, self).__init__(parent)
        self._lock = threading.RLock()
        self._pending = None
        self._running = False
        self._cancel = threading.Event()
        self._clear_requested = False
        self._predictor = None
        self._predictor_key = None
        self._wakeup.connect(
            self._process_pending, QtCore.Qt.QueuedConnection
        )

    def submit(self, request):
        should_wake = False
        with self._lock:
            self._cancel.clear()
            self._pending = request
            if not self._running:
                self._running = True
                should_wake = True
        if should_wake:
            self._wakeup.emit()

    def cancel(self):
        with self._lock:
            self._cancel.set()
            self._pending = None

    def clear_cache(self):
        with self._lock:
            self._cancel.set()
            self._pending = None
            if self._running:
                self._clear_requested = True
            else:
                self._drop_predictor_locked()

    def _drop_predictor_locked(self):
        predictor = self._predictor
        self._predictor = None
        self._predictor_key = None
        if predictor is not None:
            try:
                predictor.close()
            except Exception:
                pass

    def _is_stale_locked(self):
        return self._cancel.is_set() or self._pending is not None

    def _get_predictor(self, request):
        spec = request["model_spec"]
        device = request.get("device", "cpu")
        threshold = request.get("threshold", spec.threshold)
        key = (
            spec.name,
            spec.type,
            spec.encoder,
            spec.decoder,
            spec.input_size,
            spec.model_dir,
            device,
            float(threshold),
        )
        if self._predictor is not None and self._predictor_key == key:
            return self._predictor
        self._drop_predictor_locked()
        predictor = OnnxPredictor(
            spec, device=device, threshold=threshold
        )
        self._predictor = predictor
        self._predictor_key = key
        return predictor

    @QtCore.Slot()
    def _process_pending(self):
        while True:
            with self._lock:
                if self._clear_requested:
                    self._drop_predictor_locked()
                    self._clear_requested = False
                request = self._pending
                if request is None:
                    self._running = False
                    return
                self._pending = None
                if self._cancel.is_set():
                    continue
            req_id = request["request_id"]
            try:
                predictor = self._get_predictor(request)
                # Loading ONNX sessions can take longer than a prompt or image
                # change. Do not start an obsolete native call in that case.
                with self._lock:
                    if self._is_stale_locked():
                        continue
                result = predictor.predict(request["image"], request["prompt"])
                with self._lock:
                    stale = self._is_stale_locked()
                if not stale:
                    self.resultReady.emit(req_id, result)
            except Exception as exc:
                with self._lock:
                    stale = self._is_stale_locked()
                if not stale:
                    if isinstance(exc, AiError):
                        message = str(exc)
                    else:
                        message = "AI-E004: {}".format(exc)
                    self.failed.emit(req_id, message)
