# flake8: noqa

import logging
import os
import sys

# PyQt5 wheels bundle an older MSVC runtime that can crash ONNX Runtime when
# it is loaded after Qt.  Preload the newer System32 VC runtime first on
# Windows so both legacy manual mode and the optional AI runtime coexist.
if sys.platform == "win32":
    try:
        import ctypes

        _system_root = os.environ.get("SystemRoot", r"C:\Windows")
        for _runtime_name in (
            "msvcp140.dll",
            "msvcp140_1.dll",
            "vcruntime140.dll",
            "vcruntime140_1.dll",
        ):
            _runtime_path = os.path.join(
                _system_root, "System32", _runtime_name
            )
            if os.path.isfile(_runtime_path):
                try:
                    ctypes.WinDLL(_runtime_path)
                except OSError:
                    pass
    except Exception:
        pass

from qtpy import QT_VERSION


__appname__ = "labelme"

# Semantic Versioning 2.0.0: https://semver.org/
# 1. MAJOR version when you make incompatible API changes;
# 2. MINOR version when you add functionality in a backwards-compatible manner;
# 3. PATCH version when you make backwards-compatible bug fixes.
# e.g., 1.0.0a0, 1.0.0a1, 1.0.0b0, 1.0.0rc0, 1.0.0, 1.0.0.post0
__version__ = "5.2.1"

QT4 = QT_VERSION[0] == "4"
QT5 = QT_VERSION[0] == "5"
del QT_VERSION

PY2 = sys.version[0] == "2"
PY3 = sys.version[0] == "3"
del sys

from labelme.label_file import LabelFile
from labelme import testing
from labelme import utils
