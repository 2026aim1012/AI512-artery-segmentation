# PyInstaller recipe for the standalone desktop viewer. Run it through build.py (it sets the options below):
#     cd interface
#     uv run --project packaging packaging/build.py
#
# Environment variables read here (build.py sets them):
#     DCA1_STRIP           "1" to strip debug symbols from the libraries (Linux only)

import os
import sys

HERE = os.path.dirname(SPECPATH)                 # interface/  (SPECPATH = the folder of this file)
NAME = "DCA1-Viewer"

# --- modules the desktop app never uses (some are optional imports of the libraries above)
excludes = [
    "tkinter", "_tkinter", "turtle",
    "triton",                                   # GPU kernels only (paper_models falls back to the PyTorch scan)
    "torch.utils.tensorboard", "tensorboard", "torchvision", "onnx", "onnxruntime", "onnxscript",
    "IPython", "ipykernel", "ipywidgets", "jupyter_client", "jupyter_core", "notebook", "nbformat",
    "gradio", "PyQt5", "PyQt6", "PySide2", "shiboken2",
    "pytest", "sphinx", "docutils",
    "matplotlib.tests", "pandas.tests", "numpy.tests", "scipy.tests", "skimage.tests", "sklearn.tests",
    "dask", "pyarrow", "numba", "cupy",
]

a = Analysis(
    [os.path.join(HERE, "app_desktop.py")],
    pathex=[HERE],
    excludes=excludes,
    hooksconfig={"matplotlib": {"backends": ["QtAgg", "Agg"]}},   # only the Qt canvas (+ Agg it draws with)
    noarchive=False,
)

# --- files the hooks collect that the app never needs
# Linux: Qt's GTK theme plugin pulls in the build machine's whole GTK stack. A GTK copied from one distro can crash
# on another, and our window has its own style anyway (file dialogs then come from the desktop portal or Qt).
GTK_ONLY = ("libgtk-3.", "libgdk-3.", "libgdk_pixbuf-", "libatk-", "libatk-bridge-", "libatspi.", "libcairo.",
            "libcairo-gobject.", "libpango-", "libpangocairo-", "libpangoft2-", "libepoxy.", "libthai.",
            "libdatrie.", "libfribidi.", "libpixman-", "libharfbuzz.", "libgraphite2.")


def unused(dest):
    d = dest.replace("\\", "/")
    parts, base = d.split("/"), d.split("/")[-1]
    return ("translations" in parts[:3]                                  # Qt translations: the app is in English
            or d.startswith("torch/test/")                                # PyTorch's C++ test programs (~100 MB)
            or (d.startswith("torch/bin/") and not base.startswith("torch_shm_manager"))   # needed by import torch
            or (d.startswith("torch/lib/") and ("test" in base or "aoti_custom_ops" in base
                                                 or "backend_with_compiler" in base))
            or base == "libqgtk3.so" or (sys.platform.startswith("linux") and "/" not in d
                                         and base.startswith(GTK_ONLY)))


a.datas = [d for d in a.datas if not unused(d[0])]
a.binaries = [b for b in a.binaries if not unused(b[0])]

pyz = PYZ(a.pure)
strip = os.environ.get("DCA1_STRIP") == "1" and sys.platform.startswith("linux")

exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,                      # one folder (starts fast), not one file (unpacks ~1 GB at each start)
    name=NAME,
    console=False,                              # no terminal window on Windows/macOS
    strip=strip,
    upx=False,                                  # UPX breaks Qt and PyTorch libraries
)
coll = COLLECT(exe, a.binaries, a.datas, strip=strip, upx=False, name=NAME)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name=f"{NAME}.app",
        bundle_identifier="org.dca1.viewer",
        info_plist={
            "CFBundleDisplayName": "DCA1 Viewer",
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "14.0",   # the PyTorch macOS wheels need macOS 14+
        },
    )
