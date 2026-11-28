"""
build.py: make the standalone desktop viewer for THIS computer's system (PyInstaller cannot cross-build:
run it once on Linux, once on Windows and once on a Mac, or let GitHub Actions do all three, see README).

    cd interface
    uv run --project packaging packaging/build.py      # no models are built in: the user adds them in the app

Output in packaging/dist/:
    Linux     DCA1-Viewer/  and  DCA1-Viewer-linux-x86_64.tar.gz
    Windows   DCA1-Viewer\\  and  DCA1-Viewer-windows-x64.zip
    macOS     DCA1-Viewer.app and DCA1-Viewer-macos-arm64.zip

The build environment (packaging/pyproject.toml) uses the CPU-only PyTorch and PySide6-Essentials, so the app is
a few hundred MB instead of the 7 GB of the development .venv. After building, the app is started once with
--smoke-test (a model is run on a test image, offscreen) so a broken build is never shipped.
"""

import os
import sys
import shutil
import tarfile
import argparse
import platform
import subprocess

PACKAGING = os.path.dirname(os.path.abspath(__file__))
NAME = "DCA1-Viewer"


def target_name():
    machine = platform.machine().lower()
    arch = {"amd64": "x64", "x86_64": "x86_64" if sys.platform.startswith("linux") else "x64",
            "arm64": "arm64", "aarch64": "arm64"}.get(machine, machine)
    system = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
    return f"{NAME}-{system}-{arch}"


def folder_size(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            if not os.path.islink(fp):
                total += os.path.getsize(fp)
    return total


def main():
    parser = argparse.ArgumentParser(description="Build the standalone DCA1 viewer for this system")
    parser.add_argument("--no-strip", action="store_true", help="Linux: keep the debug symbols of the libraries")
    parser.add_argument("--no-test", action="store_true", help="skip the smoke test of the built app")
    parser.add_argument("--no-archive", action="store_true", help="do not make the .zip / .tar.gz")
    args = parser.parse_args()

    dist, work = os.path.join(PACKAGING, "dist"), os.path.join(PACKAGING, "build")
    env = dict(os.environ)
    env["DCA1_STRIP"] = "0" if args.no_strip else "1"

    # 1. PyInstaller
    subprocess.run([sys.executable, "-m", "PyInstaller", os.path.join(PACKAGING, "dca1_viewer.spec"),
                    "--distpath", dist, "--workpath", work, "--noconfirm", "--clean", "--log-level", "WARN"],
                   check=True, env=env)

    if sys.platform == "darwin":
        bundle = os.path.join(dist, f"{NAME}.app")
        exe = os.path.join(bundle, "Contents", "MacOS", NAME)
    else:
        bundle = os.path.join(dist, NAME)
        exe = os.path.join(bundle, NAME + (".exe" if sys.platform == "win32" else ""))
    print(f"\nBuilt {bundle}  ({folder_size(bundle) / 2**20:.0f} MB)")

    # 2. smoke test: start the built app offscreen, run a model, quit (no models given: a test U-Net is made)
    if not args.no_test:
        test_env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        test_env.pop("DCA1_MODELS", None)
        print("Smoke test of the built app…")
        r = subprocess.run([exe, "--smoke-test"], env=test_env, timeout=900)
        if r.returncode != 0:
            sys.exit(f"Smoke test FAILED (exit code {r.returncode}): the build is broken, not archived.")
        print("Smoke test passed.")

    # 3. one file to copy to another computer
    if not args.no_archive:
        base = os.path.join(dist, target_name())
        if sys.platform == "darwin":       # ditto keeps the .app's symlinks and code signature
            archive = base + ".zip"
            subprocess.run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", bundle, archive], check=True)
        elif sys.platform == "win32":
            archive = shutil.make_archive(base, "zip", dist, NAME)
        else:                              # tar keeps the executable permission
            archive = base + ".tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                tar.add(bundle, arcname=NAME)
        print(f"Archive: {archive}  ({os.path.getsize(archive) / 2**20:.0f} MB)")


if __name__ == "__main__":
    main()
