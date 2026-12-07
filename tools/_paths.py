"""Shared path resolution for the gate/analysis scripts.

Works both in the development tree (resources live in ../data,
../ios27-speech-probe) and in the packaged, self-contained folder
(resources live beside src/ inside the package root).

Override with:
  APPLE_ASR_ROOT   project root (defaults to the parent of tools/)
  APPLE_ASR_DATA   data root   (defaults to <root>/data or <root>/../data)
"""
import os


def project_root():
    return os.environ.get("APPLE_ASR_ROOT") or os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))


def resource(name):
    """Resolve a resource directory (data, ios27-speech-probe, models)."""
    root = project_root()
    for candidate in (os.path.join(root, name),
                      os.path.abspath(os.path.join(root, "..", name))):
        if os.path.exists(candidate):
            return candidate
    return os.path.abspath(os.path.join(root, name))


def data_root():
    return os.environ.get("APPLE_ASR_DATA") or resource("data")


def developer_dir():
    return os.environ.get("DEVELOPER_DIR",
                         "/Applications/Xcode.app/Contents/Developer")


def home():
    return os.environ.get("HOME", os.path.expanduser("~"))
