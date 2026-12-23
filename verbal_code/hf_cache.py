"""Size and removal of models in the Hugging Face cache (MCC-260).

A model's directory holds links. Recent huggingface_hub versions keep the
data in one store for all models (``hub/blobs``), so deleting the directory
alone frees almost nothing. This also deletes the data only that model links
to, and leaves data another model links to.

Standard library only: uninstall.sh runs it with the system's Python, when
the venv is already gone::

    python3 -I verbal_code/hf_cache.py remove DIR...
"""

import os
import shutil
import sys


def _data_files(model_dirs: list[str]) -> set[str]:
    """The real files the model directories hold or link to."""
    files = set()
    for model_dir in model_dirs:
        for parent, _, names in os.walk(model_dir):
            for name in names:
                path = os.path.realpath(os.path.join(parent, name))
                if os.path.isfile(path):
                    files.add(path)
    return files


def _only_theirs(model_dirs: list[str]) -> set[str]:
    """Their data, without what another model in the same cache uses."""
    model_dirs = [os.path.abspath(d) for d in model_dirs]
    others = []
    for hub in {os.path.dirname(d) for d in model_dirs}:
        others += [e.path for e in os.scandir(hub)
                   if e.is_dir() and "--" in e.name and e.path not in model_dirs]
    return _data_files(model_dirs) - _data_files(others)


def size(model_dirs: list[str]) -> int:
    """Bytes that :func:`remove` frees."""
    return sum(os.path.getsize(f) for f in _only_theirs(model_dirs))


def remove(model_dirs: list[str]) -> int:
    """Delete the models; returns the bytes freed."""
    freed = 0
    for path in _only_theirs(model_dirs):
        # Only inside the cache: a link could lead anywhere.
        hubs = {os.path.realpath(os.path.dirname(os.path.abspath(d)))
                for d in model_dirs}
        if any(os.path.commonpath([hub, path]) == hub for hub in hubs):
            freed += os.path.getsize(path)
            os.unlink(path)
    for model_dir in model_dirs:
        shutil.rmtree(model_dir)
    return freed


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "remove":
        sys.exit("usage: hf_cache.py remove DIR...")
    print(f"{remove(sys.argv[2:]) / 1e6:.0f} MB")
