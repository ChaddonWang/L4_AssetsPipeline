#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ -x runtime/bin/python3 ]]; then
    exec runtime/bin/python3 main.py "$@"
fi
if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv
fi
if ! .venv/bin/python -c 'import PySide6, requests, PIL, numpy, scipy, skimage, trimesh, xatlas, manifold3d, networkx, pymeshlab, tetgen, meshio, coacd, rtree, pxr, assimp_py; from shapely import constrained_delaunay_triangles' >/dev/null 2>&1; then
    if command -v uv >/dev/null 2>&1; then
        uv pip install --python .venv/bin/python -e .
    else
        .venv/bin/python -m pip install -e .
    fi
fi
exec .venv/bin/python main.py "$@"
