"""
gltf_models.py — Load real GLB spacecraft meshes for the DQ-GNC viewer.

Why this exists
----------------
moderngl_window ships a working GLTF2 scene loader (used internally by
``WindowConfig.load_scene()``), but ``Scene.draw()`` brings its own
shading/material pipeline that would look inconsistent with the rest of
this viewer (the Blinn-Phong sun light + trails + skybox all share one
hand-written GLSL program in ``shaders.py``).

So instead of calling ``scene.draw()``, this module:
  1. Loads the GLB through the same resource/loader machinery (robust
     binary GLTF2 parsing, correct buffer/accessor handling).
  2. Walks the node tree, and for every node holding a mesh, re-instances
     that mesh's VAO against *our* mesh program (``viewer.shaders.VERT``/
     ``FRAG``) instead of moderngl_window's own mesh program. The vertex
     attributes line up exactly (in_position / in_normal / in_texcoord_0).
  3. Bakes each node's ``matrix_global`` into the instance so multi-mesh
     models (a GLB is typically dozens of sub-meshes/parts) stay rigidly
     assembled.
  4. Computes the *scene* bounding box and returns a single normalization
     matrix that re-centers the model on its own origin and scales its
     longest axis to a caller-specified length, with its long axis mapped
     onto +Z (the convention used by ``dq_to_matrix``/``_pose_to_mat`` for
     "forward" in this codebase).

The result is a flat list of ``(vao_instance, node_matrix)`` pairs plus one
``normalize`` matrix; the renderer multiplies
``model = pose_matrix @ normalize @ node_matrix`` per part each frame,
exactly like the procedural spheres it replaces.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

try:
    import moderngl
    import moderngl_window as mglw
    import moderngl_window.resources as resources
    from moderngl_window.resources.scenes import SceneDescription
    HAS_MGL = True
except ImportError:
    HAS_MGL = False


def _glm_to_np(m) -> np.ndarray:
    """Convert a glm.mat4 (column-major) to a (4,4) numpy array, row-major."""
    arr = np.array(m.to_list(), dtype=np.float64)   # glm gives columns
    return arr.T  # transpose to row-major 4x4 for our convention


@dataclass
class LoadedModel:
    """A normalized, render-ready GLB model."""
    parts: List[Tuple["moderngl.VertexArray", np.ndarray]] = field(default_factory=list)
    normalize: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float32))
    bbox_extent: np.ndarray = field(default_factory=lambda: np.ones(3, dtype=np.float32))


def load_glb_model(
    ctx,
    prog,
    assets_dir: str,
    filename: str,
    target_length: float = 1.0,
    forward_axis: str = "auto",
) -> "LoadedModel | None":
    """
    Load *filename* (a .glb under *assets_dir*) and prepare it for rendering
    with the viewer's shared mesh program *prog*.

    Parameters
    ----------
    ctx          : moderngl.Context (active context; required by the loader)
    prog         : moderngl.Program — the Blinn-Phong mesh program from
                   viewer.shaders (VERT/FRAG), shared with the procedural
                   meshes so lighting/material handling stays consistent.
    assets_dir   : directory containing the .glb file (registered as a
                   scene search path).
    filename     : e.g. "artemis_ii.glb".
    target_length: desired length, in simulation units (metres), of the
                   model's longest bounding-box axis after normalization.
    forward_axis : 'auto' picks the longest bbox axis as forward; or force
                   'x' / 'y' / 'z' if you already know the model's layout.

    Returns
    -------
    LoadedModel, or None if moderngl/moderngl_window are unavailable or the
    file cannot be parsed (caller should fall back to a procedural mesh).
    """
    if not HAS_MGL:
        return None

    path = os.path.join(assets_dir, filename)
    if not os.path.isfile(path):
        return None

    try:
        resources.register_scene_dir(os.path.abspath(assets_dir))
        scene = resources.scenes.load(SceneDescription(path=filename))
    except Exception:
        return None

    # --- Walk the node tree, collect (vao_on_our_prog, matrix_global) -----
    parts: List[Tuple["moderngl.VertexArray", np.ndarray]] = []

    # NOTE: we deliberately do NOT use scene.calc_scene_bbox() /
    # node.calc_global_bbox() here. That method in moderngl_window composes
    # parent/child matrices in the wrong order (`self._matrix * view_matrix`
    # instead of `view_matrix * self._matrix`), which silently produces a
    # wildly wrong bounding box for models with several levels of nested,
    # scaled nodes (verified empirically on the Starship GLB: it reported
    # an extent of ~880,000 units on one axis instead of the correct ~5,450).
    # `node.matrix_global` itself (populated by the loader during parsing,
    # not by that buggy method) IS correct, so we use that directly together
    # with each mesh's own raw vertex positions to compute our own bbox.
    bbox_min = np.full(3, np.inf)
    bbox_max = np.full(3, -np.inf)

    def walk(node):
        nonlocal bbox_min, bbox_max
        if node.mesh is not None and node.mesh.vao is not None:
            try:
                vao_instance = node.mesh.vao.instance(prog)
                mat = _glm_to_np(node.matrix_global).astype(np.float64)
                parts.append((vao_instance, mat.astype(np.float32)))

                # Pull raw position data straight from the VAO's buffer to
                # compute a correct world-space bbox contribution for this
                # part (positions are tightly packed float32 (x,y,z) tuples
                # in the 'in_position' buffer for glTF-loaded meshes).
                pos_buf = node.mesh.vao.get_buffer_by_name("in_position")
                if pos_buf is not None:
                    raw = np.frombuffer(pos_buf.buffer.read(), dtype=np.float32)
                    pts = raw.reshape(-1, 3).astype(np.float64)
                    pts_h = np.hstack([pts, np.ones((pts.shape[0], 1))])
                    world_pts = (mat @ pts_h.T).T[:, :3]
                    bbox_min = np.minimum(bbox_min, world_pts.min(axis=0))
                    bbox_max = np.maximum(bbox_max, world_pts.max(axis=0))
            except Exception:
                pass  # skip parts whose attributes don't match (defensive)
        for child in node.children:
            walk(child)

    for root in scene.root_nodes:
        walk(root)

    if not parts or not np.all(np.isfinite(bbox_min)):
        return None

    extent = bbox_max - bbox_min
    center = 0.5 * (bbox_min + bbox_max)

    if forward_axis == "auto":
        long_axis = int(np.argmax(extent))
    else:
        long_axis = {"x": 0, "y": 1, "z": 2}[forward_axis]

    longest = max(extent[long_axis], 1e-9)
    scale = target_length / longest

    # Rotation that maps the model's long axis onto body +Z:
    axis_vectors = {0: np.array([1, 0, 0]), 1: np.array([0, 1, 0]), 2: np.array([0, 0, 1])}
    src = axis_vectors[long_axis]
    dst = np.array([0.0, 0.0, 1.0])
    R = _rotation_aligning(src, dst)

    # normalize = R @ Scale @ (translate by -center)
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = -center
    S = np.eye(4, dtype=np.float64)
    S[:3, :3] *= scale
    R4 = np.eye(4, dtype=np.float64)
    R4[:3, :3] = R

    normalize = (R4 @ S @ T).astype(np.float32)

    model = LoadedModel(
        parts=parts,
        normalize=normalize,
        bbox_extent=(extent * scale).astype(np.float32),
    )
    return model


def _rotation_aligning(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix mapping unit vector *src* onto unit vector *dst*."""
    src = src / np.linalg.norm(src)
    dst = dst / np.linalg.norm(dst)
    v = np.cross(src, dst)
    c = float(np.dot(src, dst))
    if c > 1.0 - 1e-9:
        return np.eye(3)
    if c < -1.0 + 1e-9:
        # 180-degree case: pick any orthogonal axis
        axis = np.array([1.0, 0.0, 0.0]) if abs(src[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(src, axis)
        axis /= np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]],
                      [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
        return np.eye(3) + 2 * (K @ K)
    s = np.linalg.norm(v)
    K = np.array([[0, -v[2], v[1]],
                  [v[2], 0, -v[0]],
                  [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / (s * s))
