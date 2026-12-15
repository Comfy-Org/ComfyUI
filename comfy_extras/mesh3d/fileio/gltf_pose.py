"""Posed glTF scene geometry: samples one animation clip at a time and applies
linear blend skinning, following three.js (GLTFLoader + AnimationMixer) so the
result matches what the Load 3D viewer shows for the same clip and time."""

import numpy as np

from comfy_extras.mesh3d.fileio.gltf_read import (
    _SUPPORTED_REQUIRED,
    _decode_texture,
    _instance_matrices,
    _node_local_matrix,
    _quat_to_matrix,
    _to_triangles,
    read_accessor,
    to_float,
)


def _channel_values(gltf, buffers, sampler):
    times = to_float(*read_accessor(gltf, buffers, sampler["input"])).reshape(-1).astype(np.float64)
    values = to_float(*read_accessor(gltf, buffers, sampler["output"])).astype(np.float64)
    return times, values


def _hermite(p0, m0, p1, m1, s):
    s2, s3 = s * s, s * s * s
    return ((2 * s3 - 3 * s2 + 1) * p0 + (s3 - 2 * s2 + s) * m0
            + (-2 * s3 + 3 * s2) * p1 + (s3 - s2) * m1)


def _slerp(a, b, alpha):
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b, dot = -b, -dot
    if dot > 0.9995:
        out = a + (b - a) * alpha
        return out / max(float(np.linalg.norm(out)), 1e-12)
    theta = np.arccos(min(dot, 1.0))
    return (np.sin((1.0 - alpha) * theta) * a + np.sin(alpha * theta) * b) / np.sin(theta)


def sample_channel(times, values, interpolation, path, t):
    """Value of one animation channel at time t (seconds), clamped to the clip range."""
    if interpolation == "CUBICSPLINE":
        triplets = values.reshape(len(times), 3, -1)
        keys = triplets[:, 1]
    else:
        keys = values.reshape(len(times), -1)
    if len(times) == 1 or t <= times[0]:
        return keys[0]
    if t >= times[-1]:
        return keys[-1]
    hi = int(np.searchsorted(times, t, side="right"))
    lo = hi - 1
    span = times[hi] - times[lo]
    alpha = (t - times[lo]) / span if span > 0 else 0.0
    if interpolation == "STEP":
        return keys[lo]
    if interpolation == "CUBICSPLINE":
        out = _hermite(keys[lo], triplets[lo, 2] * span, keys[hi], triplets[hi, 0] * span, alpha)
        return out / max(float(np.linalg.norm(out)), 1e-12) if path == "rotation" else out
    if path == "rotation":
        return _slerp(keys[lo], keys[hi], alpha)
    return keys[lo] + (keys[hi] - keys[lo]) * alpha


def sample_pose(gltf: dict, buffers: list[bytes], clip_index: int, t: float) -> dict[int, dict[str, np.ndarray]]:
    """Node TRS overrides of one clip at time t: node index -> {'translation'|'rotation'|'scale': value}."""
    anim = gltf["animations"][clip_index]
    pose: dict[int, dict[str, np.ndarray]] = {}
    for channel in anim.get("channels", []):
        target = channel.get("target", {})
        path = target.get("path")
        if "node" not in target or path not in ("translation", "rotation", "scale"):
            continue
        sampler = anim["samplers"][channel["sampler"]]
        times, values = _channel_values(gltf, buffers, sampler)
        if times.size == 0:
            continue
        pose.setdefault(target["node"], {})[path] = sample_channel(
            times, values, sampler.get("interpolation", "LINEAR"), path, t)
    return pose


def _posed_local_matrix(node: dict, animated: dict | None) -> np.ndarray:
    if not animated:
        return _node_local_matrix(node).astype(np.float64)
    if "matrix" in node:
        base = _node_local_matrix(node).astype(np.float64)
        scale = np.linalg.norm(base[:3, :3], axis=0)
        rot = base[:3, :3] / np.maximum(scale, 1e-12)
        translation = base[:3, 3]
    else:
        scale = np.asarray(node.get("scale", (1.0, 1.0, 1.0)), np.float64)
        rot = _quat_to_matrix(*node.get("rotation", (0.0, 0.0, 0.0, 1.0))).astype(np.float64)
        translation = np.asarray(node.get("translation", (0.0, 0.0, 0.0)), np.float64)
    if "rotation" in animated:
        q = animated["rotation"] / max(float(np.linalg.norm(animated["rotation"])), 1e-12)
        rot = _quat_to_matrix(*q).astype(np.float64)
    if "scale" in animated:
        scale = np.asarray(animated["scale"], np.float64)
    if "translation" in animated:
        translation = np.asarray(animated["translation"], np.float64)
    m = np.eye(4)
    m[:3, :3] = rot * scale
    m[:3, 3] = translation
    return m


def _scene_roots(gltf: dict) -> list[int]:
    nodes = gltf.get("nodes", [])
    scenes = gltf.get("scenes")
    if scenes:
        return list(scenes[gltf.get("scene", 0)].get("nodes", []))
    children = {c for n in nodes for c in n.get("children", [])}
    return [i for i in range(len(nodes)) if i not in children]


def node_world_matrices(gltf: dict, pose: dict[int, dict[str, np.ndarray]]) -> dict[int, np.ndarray]:
    """World matrix of every node reachable from the active scene, with the pose applied."""
    nodes = gltf.get("nodes", [])
    world: dict[int, np.ndarray] = {}
    stack = [(i, np.eye(4)) for i in _scene_roots(gltf)]
    while stack:
        index, parent = stack.pop()
        if index in world:
            continue
        world[index] = parent @ _posed_local_matrix(nodes[index], pose.get(index))
        stack.extend((child, world[index]) for child in nodes[index].get("children", []))
    return world


def _skin_matrices(gltf, buffers, skin, posed_world):
    joints = skin["joints"]
    if "inverseBindMatrices" in skin:
        ibm = to_float(*read_accessor(gltf, buffers, skin["inverseBindMatrices"])).astype(np.float64)
        ibm = ibm.reshape(-1, 4, 4).transpose(0, 2, 1)[:len(joints)]
    else:
        ibm = np.tile(np.eye(4), (len(joints), 1, 1))
    joint_world = np.stack([posed_world.get(j, np.eye(4)) for j in joints])
    return joint_world @ ibm


def _skin(positions, joints, weights, matrices):
    """Per-vertex blended skin matrices and the skinned positions."""
    weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
    blended = (weights[:, :, None, None] * matrices[joints]).sum(axis=1)
    return blended, np.einsum("nij,nj->ni", blended[:, :3, :3], positions) + blended[:, :3, 3]


def _unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def _skin_directions(blended, normals, tangents):
    """Normals and tangents through the skin matrices, as three.js skinnormal_vertex does."""
    linear = blended[:, :3, :3]
    normals = _unit(np.einsum("nij,nj->ni", linear, normals)).astype(np.float32) if normals is not None else None
    if tangents is not None:
        xyz = _unit(np.einsum("nij,nj->ni", linear, tangents[:, :3]))
        tangents = np.concatenate([xyz, tangents[:, 3:4]], axis=1).astype(np.float32)
    return normals, tangents


def _transform_directions(matrix, normals, tangents):
    """Normals through the inverse transpose of a node matrix (the matrix itself when it is singular, as
    gltf_read does), tangents through the matrix; a mirroring matrix flips the tangent handedness so the bitangent
    keeps its side."""
    linear = matrix[:3, :3]
    if normals is not None:
        normal_matrix = np.linalg.inv(linear).T if abs(float(np.linalg.det(linear))) > 1e-12 else linear
        normals = _unit(normals @ normal_matrix.T).astype(np.float32)
    if tangents is not None:
        sign = -1.0 if np.linalg.det(linear) < 0.0 else 1.0
        xyz = _unit(tangents[:, :3] @ linear.T)
        tangents = np.concatenate([xyz, tangents[:, 3:4] * sign], axis=1).astype(np.float32)
    return normals, tangents


def _direction_attribute(gltf, buffers, attrs, name, n_verts, width):
    if name not in attrs:
        return None
    values = to_float(*read_accessor(gltf, buffers, attrs[name])).astype(np.float64)
    return values[:n_verts, :width] if values.shape[0] >= n_verts and values.shape[1] >= width else None


def _skin_attributes(gltf, buffers, attrs, n_verts):
    if "JOINTS_0" not in attrs or "WEIGHTS_0" not in attrs:
        return None
    joints = read_accessor(gltf, buffers, attrs["JOINTS_0"])[0][:n_verts].astype(np.int64)
    arr, normalized = read_accessor(gltf, buffers, attrs["WEIGHTS_0"])
    weights = to_float(arr, normalized or arr.dtype != np.float32)[:n_verts].astype(np.float64)
    return joints, weights


def _primitive(gltf, buffers, prim, positions, warn):
    attrs = prim.get("attributes", {})
    n_verts = positions.shape[0]
    mode = prim.get("mode", 4)
    if "indices" in prim:
        indices = read_accessor(gltf, buffers, prim["indices"])[0].reshape(-1).astype(np.int64)
    else:
        indices = np.arange(n_verts, dtype=np.int64)
    faces = _to_triangles(indices, mode)
    if faces.shape[0] == 0:
        return None
    if faces.min() < 0 or faces.max() >= n_verts:
        raise ValueError("primitive contains a face index outside its POSITION accessor")
    uvs = colors = None
    if "TEXCOORD_0" in attrs:
        uv = to_float(*read_accessor(gltf, buffers, attrs["TEXCOORD_0"]))
        uvs = uv[:n_verts, :2] if uv.shape[0] >= n_verts else None
    if "COLOR_0" in attrs:
        arr, normalized = read_accessor(gltf, buffers, attrs["COLOR_0"])
        arr = to_float(arr, normalized or arr.dtype != np.float32)
        if arr.shape[0] >= n_verts:
            colors = np.clip(arr[:n_verts], 0.0, 1.0)
    if prim.get("targets"):
        warn("morph", "morph targets ignored; base geometry rendered")
    return {"faces": faces, "uvs": uvs, "colors": colors, "material": prim.get("material"),
            "normals": _direction_attribute(gltf, buffers, attrs, "NORMAL", n_verts, 3),
            "tangents": _direction_attribute(gltf, buffers, attrs, "TANGENT", n_verts, 4)}


def load_posed_primitives(gltf: dict, buffers: list[bytes], clip_index: int | None, t: float, warn) -> list[dict]:
    """Triangle primitives in file (scene root) space, posed at clip_index/t.

    Skinned meshes follow the glTF spec (and three.js GLTFLoader): the mesh node's own transform is ignored."""
    required = set(gltf.get("extensionsRequired", []))
    unsupported = required - _SUPPORTED_REQUIRED
    if unsupported:
        raise ValueError(f"glTF requires extensions this renderer does not support: {sorted(unsupported)}")
    pose = sample_pose(gltf, buffers, clip_index, t) if clip_index is not None else {}
    posed_world = node_world_matrices(gltf, pose)
    nodes = gltf.get("nodes", [])

    prims = []
    for index, world in posed_world.items():
        node = nodes[index]
        if "mesh" not in node:
            continue
        skin = gltf["skins"][node["skin"]] if "skin" in node else None
        instances = None if skin is not None else _instance_matrices(gltf, buffers, node, warn)
        skin_matrices = _skin_matrices(gltf, buffers, skin, posed_world) if skin is not None else None
        for prim in gltf["meshes"][node["mesh"]].get("primitives", []):
            mode = prim.get("mode", 4)
            attrs = prim.get("attributes", {})
            if mode not in (4, 5, 6):
                warn(f"mode{mode}", f"skipping non-triangle primitive (mode {mode})")
                continue
            if "POSITION" not in attrs:
                continue
            rest = to_float(*read_accessor(gltf, buffers, attrs["POSITION"]))[:, :3].astype(np.float64)
            if rest.shape[0] == 0:
                continue
            base = _primitive(gltf, buffers, prim, rest, warn)
            if base is None:
                continue
            skin_attrs = _skin_attributes(gltf, buffers, attrs, rest.shape[0]) if skin_matrices is not None else None
            if skin_attrs is not None:
                blended, positions = _skin(rest, *skin_attrs, skin_matrices)
                normals, tangents = _skin_directions(blended, base["normals"], base["tangents"])
                prims.append({**base, "positions": positions.astype(np.float32), "normals": normals,
                              "tangents": tangents})
                continue
            for matrix in (instances or [np.eye(4)]):
                m = world @ matrix
                faces = base["faces"]
                if np.linalg.det(m[:3, :3]) < 0.0:
                    faces = np.ascontiguousarray(faces[:, ::-1])
                positions = (rest @ m[:3, :3].T + m[:3, 3]).astype(np.float32)
                normals, tangents = _transform_directions(m, base["normals"], base["tangents"])
                prims.append({**base, "faces": faces, "positions": positions, "normals": normals,
                              "tangents": tangents})
    return prims


WRAP_REPEAT = 10497


def texture_wrap(gltf: dict, tex_info) -> tuple[int, int]:
    """(wrapS, wrapT) of a texture's glTF sampler; REPEAT when unset, as the spec and three.js default."""
    if tex_info is None:
        return WRAP_REPEAT, WRAP_REPEAT
    sampler_index = gltf["textures"][tex_info["index"]].get("sampler")
    sampler = gltf.get("samplers", [])[sampler_index] if sampler_index is not None else {}
    return int(sampler.get("wrapS", WRAP_REPEAT)), int(sampler.get("wrapT", WRAP_REPEAT))


def surface_material(gltf: dict, buffers: list[bytes], base_dir: str | None, material_index, warn) -> dict:
    """The parts of a glTF material the renderer uses, as three.js GLTFLoader reads them: sRGB base color and
    emissive textures with their sampler wrap modes, linear base color and emissive factors (emissive defaults to
    black), the KHR_materials_emissive_strength multiplier and the KHR_materials_unlit flag."""
    if material_index is None:
        return {"texture": None, "factor": np.ones(3, np.float32), "unlit": False,
                "emissive": None, "emissive_factor": np.zeros(3, np.float32), "emissive_strength": 1.0,
                "wrap": (WRAP_REPEAT, WRAP_REPEAT), "emissive_wrap": (WRAP_REPEAT, WRAP_REPEAT)}
    mat = gltf["materials"][material_index]
    pbr = mat.get("pbrMetallicRoughness", {})
    extensions = mat.get("extensions", {})
    factor = np.asarray(pbr.get("baseColorFactor", (1.0, 1.0, 1.0, 1.0))[:3], np.float32)
    texture = _decode_texture(gltf, buffers, base_dir, pbr.get("baseColorTexture"), warn, "baseColorTexture")
    emissive = _decode_texture(gltf, buffers, base_dir, mat.get("emissiveTexture"), warn, "emissiveTexture")
    return {
        "texture": texture,
        "factor": factor,
        "unlit": "KHR_materials_unlit" in extensions,
        "emissive": emissive,
        "emissive_factor": np.asarray(mat.get("emissiveFactor", (0.0, 0.0, 0.0))[:3], np.float32),
        "emissive_strength": float(extensions.get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1.0)),
        "wrap": texture_wrap(gltf, pbr.get("baseColorTexture")),
        "emissive_wrap": texture_wrap(gltf, mat.get("emissiveTexture")),
    }
