import os
from io import BytesIO

import numpy as np
from PIL import Image

from .mesh_file_read import _srgb_to_linear

BINARY_MAGIC = b"Kaydara FBX Binary"
ASCII_MAGIC = b"; FBX"
MAX_PARSE_MEMORY_BYTES = 4 * 1024 ** 3


def _reader():
    try:
        import comfy_ufbx
    except ImportError as e:
        raise ValueError("FBX parsing needs the comfy-ufbx package (pip install comfy-ufbx)") from e
    return comfy_ufbx


def _linear_colors(colors: np.ndarray) -> np.ndarray:
    rgb = _srgb_to_linear(np.clip(colors[:, :3], 0.0, 1.0))
    return np.concatenate([rgb, np.clip(colors[:, 3:4], 0.0, 1.0)], axis=1).astype(np.float32)


def load_fbx(data: bytes):
    reader = _reader()
    try:
        scene = reader.load(data, target_unit_meters=1.0, max_memory_bytes=MAX_PARSE_MEMORY_BYTES)
    except reader.FbxError as e:
        if "memory limit exceeded" in str(e).lower():
            limit_gb = MAX_PARSE_MEMORY_BYTES / 1024 ** 3
            raise ValueError(f"FBX file needs more than {limit_gb:g} GB of memory to parse") from e
        raise ValueError(f"invalid FBX file: {e}") from e
    prims = [
        {
            "positions": p.positions,
            "faces": p.faces,
            "uvs": p.uvs,
            "colors": _linear_colors(p.colors) if p.colors is not None else None,
            "normals": p.normals,
            "tangents": None,
            "material": p.material,
        }
        for p in scene.primitives
    ]
    return scene, prims


def _external_texture_bytes(texture, base_dir: str) -> bytes | None:
    root = os.path.realpath(base_dir)
    candidates = [texture.relative_filename, os.path.basename(texture.filename.replace("\\", "/"))]
    for candidate in candidates:
        relative = candidate.replace("\\", "/")
        if not relative or os.path.isabs(relative):
            continue
        path = os.path.realpath(os.path.join(root, relative))
        try:
            contained = os.path.commonpath([root, path]) == root
        except ValueError:
            contained = False
        if contained and os.path.isfile(path):
            with open(path, "rb") as f:
                return f.read()
    return None


def _decode_texture(scene, texture_index, base_dir: str | None, warn, label: str):
    if texture_index is None:
        return None
    texture = scene.textures[texture_index]
    name = os.path.basename(texture.filename.replace("\\", "/")) or texture.name
    raw = texture.content
    if raw is None and base_dir is not None:
        raw = _external_texture_bytes(texture, base_dir)
    if raw is None:
        warn(f"missing:{label}", f"{label} texture {name!r} is not embedded and was not found next to the model; skipped")
        return None
    try:
        img = Image.open(BytesIO(raw))
        return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    except (OSError, ValueError):
        warn(f"decode:{label}", f"{label} texture {name!r} is in an unsupported image format; skipped")
        return None


def _resize_nearest(image: np.ndarray, height: int, width: int) -> np.ndarray:
    if image.shape[:2] == (height, width):
        return image
    rows = np.arange(height) * image.shape[0] // height
    cols = np.arange(width) * image.shape[1] // width
    return image[rows][:, cols]


def _pack_metallic_roughness(metallic, roughness):
    reference = roughness if roughness is not None else metallic
    if reference is None:
        return None
    height, width = reference.shape[:2]
    packed = np.ones((height, width, 3), np.float32)
    if roughness is not None:
        packed[..., 1] = roughness[..., 1]
    if metallic is not None:
        packed[..., 2] = _resize_nearest(metallic, height, width)[..., 2]
    return packed


def extract_material(scene, material_index, base_dir: str | None, warn) -> dict:
    result = {"texture": None, "metallic_roughness": None, "normal_map": None, "emissive": None,
              "occlusion_in_mr": False, "unlit": False, "material": None}
    if material_index is None:
        return result
    mat = scene.materials[material_index]

    result["texture"] = _decode_texture(scene, mat.base_color_texture, base_dir, warn, "base color")
    result["normal_map"] = _decode_texture(scene, mat.normal_texture, base_dir, warn, "normal")
    result["emissive"] = _decode_texture(scene, mat.emissive_texture, base_dir, warn, "emissive")
    roughness = _decode_texture(scene, mat.roughness_texture, base_dir, warn, "roughness")
    if mat.metallic_texture is not None and mat.metallic_texture == mat.roughness_texture:
        metallic = roughness
    else:
        metallic = _decode_texture(scene, mat.metallic_texture, base_dir, warn, "metallic")
    result["metallic_roughness"] = _pack_metallic_roughness(metallic, roughness)
    if mat.occlusion_texture is not None:
        if metallic is not None and mat.occlusion_texture == mat.metallic_texture == mat.roughness_texture:
            result["occlusion_in_mr"] = True
        else:
            warn("occlusion", "standalone occlusion texture not representable in MESH (ORM packing only); skipped")

    overrides = {}
    if result["texture"] is None and tuple(mat.base_color) != (1.0, 1.0, 1.0, 1.0):
        overrides["base_color_factor"] = [float(c) for c in mat.base_color]
    overrides["metallic_factor"] = 1.0 if metallic is not None else float(mat.metallic)
    overrides["roughness_factor"] = 1.0 if roughness is not None else float(mat.roughness)
    overrides["double_sided"] = False
    emissive_texture_lost = mat.emissive_texture is not None and result["emissive"] is None
    if any(c > 0.0 for c in mat.emissive) and not emissive_texture_lost:
        overrides["emissive_factor"] = [float(c) for c in mat.emissive]
    result["material"] = overrides
    return result


__all__ = ["load_fbx", "extract_material", "BINARY_MAGIC", "ASCII_MAGIC"]
