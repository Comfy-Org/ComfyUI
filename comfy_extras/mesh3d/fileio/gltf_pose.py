"""glTF animation sampling and the material parts the 3D renderers read, following three.js (GLTFLoader +
AnimationMixer) so a pose matches what the Load 3D viewer shows for the same clip and time. The posed geometry
itself comes from gltf_read.load_scene_geometry."""

import numpy as np

from comfy_extras.mesh3d.fileio.gltf_read import _decode_texture, read_accessor, to_float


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


WRAP_REPEAT = 10497


def texture_wrap(gltf: dict, tex_info) -> tuple[int, int]:
    """(wrapS, wrapT) of a texture's glTF sampler; REPEAT when unset, as the spec and three.js default."""
    if tex_info is None:
        return WRAP_REPEAT, WRAP_REPEAT
    sampler_index = gltf["textures"][tex_info["index"]].get("sampler")
    sampler = gltf.get("samplers", [])[sampler_index] if sampler_index is not None else {}
    return int(sampler.get("wrapS", WRAP_REPEAT)), int(sampler.get("wrapT", WRAP_REPEAT))


GLTF_LINEAR = 9729
GLTF_LINEAR_MIPMAP_LINEAR = 9987


def texture_filter(gltf: dict, tex_info) -> tuple[int, int]:
    """(minFilter, magFilter) of a texture's glTF sampler; GLTFLoader's LINEAR_MIPMAP_LINEAR / LINEAR when unset."""
    if tex_info is None:
        return GLTF_LINEAR_MIPMAP_LINEAR, GLTF_LINEAR
    sampler_index = gltf["textures"][tex_info["index"]].get("sampler")
    sampler = gltf.get("samplers", [])[sampler_index] if sampler_index is not None else {}
    return (int(sampler.get("minFilter", GLTF_LINEAR_MIPMAP_LINEAR)), int(sampler.get("magFilter", GLTF_LINEAR)))


def surface_material(gltf: dict, buffers: list[bytes], base_dir: str | None, material_index, warn) -> dict:
    """The parts of a glTF material the renderer uses, as three.js GLTFLoader reads them: sRGB base color and
    emissive textures, linear metallicRoughness (G roughness, B metalness) and tangent-space normal textures, each
    with its sampler wrap modes and filters; linear base color and emissive factors (emissive defaults to black), metallic and
    roughness factors (default 1), the occlusion texture (R channel) and strength, the normal scale, the
    KHR_materials_emissive_strength multiplier and the KHR_materials_unlit flag. Without a material, the bare
    geometry values Save GLB writes: white, metallic 0, roughness 0.5."""
    repeat = (WRAP_REPEAT, WRAP_REPEAT)
    mipmapped = (GLTF_LINEAR_MIPMAP_LINEAR, GLTF_LINEAR)
    if material_index is None:
        return {"texture": None, "factor": np.ones(3, np.float32), "unlit": False,
                "emissive": None, "emissive_factor": np.zeros(3, np.float32), "emissive_strength": 1.0,
                "metallic_roughness": None, "metallic_factor": 0.0, "roughness_factor": 0.5,
                "normal_map": None, "normal_scale": 1.0, "occlusion": None, "occlusion_strength": 1.0,
                "wrap": repeat, "emissive_wrap": repeat, "metallic_roughness_wrap": repeat, "normal_wrap": repeat,
                "occlusion_wrap": repeat, "filter": mipmapped, "emissive_filter": mipmapped,
                "metallic_roughness_filter": mipmapped, "normal_filter": mipmapped, "occlusion_filter": mipmapped}
    mat = gltf["materials"][material_index]
    pbr = mat.get("pbrMetallicRoughness", {})
    extensions = mat.get("extensions", {})
    factor = np.asarray(pbr.get("baseColorFactor", (1.0, 1.0, 1.0, 1.0))[:3], np.float32)
    texture = _decode_texture(gltf, buffers, base_dir, pbr.get("baseColorTexture"), warn, "baseColorTexture")
    emissive = _decode_texture(gltf, buffers, base_dir, mat.get("emissiveTexture"), warn, "emissiveTexture")
    mr_info = pbr.get("metallicRoughnessTexture")
    normal_info = mat.get("normalTexture")
    occlusion_info = mat.get("occlusionTexture")
    return {
        "texture": texture,
        "factor": factor,
        "unlit": "KHR_materials_unlit" in extensions,
        "emissive": emissive,
        "emissive_factor": np.asarray(mat.get("emissiveFactor", (0.0, 0.0, 0.0))[:3], np.float32),
        "emissive_strength": float(extensions.get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1.0)),
        "metallic_roughness": _decode_texture(gltf, buffers, base_dir, mr_info, warn, "metallicRoughnessTexture"),
        "metallic_factor": float(pbr.get("metallicFactor", 1.0)),
        "roughness_factor": float(pbr.get("roughnessFactor", 1.0)),
        "normal_map": _decode_texture(gltf, buffers, base_dir, normal_info, warn, "normalTexture"),
        "normal_scale": float((normal_info or {}).get("scale", 1.0)),
        "occlusion": _decode_texture(gltf, buffers, base_dir, occlusion_info, warn, "occlusionTexture"),
        "occlusion_strength": float((occlusion_info or {}).get("strength", 1.0)),
        "wrap": texture_wrap(gltf, pbr.get("baseColorTexture")),
        "emissive_wrap": texture_wrap(gltf, mat.get("emissiveTexture")),
        "metallic_roughness_wrap": texture_wrap(gltf, mr_info),
        "normal_wrap": texture_wrap(gltf, normal_info),
        "occlusion_wrap": texture_wrap(gltf, occlusion_info),
        "filter": texture_filter(gltf, pbr.get("baseColorTexture")),
        "emissive_filter": texture_filter(gltf, mat.get("emissiveTexture")),
        "metallic_roughness_filter": texture_filter(gltf, mr_info),
        "normal_filter": texture_filter(gltf, normal_info),
        "occlusion_filter": texture_filter(gltf, occlusion_info),
    }
