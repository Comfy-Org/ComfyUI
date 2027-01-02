"""Lighting shared by the 3D render nodes, term by term as the three.js r186 shaders that draw the Load 3D
viewer: light colors and falloff (WebGLLights, getDistanceAttenuation), spot cones (getSpotAttenuation), the
ambient / hemisphere environment, and ray-traced shadows over a triangle BVH."""

import math

import torch

import comfy.model_management
from comfy_api.latest import IO
from comfy_extras.mesh3d.raycast import any_hit_rays_bvh
from comfy_extras.nodes_images import srgb_to_linear

LIGHT_TYPES = ("directional", "point", "spot")

_DEFAULT_LIGHT_POSITION = (0.0, 1.8, 1.8)
_MIN_OUTER_CONE = 1.0
_MAX_CONE = 90.0


def hex_to_rgb01(color):
    s = str(color or "#ffffff").lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    try:
        return [int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    except ValueError:
        return [1.0, 1.0, 1.0]


def hex_to_linear_rgb(color):
    return srgb_to_linear(torch.tensor(hex_to_rgb01(color))).tolist()


def _vec3(d, default=(0.0, 0.0, 0.0)):
    d = d or {}
    return [float(d.get(k, dv)) for k, dv in zip(("x", "y", "z"), default)]


def _spot_cone_angles(light) -> tuple[float, float]:
    outer = min(max(float(light.get("outerConeAngle", 45.0)), _MIN_OUTER_CONE), _MAX_CONE)
    inner = min(max(float(light.get("innerConeAngle", 30.0)), 0.0), outer)
    return inner, outer


def normalize_light(light):
    kind = str(light.get("type", "directional"))
    if kind not in LIGHT_TYPES:
        raise ValueError(f"Unsupported light type '{kind}'. Supported: {', '.join(LIGHT_TYPES)}")
    inner_cone, outer_cone = _spot_cone_angles(light)
    return {
        "type": kind,
        "color": hex_to_linear_rgb(light.get("color")),
        "intensity": max(0.0, float(light.get("intensity", 1.0))),
        "position": _vec3(light.get("position"), _DEFAULT_LIGHT_POSITION),
        "target": _vec3(light.get("target")),
        "range": max(0.0, float(light.get("range", 0.0) or 0.0)),
        "inner_cone": inner_cone,
        "outer_cone": outer_cone,
        "radius": max(0.0, float(light.get("radius", 0.0) or 0.0)),
        "cast_shadow": bool(light.get("castShadow", True)),
    }


def clean_light(light) -> IO.Load3DLightInfo.LightInfo:
    kind = str(light.get("type", "directional"))
    if kind not in LIGHT_TYPES:
        raise ValueError(f"Unsupported light type '{kind}'. Supported: {', '.join(LIGHT_TYPES)}")
    cleaned: IO.Load3DLightInfo.LightInfo = {
        "type": kind,
        "color": str(light.get("color", "#ffffff")),
        "intensity": max(0.0, float(light.get("intensity", 1.0))),
    }
    x, y, z = _vec3(light.get("position"), _DEFAULT_LIGHT_POSITION)
    cleaned["position"] = {"x": x, "y": y, "z": z}
    if kind != "point":
        tx, ty, tz = _vec3(light.get("target"))
        cleaned["target"] = {"x": tx, "y": ty, "z": tz}
    if kind != "directional":
        rng = float(light.get("range", 0.0) or 0.0)
        if rng > 0.0:
            cleaned["range"] = rng
    if kind == "spot":
        cleaned["innerConeAngle"], cleaned["outerConeAngle"] = _spot_cone_angles(light)
    radius = float(light.get("radius", 0.0) or 0.0)
    if radius > 0.0:
        cleaned["radius"] = radius
    if light.get("castShadow", True) is False:
        cleaned["castShadow"] = False
    return cleaned


def light_info_lights(light_info) -> list[dict]:
    return [light for light in ((light_info or {}).get("lights") or []) if isinstance(light, dict)]


def normalize_environment(environment):
    if not isinstance(environment, dict):
        return None
    color = environment.get("color", "#ffffff")
    return {
        "sky": hex_to_linear_rgb(color),
        "ground": hex_to_linear_rgb(environment.get("groundColor", color)),
        "intensity": max(0.0, float(environment.get("intensity", 1.0))),
    }


def environment_contribution(environment, N, dev):
    if environment is None:
        return torch.zeros_like(N)
    sky = torch.tensor(environment["sky"], device=dev)
    ground = torch.tensor(environment["ground"], device=dev)
    up_mix = N[:, 1:2] * 0.5 + 0.5
    return (ground + (sky - ground) * up_mix) * environment["intensity"]


def _vogel_disk(n, dev):
    i = torch.arange(n, device=dev, dtype=torch.float32) + 0.5
    r = torch.sqrt(i / n)
    theta = i * 2.399963229728653
    return torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=-1)


def _per_point_rotation(P):
    h = torch.sin((P * torch.tensor([12.9898, 78.233, 37.719], device=P.device)).sum(-1)) * 43758.5453
    return (h - h.floor()) * (2.0 * math.pi)


def _tangent_frame(L):
    up = torch.tensor([0.0, 1.0, 0.0], device=L.device).expand_as(L)
    side = torch.tensor([1.0, 0.0, 0.0], device=L.device).expand_as(L)
    helper = torch.where(L[:, 1:2].abs() < 0.9, up, side)
    t1 = torch.nn.functional.normalize(torch.cross(L, helper, dim=-1), dim=-1, eps=1e-6)
    t2 = torch.cross(L, t1, dim=-1)
    return t1, t2


def _shadow_fraction(light, P, N, L, dist, tri, bvh, samples):
    dev = P.device
    origin = P + N * 1e-3
    radius = light["radius"]
    if radius <= 0.0 or samples <= 1:
        tmax = torch.full((P.shape[0],), 1e30, device=dev) if dist is None else dist - 1e-3
        return any_hit_rays_bvh(origin, L, tri, bvh, tmin=1e-4, tmax=tmax).float()
    t1, t2 = _tangent_frame(L)
    phi = _per_point_rotation(P)
    cos_phi, sin_phi = torch.cos(phi)[:, None], torch.sin(phi)[:, None]
    blocked = torch.zeros(P.shape[0], device=dev)
    for ox, oy in _vogel_disk(samples, dev).tolist():
        comfy.model_management.throw_exception_if_processing_interrupted()
        u = ox * cos_phi - oy * sin_phi
        v = ox * sin_phi + oy * cos_phi
        offset = t1 * u + t2 * v
        if dist is None:
            spread = math.tan(math.radians(radius) * 0.5)
            dirs = torch.nn.functional.normalize(L + offset * spread, dim=-1, eps=1e-6)
            tmax = torch.full((P.shape[0],), 1e30, device=dev)
        else:
            to_sample = L * dist[:, None] + offset * radius
            tmax = to_sample.norm(dim=-1) - 1e-3
            dirs = to_sample / tmax.clamp_min(1e-6)[:, None]
        blocked += any_hit_rays_bvh(origin, dirs, tri, bvh, tmin=1e-4, tmax=tmax).float()
    return blocked / samples


def light_contribution(light, P, N, tri, bvh, dev, shadow_samples):
    color = torch.tensor(light["color"], device=dev) * light["intensity"]
    pos = torch.tensor(light["position"], device=dev)
    if light["type"] == "directional":
        L = torch.nn.functional.normalize(
            pos - torch.tensor(light["target"], device=dev), dim=-1, eps=1e-6).expand_as(P)
        atten = torch.ones(P.shape[0], device=dev)
        dist = None
    else:
        to_light = pos[None, :] - P
        dist = to_light.norm(dim=-1).clamp_min(1e-4)
        L = to_light / dist[:, None]
        atten = 1.0 / dist.square().clamp_min(0.01)
        if light["range"] > 0.0:
            win = (1.0 - (dist / light["range"]).pow(4)).clamp(0.0, 1.0)
            atten = atten * win.square()
        if light["type"] == "spot":
            aim = torch.nn.functional.normalize(
                torch.tensor(light["target"], device=dev) - pos, dim=-1, eps=1e-6)
            cos_outer = math.cos(math.radians(light["outer_cone"]))
            cos_inner = math.cos(math.radians(light["inner_cone"]))
            cos_dir = (-L * aim[None, :]).sum(-1)
            t = ((cos_dir - cos_outer) / max(cos_inner - cos_outer, 1e-6)).clamp(0.0, 1.0)
            atten = atten * (t * t * (3.0 - 2.0 * t))
    ndl = (N * L).sum(-1).clamp_min(0.0)
    lit = (ndl > 0.0) & (atten > 0.0)
    visible = torch.ones(P.shape[0], device=dev)
    if light["cast_shadow"] and bool(lit.any()):
        visible[lit] = 1.0 - _shadow_fraction(
            light, P[lit], N[lit], L[lit], None if dist is None else dist[lit], tri, bvh,
            shadow_samples)
    factor = ndl * atten * visible
    return color[None, :] * factor[:, None]
