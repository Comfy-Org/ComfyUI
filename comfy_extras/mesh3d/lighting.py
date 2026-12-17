"""Lighting shared by the 3D render nodes, term by term as the three.js r186 shaders that draw the Load 3D
viewer: light colors and falloff (WebGLLights, getDistanceAttenuation), spot cones (getSpotAttenuation), the
ambient / hemisphere environment, MeshStandardMaterial's metal/roughness BRDF (lights_physical_pars_fragment),
and ray-traced shadows over a triangle BVH."""

import functools
import math

import numpy as np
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


def light_contribution(light, P, N, tri, bvh, dev, shadow_samples, geometric_normal=None):
    """(irradiance, direction to the light) per point: light color x intensity x saturate(N . L) x falloff x
    unshadowed fraction. Shadow rays leave along geometric_normal (default N), so normal-mapped normals do not
    move them."""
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
        offset_normal = N if geometric_normal is None else geometric_normal
        visible[lit] = 1.0 - _shadow_fraction(
            light, P[lit], offset_normal[lit], L[lit], None if dist is None else dist[lit], tri, bvh,
            shadow_samples)
    factor = ndl * atten * visible
    return color[None, :] * factor[:, None], L


DIELECTRIC_F0 = 0.04
MIN_ROUGHNESS = 0.0525
_DFG_LUT_SIZE = 16
_DFG_LUT_SAMPLES = 4096


def _hammersley(n):
    bits = np.arange(n, dtype=np.uint32)
    bits = (bits << 16) | (bits >> 16)
    bits = ((bits & 0x55555555) << 1) | ((bits & 0xAAAAAAAA) >> 1)
    bits = ((bits & 0x33333333) << 2) | ((bits & 0xCCCCCCCC) >> 2)
    bits = ((bits & 0x0F0F0F0F) << 4) | ((bits & 0xF0F0F0F0) >> 4)
    bits = ((bits & 0x00FF00FF) << 8) | ((bits & 0xFF00FF00) >> 8)
    return np.arange(n) / n, bits.astype(np.float64) / 2.0 ** 32


@functools.lru_cache(maxsize=1)
def _dfg_lut() -> np.ndarray:
    """three.js r186's DFGLUTData: the split-sum GGX scale and bias (Karis 2013) at the centres of a 16 x 16 grid,
    rows dotNV and columns roughness, from 4096 Hammersley importance samples per texel."""
    u1, u2 = _hammersley(_DFG_LUT_SAMPLES)
    centres = (np.arange(_DFG_LUT_SIZE) + 0.5) / _DFG_LUT_SIZE
    rough, nv = np.meshgrid(centres, centres)
    alpha = (rough * rough)[..., None]
    a2 = alpha * alpha
    nv = nv[..., None]
    phi = 2.0 * np.pi * u1
    cos_h = np.sqrt((1.0 - u2) / (1.0 + (a2 - 1.0) * u2))
    sin_h = np.sqrt(1.0 - cos_h * cos_h)
    sin_v = np.sqrt(1.0 - nv * nv)
    vh = sin_h * np.cos(phi) * sin_v + cos_h * nv
    nl = 2.0 * vh * cos_h - nv
    valid = nl > 0.0
    nl = np.clip(nl, 0.0, 1.0)
    vh = np.clip(vh, 0.0, 1.0)
    vis = 0.5 / np.maximum(nl * np.sqrt(nv * nv * (1.0 - a2) + a2) + nv * np.sqrt(nl * nl * (1.0 - a2) + a2), 1e-12)
    weight = np.where(valid, vis * 4.0 * nl * vh / np.maximum(cos_h, 1e-12), 0.0)
    fresnel = (1.0 - vh) ** 5
    return np.stack([((1.0 - fresnel) * weight).mean(-1), (fresnel * weight).mean(-1)], -1).astype(np.float32)


def sample_dfg(roughness, dot_nv):
    """Bilinear lookup of the DFG table at (roughness, dotNV) with edge clamping, as three.js samples dfgLUT; [K, 2]."""
    lut = torch.from_numpy(_dfg_lut()).to(roughness.device).permute(2, 0, 1)[None]
    grid = torch.stack([roughness, dot_nv], -1).view(1, 1, -1, 2) * 2.0 - 1.0
    return torch.nn.functional.grid_sample(lut, grid, mode="bilinear", padding_mode="border",
                                           align_corners=False)[0, :, 0, :].t()


def _f_schlick(f0, f90, dot_vh):
    fresnel = torch.exp2((-5.55473 * dot_vh - 6.98316) * dot_vh)[:, None]
    return f0 * (1.0 - fresnel) + f90 * fresnel


def _brdf_ggx(L, V, N, f0, roughness):
    alpha = roughness * roughness
    a2 = alpha * alpha
    H = torch.nn.functional.normalize(L + V, dim=-1, eps=1e-6)
    dot_nl = (N * L).sum(-1).clamp(0.0, 1.0)
    dot_nv = (N * V).sum(-1).clamp(0.0, 1.0)
    dot_nh = (N * H).sum(-1).clamp(0.0, 1.0)
    dot_vh = (V * H).sum(-1).clamp(0.0, 1.0)
    gv = dot_nl * torch.sqrt(a2 + (1.0 - a2) * dot_nv * dot_nv)
    gl = dot_nv * torch.sqrt(a2 + (1.0 - a2) * dot_nl * dot_nl)
    visibility = 0.5 / (gv + gl).clamp_min(1e-6)
    denom = dot_nh * dot_nh * (a2 - 1.0) + 1.0
    distribution = a2 / (math.pi * denom * denom)
    return _f_schlick(f0, 1.0, dot_vh) * (visibility * distribution)[:, None], dot_vh


class PhysicalSurface:
    """MeshStandardMaterial shading at hit points, as three.js r186 builds PhysicalMaterial (lights_physical_fragment)
    with specular intensity 1 and IOR 1.5: roughness = min(max(roughness, 0.0525) + geometry_roughness, 1),
    RE_Direct_Physical for each light (GGX specular with multi-scattering compensation, Lambert diffuse times
    1 - F) and RE_IndirectDiffuse_Physical for the ambient environment."""

    def __init__(self, albedo, metalness, roughness, N, V, geometry_roughness=None):
        self.N, self.V = N, V
        metalness = metalness.clamp(0.0, 1.0)[:, None]
        roughness = roughness.clamp_min(MIN_ROUGHNESS)
        if geometry_roughness is not None:
            roughness = roughness + geometry_roughness
        self.roughness = roughness.clamp(MIN_ROUGHNESS, 1.0)
        self.diffuse = albedo * (1.0 - metalness) / math.pi
        self.f0 = DIELECTRIC_F0 + (albedo - DIELECTRIC_F0) * metalness
        dfg = sample_dfg(self.roughness, (N * V).sum(-1).clamp(0.0, 1.0))
        ess = dfg.sum(-1, keepdim=True)
        self.multi_scattering = 1.0 + self.f0 * (1.0 / ess.clamp_min(1e-4) - 1.0)
        single = DIELECTRIC_F0 * dfg[:, 0:1] + dfg[:, 1:2]
        f_avg = DIELECTRIC_F0 + (1.0 - DIELECTRIC_F0) / 21.0
        multi = single * f_avg / (1.0 - (1.0 - ess) * f_avg) * (1.0 - ess)
        self.ambient_diffuse = self.diffuse * (1.0 - single - multi)

    def direct(self, irradiance, L):
        specular, dot_vh = _brdf_ggx(L, self.V, self.N, self.f0, self.roughness)
        fresnel = _f_schlick(torch.full_like(self.f0, DIELECTRIC_F0), 1.0, dot_vh)
        return irradiance * (specular * self.multi_scattering + self.diffuse * (1.0 - fresnel))

    def ambient(self, irradiance, occlusion=None):
        """Ambient diffuse, times the aoMap factor (R - 1) x strength + 1 when given, as aomap_fragment."""
        light = irradiance * self.ambient_diffuse
        return light if occlusion is None else light * occlusion[:, None]
