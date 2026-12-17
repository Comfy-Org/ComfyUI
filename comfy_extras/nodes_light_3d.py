import logging
import math

import torch
from typing_extensions import override

import comfy.model_management
from comfy_api.latest import ComfyExtension, IO
from comfy_extras.mesh3d.lighting import (
    clean_light,
    environment_contribution,
    hex_to_rgb01,
    light_contribution,
    light_info_lights,
    normalize_environment,
    normalize_light,
    PhysicalSurface,
)
from comfy_extras.nodes_camera import camera_list
from comfy_extras.nodes_images import linear_to_srgb, srgb_to_linear
from comfy_extras.nodes_mesh_postprocess import (
    _barycentric,
    _build_triangle_bvh,
    _closest_hit_rays_bvh,
    _geometry_roughness,
    _mesh_view_camera,
    _pixel_rays,
    _quad_neighbour_pixels,
    _view_rays,
)

_DEFAULT_EYE = (0.0, 6.0, 8.0)
_DEFAULT_TARGET = (0.0, -0.5, 0.0)
_DEFAULT_FOV = 35.0


_SPHERE_ALBEDO, _GROUND_ALBEDO = srgb_to_linear(torch.tensor([0.8, 0.541])).tolist()
_SPHERE_ROUGHNESS, _GROUND_ROUGHNESS = 0.8, 1.0
_SKY_COLOR = '#8a8a8a'
_DEFAULT_AMBIENT_SKY = '#ffffff'
_DEFAULT_AMBIENT_GROUND = '#808080'
_DEFAULT_AMBIENT = 0.2
EDITOR_ENVIRONMENT = {"color": _DEFAULT_AMBIENT_SKY, "groundColor": _DEFAULT_AMBIENT_GROUND,
                      "intensity": _DEFAULT_AMBIENT}


def _uv_sphere(radius=1.0, center=(0.0, 0.0, 0.0), segments=48):
    rings, sectors = segments, segments
    theta = torch.linspace(0.0, math.pi, rings + 1)
    phi = torch.linspace(0.0, 2.0 * math.pi, sectors + 1)[:-1]
    st, ct = torch.sin(theta), torch.cos(theta)
    sp, cp = torch.sin(phi), torch.cos(phi)
    n = torch.stack([st[:, None] * sp[None, :], ct[:, None].expand(-1, sectors), st[:, None] * cp[None, :]], dim=-1)
    n = torch.nn.functional.normalize(n.reshape(-1, 3), dim=-1, eps=1e-6)
    v = n * radius + torch.tensor(center)
    idx = torch.arange((rings + 1) * sectors).reshape(rings + 1, sectors)
    nxt = torch.roll(idx, shifts=-1, dims=1)
    a, b = idx[:-1], idx[1:]
    c, d = nxt[:-1], nxt[1:]
    faces = torch.cat([torch.stack([a, b, d], dim=-1).reshape(-1, 3),
                       torch.stack([a, d, c], dim=-1).reshape(-1, 3)], dim=0)
    return v.float(), faces.long(), n.float()


def _ground_plane(size=100.0, y=-1.0):
    h = size * 0.5
    v = torch.tensor([[-h, y, -h], [-h, y, h], [h, y, h], [h, y, -h]], dtype=torch.float32)
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.long)
    n = torch.tensor([[0.0, 1.0, 0.0]] * 4, dtype=torch.float32)
    return v, faces, n


def _render_light_camera(camera_info) -> dict:
    """The camera Render Light renders from: the first camera of camera_info (one camera, or a list from Create
    Camera Orbit) with a missing position, target or fov taken from the studio view, else the studio view."""
    studio = {"position": dict(zip("xyz", _DEFAULT_EYE)), "target": dict(zip("xyz", _DEFAULT_TARGET)),
              "fov": _DEFAULT_FOV, "zoom": 1.0, "cameraType": "perspective"}
    cameras = camera_list(camera_info) if camera_info is not None else []
    if len(cameras) > 1:
        logging.warning("RenderLight: %d cameras connected; rendering the first. Connect a single camera, or use "
                        "Render Mesh for one image per camera.", len(cameras))
    if not cameras:
        return studio
    camera = cameras[0]
    return {**camera, "position": camera.get("position") or studio["position"],
            "target": camera.get("target") or studio["target"], "fov": camera.get("fov") or _DEFAULT_FOV}


class CreateLightInfo(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="CreateLightInfo",
            display_name="Create Light Info",
            search_aliases=["light position", "make light info", "directional light",
                            "point light", "spot light"],
            category="3d/light",
            is_experimental=True,
            description="Edit one or more lights (directional, point, spot) in an interactive "
                        "3D studio preview. Coordinates are the viewer's world space "
                        "(right-handed, Y-up).",
            inputs=[
                IO.LightInfoPreview.Input(
                    "editor_state",
                    tooltip="Lights edited in the interactive 3D preview."),
            ],
            outputs=[IO.Load3DLightInfo.Output(display_name="light_info")],
        )

    @classmethod
    def execute(cls, editor_state=None) -> IO.NodeOutput:
        return IO.NodeOutput({"lights": [clean_light(light) for light in (editor_state or [])
                                         if isinstance(light, dict)],
                              "environment": dict(EDITOR_ENVIRONMENT)})


class RenderLight(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="RenderLight",
            display_name="Render Light",
            search_aliases=["light preview", "sphere light render", "render lighting",
                            "lighting reference"],
            category="3d/light",
            is_experimental=True,
            description="Ray-casts a studio scene (clay sphere on a ground plane) lit by the "
                        "connected light_info: Lambert shading with soft shadows, distance "
                        "falloff, and spot cones, all lights accumulated, matching the Create "
                        "Light Info preview. Also outputs one image per light. Useful as a "
                        "lighting reference. The camera comes from an optional camera_info.",
            inputs=[
                IO.Load3DLightInfo.Input("light_info",
                                         tooltip="One or more lights from Create Light Info nodes."),
                IO.Int.Input("width", default=1024, min=64, max=4096, step=8),
                IO.Int.Input("height", default=1024, min=64, max=4096, step=8),
                IO.Float.Input("ambient", default=_DEFAULT_AMBIENT, min=0.0, max=1.0, step=0.01,
                               tooltip="Hemisphere fill light strength so unlit areas are not "
                                       "pitch black. Surfaces facing up get sky_color, facing "
                                       "down get ground_color."),
                IO.Color.Input("sky_color", default=_DEFAULT_AMBIENT_SKY,
                               tooltip="Fill light color from above."),
                IO.Color.Input("ground_color", default=_DEFAULT_AMBIENT_GROUND,
                               tooltip="Fill light color from below."),
                IO.Int.Input("shadow_samples", default=16, min=1, max=64,
                             tooltip="Shadow rays per pixel for lights with a radius (soft shadows). "
                                     "1 = hard shadows."),
                IO.Load3DCamera.Input("camera_info", optional=True,
                                      tooltip="Camera from a Load3D / Preview3D viewer or a "
                                              "Create Camera Info node. If none is connected, "
                                              "the default studio view is used."),
            ],
            outputs=[
                IO.Image.Output(display_name="image"),
                IO.Image.Output(display_name="per_light",
                                tooltip="One image per light, in light_info order, with only "
                                        "that light's contribution and no ambient."),
            ],
        )

    @classmethod
    def execute(cls, light_info, width, height, ambient, sky_color=_DEFAULT_AMBIENT_SKY,
                ground_color=_DEFAULT_AMBIENT_GROUND, shadow_samples=16,
                camera_info=None) -> IO.NodeOutput:
        dev = comfy.model_management.get_torch_device()
        lights = [normalize_light(light) for light in light_info_lights(light_info)]
        environment = normalize_environment(
            {"color": sky_color, "groundColor": ground_color, "intensity": ambient})

        sv, sf, sn = _uv_sphere()
        gv, gf, gn = _ground_plane()
        verts = torch.cat([sv, gv]).to(dev)
        faces = torch.cat([sf, gf + sv.shape[0]]).to(dev)
        normals = torch.cat([sn, gn]).to(dev)
        sphere_face_count = sf.shape[0]
        is_sphere = torch.arange(faces.shape[0], device=dev) < sphere_face_count
        albedo_per_face = torch.where(is_sphere, _SPHERE_ALBEDO, _GROUND_ALBEDO)
        roughness_per_face = torch.where(is_sphere, _SPHERE_ROUGHNESS, _GROUND_ROUGHNESS)

        tri = verts[faces]
        bvh = _build_triangle_bvh(tri)

        eye, f, r, u, fov_rad, ortho_half = _mesh_view_camera(_render_light_camera(camera_info), dev)
        H, W = int(height), int(width)
        out_dev = comfy.model_management.intermediate_device()
        free = comfy.model_management.get_free_memory(dev)
        ray_chunk = int(min(1 << 22, max(1 << 20, (free * 0.25) / 400)))

        bg_rgb = torch.tensor(hex_to_rgb01(_SKY_COLOR), device=out_dev)
        img = bg_rgb[None, :].repeat(H * W, 1)
        per_light = [bg_rgb[None, :].repeat(H * W, 1) for _ in lights]
        for s in range(0, H * W, ray_chunk):
            comfy.model_management.throw_exception_if_processing_interrupted()
            e = min(s + ray_chunk, H * W)
            o, d = _view_rays(eye, f, r, u, fov_rad, H, W, ortho_half, s, e)
            t_hit, face, hit = _closest_hit_rays_bvh(o, d, tri, bvh, tmin=1e-5, tmax=1e30)
            if not bool(hit.any()):
                continue
            fh = face[hit].clamp_min(0)
            P = o[hit] + t_hit[hit, None] * d[hit]
            bary = _barycentric(P, tri[fh])
            def normal_at(b, fh=fh):
                return torch.nn.functional.normalize((b[:, :, None] * normals[faces[fh]]).sum(1), dim=-1, eps=1e-6)

            N = normal_at(bary)
            pixel = torch.arange(s, e, device=dev)[hit]
            neighbour_rays = [_pixel_rays(eye, f, r, u, fov_rad, H, W, ortho_half, i)
                              for i in _quad_neighbour_pixels(pixel, H, W)]
            geometry_roughness = _geometry_roughness(tri[fh], normal_at, N, neighbour_rays, torch.stack([r, u, f]))
            surface = PhysicalSurface(albedo_per_face[fh, None].expand(-1, 3), torch.zeros_like(P[:, 0]),
                                      roughness_per_face[fh], N, -d[hit], geometry_roughness)
            radiance = surface.ambient(environment_contribution(environment, N, dev))
            hit_out = hit.to(out_dev)
            for light, buf in zip(lights, per_light):
                comfy.model_management.throw_exception_if_processing_interrupted()
                contribution = surface.direct(*light_contribution(light, P, N, tri, bvh, dev, shadow_samples))
                radiance = radiance + contribution
                local = buf[s:e]
                local[hit_out] = linear_to_srgb(contribution).to(out_dev)
            local = img[s:e]
            local[hit_out] = linear_to_srgb(radiance).to(out_dev)

        image = img.reshape(H, W, 3)[None]
        per_light_images = (torch.stack([buf.reshape(H, W, 3) for buf in per_light])
                            if per_light else image)
        return IO.NodeOutput(image, per_light_images)


class Light3DExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [CreateLightInfo, RenderLight]


async def comfy_entrypoint() -> Light3DExtension:
    return Light3DExtension()
