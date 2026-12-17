import json
import math
import struct
import sys
from io import BytesIO
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from PIL import Image

from comfy.cli_args import args as cli_args  # noqa: E402

if not torch.cuda.is_available():
    cli_args.cpu = True

previous_server = sys.modules.get("server")
sys.modules["server"] = MagicMock()
import comfy_extras.nodes_images  # noqa: E402,F401
import comfy_extras.nodes_light_3d  # noqa: E402,F401
from comfy_api.latest import Types  # noqa: E402
from comfy_extras.mesh3d.fileio import gltf_pose, gltf_read  # noqa: E402
from comfy_extras.nodes_load_3d import Load3DAdvanced  # noqa: E402
from comfy_extras.nodes_mesh_io import Get3DComponents  # noqa: E402
from comfy_extras.nodes_light_3d import CreateLightInfo  # noqa: E402
from comfy_extras.nodes_mesh_postprocess import (  # noqa: E402
    ApplyTextureToMesh,
    MeshSmoothNormals,
    RenderMesh,
    GLTF_LINEAR,
    GLTF_LINEAR_MIPMAP_LINEAR,
    _geometry_roughness,
    _material_slot_surface,
    _MipTextures,
    _process_mesh_batch,
    _quad_neighbour_pixels,
    _render_mesh_surface,
    _view_rays,
    _wrap_uv,
)
from comfy_extras.mesh3d import lighting  # noqa: E402
if previous_server is None:
    sys.modules.pop("server")
else:
    sys.modules["server"] = previous_server

QUAD_POSITIONS = np.array([[-1, 0, 0], [1, 0, 0], [1, 2, 0], [-1, 2, 0]], np.float32)
QUAD_FACES = np.array([0, 1, 2, 0, 2, 3], np.uint16)
QUAD_UVS = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32)
FRONT_CAMERA = {"position": {"x": 0, "y": 1, "z": 5}, "target": {"x": 0, "y": 1, "z": 0},
                "zoom": 1, "cameraType": "perspective", "fov": 35}
LEFT, RIGHT = (32, 20), (32, 44)


class GltfBuilder:
    def __init__(self):
        self.blob = bytearray()
        self.gltf = {"asset": {"version": "2.0"}, "buffers": [], "bufferViews": [], "accessors": []}

    def accessor(self, array: np.ndarray, type_: str, component: int) -> int:
        while len(self.blob) % 4:
            self.blob.append(0)
        data = np.ascontiguousarray(array).tobytes()
        self.gltf["bufferViews"].append({"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(data)})
        self.blob.extend(data)
        count = array.shape[0] if type_ != "SCALAR" else array.size
        self.gltf["accessors"].append({"bufferView": len(self.gltf["bufferViews"]) - 1, "componentType": component,
                                       "count": count, "type": type_})
        return len(self.gltf["accessors"]) - 1

    def vec3(self, a):
        return self.accessor(np.asarray(a, np.float32), "VEC3", 5126)

    def png(self, rgb) -> int:
        buf = BytesIO()
        Image.fromarray(np.asarray(rgb, np.uint8)).save(buf, format="PNG")
        data = buf.getvalue()
        while len(self.blob) % 4:
            self.blob.append(0)
        self.gltf["bufferViews"].append({"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(data)})
        self.blob.extend(data)
        self.gltf.setdefault("images", []).append(
            {"bufferView": len(self.gltf["bufferViews"]) - 1, "mimeType": "image/png"})
        self.gltf.setdefault("textures", []).append({"source": len(self.gltf["images"]) - 1})
        return len(self.gltf["textures"]) - 1

    def quad_primitive(self, offset=(0.0, 0.0, 0.0), material=None, extra_attrs=None, uvs=QUAD_UVS):
        prim = {"attributes": {"POSITION": self.vec3(QUAD_POSITIONS + np.asarray(offset, np.float32)),
                               "TEXCOORD_0": self.accessor(np.asarray(uvs, np.float32), "VEC2", 5126),
                               **(extra_attrs or {})},
                "indices": self.accessor(QUAD_FACES, "SCALAR", 5123)}
        if material is not None:
            prim["material"] = material
        return prim

    def glb(self) -> bytes:
        while len(self.blob) % 4:
            self.blob.append(0)
        self.gltf["buffers"] = [{"byteLength": len(self.blob)}]
        js = json.dumps(self.gltf).encode()
        js += b" " * (-len(js) % 4)
        body = (struct.pack("<II", len(js), 0x4E4F534A) + js
                + struct.pack("<II", len(self.blob), 0x004E4942) + bytes(self.blob))
        return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def z_rotation(degrees):
    half = math.radians(degrees) / 2
    return [0.0, 0.0, math.sin(half), math.cos(half)]


def skinned_quad_glb() -> bytes:
    """Quad whose top edge follows an 'elbow' joint at y=1; clip 'bend' turns it 90 degrees about +Z over 1s."""
    b = GltfBuilder()
    joints = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], np.uint8)
    weights = np.array([[1, 0, 0, 0]] * 4, np.float32)
    prim = b.quad_primitive(extra_attrs={"JOINTS_0": b.accessor(joints, "VEC4", 5121),
                                         "WEIGHTS_0": b.accessor(weights, "VEC4", 5126)})
    ibm = np.stack([np.eye(4), np.array([[1, 0, 0, 0], [0, 1, 0, -1], [0, 0, 1, 0], [0, 0, 0, 1]])])
    ibm_acc = b.accessor(ibm.transpose(0, 2, 1).reshape(-1, 16).astype(np.float32), "MAT4", 5126)
    times = b.accessor(np.array([0.0, 1.0], np.float32), "SCALAR", 5126)
    rotations = b.accessor(np.array([z_rotation(0), z_rotation(90)], np.float32), "VEC4", 5126)
    b.gltf.update({
        "scene": 0,
        "scenes": [{"nodes": [0, 2]}],
        "nodes": [{"name": "root", "children": [1]},
                  {"name": "elbow", "translation": [0, 1, 0]},
                  {"name": "body", "mesh": 0, "skin": 0, "translation": [5, 0, 0]}],
        "meshes": [{"primitives": [prim]}],
        "skins": [{"joints": [0, 1], "inverseBindMatrices": ibm_acc}],
        "animations": [{"name": "bend", "channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}],
                        "samplers": [{"input": times, "output": rotations}]}],
    })
    return b.glb()


def two_material_glb() -> bytes:
    """Left quad: red texture. Right quad: unlit blue factor. Placed side by side at z=0."""
    b = GltfBuilder()
    red = b.png(np.full((2, 2, 3), (255, 0, 0)))
    b.gltf["materials"] = [
        {"pbrMetallicRoughness": {"baseColorTexture": {"index": red}, "metallicFactor": 0}},
        {"pbrMetallicRoughness": {"baseColorFactor": [0, 0, 1, 1]}, "extensions": {"KHR_materials_unlit": {}}},
    ]
    b.gltf.update({
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [b.quad_primitive((-1, 0, 0), material=0),
                                   b.quad_primitive((1, 0, 0), material=1)]}],
    })
    return b.glb()


def rigid_animated_glb() -> bytes:
    """Unskinned quad moved +2 on X by clip 'slide' at t=1."""
    b = GltfBuilder()
    times = b.accessor(np.array([0.0, 1.0], np.float32), "SCALAR", 5126)
    moves = b.vec3([[0, 0, 0], [2, 0, 0]])
    b.gltf.update({
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [b.quad_primitive()]}],
        "animations": [{"name": "slide", "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
                        "samplers": [{"input": times, "output": moves, "interpolation": "STEP"}]}],
    })
    return b.glb()


def file3d(data: bytes, fmt: str = "glb") -> Types.File3D:
    return Types.File3D(BytesIO(data), fmt)


def get_mesh(data: bytes, model_3d_info=None):
    return Get3DComponents.execute(file3d(data), model_3d_info=model_3d_info).result[0]


def render(mesh, mode="texture", **kwargs):
    image, mask = RenderMesh.execute(mesh, mode, 64, 64, "#102030", camera_info=FRONT_CAMERA, **kwargs).result
    return image[0].float(), mask[0].float()


def posed_positions(glb: bytes, clip, t):
    gltf, bin_chunk = gltf_read.parse_container(glb)
    buffers = gltf_read.load_buffers(gltf, bin_chunk, None)
    pose = gltf_pose.sample_pose(gltf, buffers, clip, t) if clip is not None else None
    return gltf_read.load_scene_geometry(gltf, buffers, lambda *_: None, pose)


def behind_light():
    return {"type": "directional", "color": "#ffffff", "intensity": 3.0,
            "position": {"x": 0, "y": 1, "z": -10}, "target": {"x": 0, "y": 1, "z": 0}}


class TestSampleChannel:
    times = np.array([0.0, 1.0, 2.0])

    @pytest.mark.parametrize("interpolation, t, expected", [
        ("LINEAR", 0.5, 5.0),
        ("LINEAR", -1.0, 0.0),
        ("LINEAR", 9.0, 20.0),
        ("STEP", 1.9, 10.0),
    ])
    def test_scalar_keys(self, interpolation, t, expected):
        values = np.array([[0.0], [10.0], [20.0]])
        assert gltf_pose.sample_channel(self.times, values, interpolation, "translation", t)[0] == pytest.approx(expected)

    def test_linear_rotation_slerps_along_the_short_arc(self):
        values = np.array([z_rotation(0), z_rotation(90), z_rotation(180)])
        q = gltf_pose.sample_channel(self.times, values, "LINEAR", "rotation", 0.5)
        assert q == pytest.approx(z_rotation(45))

    def test_cubic_spline_passes_through_keys_and_uses_tangents(self):
        values = np.array([[[0.0], [0.0], [10.0]], [[0.0], [10.0], [0.0]], [[0.0], [20.0], [0.0]]]).reshape(-1, 1)
        assert gltf_pose.sample_channel(self.times, values, "CUBICSPLINE", "translation", 1.0)[0] == pytest.approx(10.0)
        assert gltf_pose.sample_channel(self.times, values, "CUBICSPLINE", "translation", 0.5)[0] == pytest.approx(6.25)


class TestPosedPrimitives:
    def test_bind_pose_ignores_the_skinned_mesh_node_transform(self):
        (prim,) = posed_positions(skinned_quad_glb(), None, 0.0)
        np.testing.assert_allclose(prim["positions"], QUAD_POSITIONS, atol=1e-6)

    def test_clip_time_bends_the_skinned_vertices(self):
        (prim,) = posed_positions(skinned_quad_glb(), 0, 1.0)
        np.testing.assert_allclose(prim["positions"][:2], QUAD_POSITIONS[:2], atol=1e-6)
        np.testing.assert_allclose(prim["positions"][2:], [[-1, 2, 0], [-1, 0, 0]], atol=1e-6)

    def test_halfway_through_the_clip_is_a_partial_bend(self):
        (prim,) = posed_positions(skinned_quad_glb(), 0, 0.5)
        np.testing.assert_allclose(prim["positions"][2], [0, 1 + math.sqrt(2), 0], atol=1e-6)

    def test_rigid_node_animation_moves_the_mesh(self):
        (prim,) = posed_positions(rigid_animated_glb(), 0, 1.0)
        np.testing.assert_allclose(prim["positions"], QUAD_POSITIONS + [2, 0, 0], atol=1e-6)

    def test_mirrored_node_flips_winding(self):
        b = GltfBuilder()
        b.gltf.update({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "scale": [-1, 1, 1]}],
                       "meshes": [{"primitives": [b.quad_primitive()]}]})
        (prim,) = posed_positions(b.glb(), None, 0.0)
        np.testing.assert_array_equal(prim["faces"][0], QUAD_FACES[:3][::-1])


def single_joint_skinned_glb(extra_attrs=None, inverse_bind_count=None) -> bytes:
    b = GltfBuilder()
    joints = np.zeros((4, 4), np.uint8)
    weights = np.array([[1, 0, 0, 0]] * 4, np.float32)
    attrs = {"JOINTS_0": b.accessor(joints, "VEC4", 5121), "WEIGHTS_0": b.accessor(weights, "VEC4", 5126)}
    for name, (values, type_) in (extra_attrs or {}).items():
        attrs[name] = b.accessor(np.asarray(values, np.float32), type_, 5126)
    skin = {"joints": [0, 2]}
    if inverse_bind_count is not None:
        identity = np.tile(np.eye(4, dtype=np.float32).reshape(1, 16), (inverse_bind_count, 1))
        skin["inverseBindMatrices"] = b.accessor(identity, "MAT4", 5126)
    b.gltf.update({"scenes": [{"nodes": [0, 1, 2]}],
                   "nodes": [{"name": "joint"}, {"mesh": 0, "skin": 0}, {"name": "unused joint"}],
                   "meshes": [{"primitives": [b.quad_primitive(extra_attrs=attrs)]}], "skins": [skin]})
    return b.glb()


class TestPosedAttributes:
    def test_skinned_primitives_warn_like_rigid_ones(self):
        b = GltfBuilder()
        joints = np.zeros((4, 4), np.uint8)
        weights = np.array([[1, 0, 0, 0]] * 4, np.float32)
        prim = b.quad_primitive(extra_attrs={"JOINTS_0": b.accessor(joints, "VEC4", 5121),
                                             "WEIGHTS_0": b.accessor(weights, "VEC4", 5126)}, uvs=QUAD_UVS[:2])
        b.gltf.update({"scenes": [{"nodes": [0, 1]}], "nodes": [{"name": "joint"}, {"mesh": 0, "skin": 0}],
                       "meshes": [{"primitives": [prim]}], "skins": [{"joints": [0]}]})
        gltf, bin_chunk = gltf_read.parse_container(b.glb())
        warnings = []
        (posed,) = gltf_read.load_scene_geometry(gltf, gltf_read.load_buffers(gltf, bin_chunk, None),
                                                 lambda key, message: warnings.append(key))
        assert posed["uvs"] is None
        assert "count:TEXCOORD_0" in warnings

    def test_extra_inverse_bind_matrices_are_ignored(self):
        (posed,) = posed_positions(single_joint_skinned_glb(inverse_bind_count=3), None, 0.0)
        np.testing.assert_allclose(posed["positions"], QUAD_POSITIONS, atol=1e-6)

    def test_vertex_colour_alpha_is_kept(self):
        rgba = [[0, 1, 0, 0.5]] * 4
        (posed,) = posed_positions(single_joint_skinned_glb({"COLOR_0": (rgba, "VEC4")}), None, 0.0)
        np.testing.assert_allclose(posed["colors"], rgba)

    @pytest.mark.parametrize("node, normal, tangent", [
        ({"rotation": z_rotation(90)}, [0, 0, 1], [0, 1, 0, 1]),
        ({"rotation": [0.0, math.sin(math.pi / 4), 0.0, math.cos(math.pi / 4)]}, [1, 0, 0], [0, 0, -1, 1]),
        ({"scale": [-1, 1, 1]}, [0, 0, 1], [-1, 0, 0, -1]),
        ({"scale": [1, 1, 4]}, [0, 0, 1], [1, 0, 0, 1]),
    ])
    def test_normals_and_tangents_follow_the_node(self, node, normal, tangent):
        b = GltfBuilder()
        attrs = {"NORMAL": b.vec3([[0, 0, 1]] * 4),
                 "TANGENT": b.accessor(np.array([[1, 0, 0, 1]] * 4, np.float32), "VEC4", 5126)}
        b.gltf.update({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, **node}],
                       "meshes": [{"primitives": [b.quad_primitive(extra_attrs=attrs)]}]})
        (posed,) = posed_positions(b.glb(), None, 0.0)
        np.testing.assert_allclose(posed["normals"][0], normal, atol=1e-6)
        np.testing.assert_allclose(posed["tangents"][0], tangent, atol=1e-6)

    def test_a_flattening_node_keeps_finite_normals(self):
        b = GltfBuilder()
        b.gltf.update({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "scale": [1, 1, 0]}],
                       "meshes": [{"primitives": [b.quad_primitive(extra_attrs={"NORMAL": b.vec3([[0, 0, 1]] * 4)})]}]})
        (posed,) = posed_positions(b.glb(), None, 0.0)
        assert np.isfinite(posed["normals"]).all()

    def test_skinned_normals_follow_the_bones(self):
        b = GltfBuilder()
        joints = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], np.uint8)
        weights = np.array([[1, 0, 0, 0]] * 4, np.float32)
        prim = b.quad_primitive(extra_attrs={"JOINTS_0": b.accessor(joints, "VEC4", 5121),
                                             "WEIGHTS_0": b.accessor(weights, "VEC4", 5126),
                                             "NORMAL": b.vec3([[1, 0, 0]] * 4)})
        b.gltf.update({"scenes": [{"nodes": [0, 2]}],
                       "nodes": [{"children": [1]}, {"rotation": z_rotation(90)}, {"mesh": 0, "skin": 0}],
                       "meshes": [{"primitives": [prim]}], "skins": [{"joints": [0, 1]}]})
        (posed,) = posed_positions(b.glb(), None, 0.0)
        np.testing.assert_allclose(posed["normals"][:2], [[1, 0, 0]] * 2, atol=1e-6)
        np.testing.assert_allclose(posed["normals"][2:], [[0, 1, 0]] * 2, atol=1e-6)


class TestGet3DComponentsAnimation:
    def test_skinned_files_keep_their_authored_normals(self):
        mesh = get_mesh(single_joint_skinned_glb({"NORMAL": ([[0, 0, 1]] * 4, "VEC3")}))
        np.testing.assert_allclose(mesh.normals[0].numpy(), [[0, 0, 1]] * 4, atol=1e-6)

    def test_animation_frame_poses_the_skinned_mesh(self):
        mesh = get_mesh(skinned_quad_glb(), [{"animation": {"clip": 0, "time": 1.0}}])
        np.testing.assert_allclose(mesh.vertices[0, 2:].numpy(), [[-1, 2, 0], [-1, 0, 0]], atol=1e-6)

    @pytest.mark.parametrize("model_3d_info", [None, [{"animation": {"clip": 9, "time": 1.0}}]])
    def test_skinned_meshes_ignore_their_node_transform_like_the_viewer(self, model_3d_info):
        mesh = get_mesh(skinned_quad_glb(), model_3d_info)
        np.testing.assert_allclose(mesh.vertices[0].numpy(), QUAD_POSITIONS, atol=1e-6)

    def test_rigid_animation_moves_the_mesh(self):
        mesh = get_mesh(rigid_animated_glb(), [{"animation": {"clip": 0, "time": 1.0}}])
        np.testing.assert_allclose(mesh.vertices[0].numpy(), QUAD_POSITIONS + [2, 0, 0], atol=1e-6)

    @pytest.mark.parametrize("model_3d_info", [
        None,
        [{"position": {"x": 0, "y": 0, "z": 0}}],
        [{"animation": {"clip": 7, "time": 1.0}}],
    ])
    def test_without_a_usable_animation_frame_the_mesh_is_parsed_as_before(self, model_3d_info):
        unposed = get_mesh(rigid_animated_glb())
        mesh = get_mesh(rigid_animated_glb(), model_3d_info)
        assert torch.equal(mesh.vertices, unposed.vertices)
        assert mesh.normals is None or torch.equal(mesh.normals, unposed.normals)


class TestGet3DComponentsMaterials:
    def test_every_material_is_kept_per_face(self):
        mesh = get_mesh(two_material_glb())
        assert mesh.face_material_ids.tolist() == [[0, 0, 1, 1]]
        red, blue = mesh.material_slots
        assert red["texture"] is not None and not red["unlit"]
        assert blue["texture"] is None and blue["unlit"]
        assert blue["factor"].tolist() == [0.0, 0.0, 1.0]

    def test_single_material_models_carry_no_slots(self):
        mesh = get_mesh(rigid_animated_glb())
        assert mesh.face_material_ids is None and mesh.material_slots is None


class TestRenderMeshMaterials:
    def test_each_material_colours_its_own_faces(self):
        image, _ = render(get_mesh(two_material_glb()))
        assert image[LEFT].tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-3)
        assert image[RIGHT].tolist() == pytest.approx([0.0, 0.0, 1.0], abs=1e-3)

    def test_auto_mode_uses_the_materials_of_untextured_models(self):
        b = GltfBuilder()
        b.gltf["materials"] = [{"pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1]}},
                               {"pbrMetallicRoughness": {"baseColorFactor": [0, 0, 1, 1]}}]
        b.gltf.update({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                       "meshes": [{"primitives": [b.quad_primitive((-1, 0, 0), material=0),
                                                  b.quad_primitive((1, 0, 0), material=1)]}]})
        image, _ = render(get_mesh(b.glb()), mode="auto")
        assert image[LEFT].tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-3)
        assert image[RIGHT].tolist() == pytest.approx([0.0, 0.0, 1.0], abs=1e-3)

    def test_a_texture_input_overrides_the_material_slots(self):
        green = torch.zeros((1, 2, 2, 3))
        green[..., 1] = 1.0
        image, _ = render(get_mesh(two_material_glb()), texture=green)
        assert image[RIGHT].tolist() == pytest.approx([0.0, 1.0, 0.0], abs=1e-3)

    def test_slots_whose_face_count_no_longer_matches_are_ignored(self):
        mesh = get_mesh(two_material_glb())
        mesh.face_material_ids = mesh.face_material_ids[:, :2]
        image, _ = render(mesh)
        assert image[RIGHT].tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-3)

    @pytest.mark.parametrize("mode", ["normal", "world normal", "depth"])
    def test_passes_other_than_colour_ignore_materials_and_lights(self, mode):
        mesh = get_mesh(two_material_glb())
        plain, _ = render(mesh, mode=mode)
        lit, _ = render(mesh, mode=mode, light_info={"lights": [behind_light()]})
        assert torch.equal(plain, lit)

    def test_without_slots_or_lights_the_existing_paths_render(self):
        mesh = get_mesh(rigid_animated_glb())
        args = (mesh, "texture", 4, mesh.vertices[0], mesh.faces[0].long(), None, None, None, None, None, "cpu")
        assert _render_mesh_surface(*args) is None


class TestTextureAddressing:
    @pytest.mark.parametrize("mode, expected", [
        (10497, [0.25, 0.75, 0.0, 0.5]),
        (33071, [1.0, 0.0, 0.0, 1.0]),
        (33648, [0.75, 0.25, 0.0, 0.5]),
    ])
    def test_wrap_modes(self, mode, expected):
        u = torch.tensor([1.25, -0.25, 0.0, 2.5])
        uv = torch.stack([u, torch.zeros_like(u)], dim=-1)
        assert _wrap_uv(uv, (mode, mode))[:, 0].tolist() == pytest.approx(expected)

    @pytest.mark.parametrize("wrap, expected", [
        ((10497, 10497), [1.0, 0.0, 0.0]),
        ((33071, 33071), [0.0, 1.0, 0.0]),
    ])
    def test_slots_sample_with_their_sampler(self, wrap, expected):
        texture = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        slot = {"texture": texture, "factor": torch.ones(3), "unlit": False, "wrap": wrap}
        albedo = _material_slot_surface([slot], torch.zeros(1, dtype=torch.long),
                                        torch.tensor([[1.25, 0.5]]), "cpu")[0]
        assert albedo[0].tolist() == pytest.approx(expected, abs=1e-6)

    def test_a_lit_texture_override_samples_the_uvs_of_the_unlit_render(self):
        b = GltfBuilder()
        b.gltf.update({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                       "meshes": [{"primitives": [b.quad_primitive(uvs=QUAD_UVS * 3.0)]}]})
        mesh = get_mesh(b.glb())
        override = torch.zeros((1, 2, 2, 3))
        override[0, :, 0, 0] = 1.0
        override[0, :, 1, 1] = 1.0
        plain, _ = render(mesh, texture=override)
        lit, _ = render(mesh, texture=override,
                        light_info={"lights": [], "environment": {"color": "#ffffff", "intensity": math.pi}})
        assert torch.allclose(plain, lit, atol=2e-2)


class TestViewRays:
    @pytest.mark.parametrize("ortho_half", [None, 1.5])
    def test_a_pixel_range_matches_the_same_rows_of_the_full_image(self, ortho_half):
        eye, f = torch.tensor([0.0, 1.0, 5.0]), torch.tensor([0.0, 0.0, -1.0])
        r, u = torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0])
        origins, directions = _view_rays(eye, f, r, u, 0.6, 6, 8, ortho_half)
        part_origins, part_directions = _view_rays(eye, f, r, u, 0.6, 6, 8, ortho_half, 13, 29)
        assert torch.equal(part_origins, origins[13:29])
        assert torch.equal(part_directions, directions[13:29])


class TestSingleMaterialAddressing:
    @pytest.mark.parametrize("sampler, red_wins", [(None, True), ({"wrapS": 33071, "wrapT": 33071}, False)])
    def test_lit_single_material_follows_the_sampler(self, sampler, red_wins):
        b = GltfBuilder()
        texture = b.png(np.array([[(255, 0, 0), (0, 255, 0)]]))
        if sampler is not None:
            b.gltf["samplers"] = [sampler]
            b.gltf["textures"][texture]["sampler"] = 0
        b.gltf["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": texture},
                                                         "metallicFactor": 0}}]
        b.gltf.update({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                       "meshes": [{"primitives": [b.quad_primitive(material=0, uvs=QUAD_UVS * 2.0)]}]})
        light_info = {"lights": [], "environment": {"color": "#ffffff", "intensity": math.pi}}
        image, _ = render(get_mesh(b.glb()), light_info=light_info)
        red, green = image[32, 37, 0], image[32, 37, 1]
        assert bool(red > green) == red_wins


class TestVertexColoursWithMaterials:
    def test_material_slots_are_tinted_by_vertex_colours(self):
        b = GltfBuilder()
        b.gltf["materials"] = [{"pbrMetallicRoughness": {}}, {"name": "second", "pbrMetallicRoughness": {}}]
        b.gltf.update({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                       "meshes": [{"primitives": [
                           b.quad_primitive((-1, 0, 0), material=0, extra_attrs={"COLOR_0": b.vec3([[0, 1, 0]] * 4)}),
                           b.quad_primitive((1, 0, 0), material=1, extra_attrs={"COLOR_0": b.vec3([[0, 1, 0]] * 4)})]}]})
        image, _ = render(get_mesh(b.glb()), mode="auto")
        assert image[LEFT].tolist() == pytest.approx([0.0, 1.0, 0.0], abs=2e-3)
        assert image[RIGHT].tolist() == pytest.approx([0.0, 1.0, 0.0], abs=2e-3)


class TestRenderMeshLighting:
    def test_a_light_behind_leaves_lit_materials_black_and_unlit_ones_unchanged(self):
        image, _ = render(get_mesh(two_material_glb()), light_info={"lights": [behind_light()]})
        assert image[LEFT].tolist() == pytest.approx([0.0, 0.0, 0.0], abs=1e-3)
        assert image[RIGHT].tolist() == pytest.approx([0.0, 0.0, 1.0], abs=1e-3)

    def test_the_environment_alone_lights_the_model(self):
        light_info = {"lights": [], "environment": {"color": "#ffffff", "intensity": 1.0}}
        image, _ = render(get_mesh(two_material_glb()), light_info=light_info)
        dark, _ = render(get_mesh(two_material_glb()), light_info={"lights": []})
        assert image[LEFT][0] > 0.1
        assert dark[LEFT].tolist() == pytest.approx([0.0, 0.0, 0.0], abs=1e-3)

    @pytest.mark.parametrize("mode", ["texture", "vertex colors", "solid"])
    def test_a_front_light_brightens_every_colour_mode(self, mode):
        front = {**behind_light(), "position": {"x": 0, "y": 1, "z": 10}}
        mesh = get_mesh(rigid_animated_glb())
        weak, _ = render(mesh, mode=mode, light_info={"lights": [{**front, "intensity": 0.5}]})
        strong, _ = render(mesh, mode=mode, light_info={"lights": [{**front, "intensity": 2.0}]})
        assert float(strong[LEFT].sum()) > float(weak[LEFT].sum())

    def test_lights_cast_shadows_across_the_mesh(self):
        b = GltfBuilder()
        b.gltf.update({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                       "meshes": [{"primitives": [b.quad_primitive(), b.quad_primitive((2.5, 0, 1))]}]})
        sun = {"type": "directional", "color": "#ffffff", "intensity": 3.0,
               "position": {"x": 10, "y": 1, "z": 10}, "target": {"x": 0, "y": 1, "z": 0}}
        mesh = get_mesh(b.glb())
        shadowed, _ = render(mesh, mode="solid", light_info={"lights": [sun]})
        unshadowed, _ = render(mesh, mode="solid", light_info={"lights": [{**sun, "castShadow": False}]})
        assert shadowed[32, 47].sum() < 0.05 < unshadowed[32, 47].sum()
        assert shadowed[32, 16].tolist() == pytest.approx(unshadowed[32, 16].tolist())


def single_material_glb(material, emissive_rgb=None) -> bytes:
    b = GltfBuilder()
    if emissive_rgb is not None:
        material = {**material, "emissiveTexture": {"index": b.png(np.full((2, 2, 3), emissive_rgb))}}
    b.gltf["materials"] = [material]
    b.gltf.update({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                   "meshes": [{"primitives": [b.quad_primitive((-1, 0, 0), material=0)]}]})
    return b.glb()


BLACK_BASE = {"pbrMetallicRoughness": {"baseColorFactor": [0, 0, 0, 1]}}
DARK = {"lights": [behind_light()]}


class TestEmissive:
    @pytest.mark.parametrize("material, emissive_rgb, expected", [
        ({**BLACK_BASE, "emissiveFactor": [1, 1, 1]}, (255, 0, 0), [1.0, 0.0, 0.0]),
        ({**BLACK_BASE, "emissiveFactor": [1, 1, 1],
          "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 0.5}}}, (255, 0, 0),
         [0.7354, 0.0, 0.0]),
        ({**BLACK_BASE, "emissiveFactor": [0, 1, 0]}, None, [0.0, 1.0, 0.0]),
        (BLACK_BASE, (255, 0, 0), [0.0, 0.0, 0.0]),
    ])
    def test_emission_is_added_after_lighting(self, material, emissive_rgb, expected):
        image, _ = render(get_mesh(single_material_glb(material, emissive_rgb)), mode="auto", light_info=DARK)
        assert image[LEFT].tolist() == pytest.approx(expected, abs=2e-3)

    def test_a_texture_override_is_not_covered_by_the_material_emission(self):
        mesh = get_mesh(single_material_glb({**BLACK_BASE, "emissiveFactor": [1, 1, 1]}, (255, 0, 0)))
        green = torch.zeros((1, 2, 2, 3))
        green[..., 1] = 1.0
        light_info = {"lights": [], "environment": {"color": "#ffffff", "intensity": math.pi}}
        image, _ = render(mesh, texture=green, light_info=light_info)
        assert image[LEFT].tolist() == pytest.approx([0.0, 1.0, 0.0], abs=1e-2)

    def test_without_light_info_emission_is_not_drawn(self):
        mesh = get_mesh(single_material_glb({**BLACK_BASE, "emissiveFactor": [1, 1, 1]}, (255, 0, 0)))
        image, _ = render(mesh, mode="auto")
        assert image[LEFT][0] < 0.9

    def test_each_material_slot_emits_its_own_colour(self):
        b = GltfBuilder()
        green = b.png(np.full((2, 2, 3), (0, 255, 0)))
        b.gltf["materials"] = [
            {**BLACK_BASE, "emissiveTexture": {"index": green}, "emissiveFactor": [1, 1, 1]},
            {"pbrMetallicRoughness": {"baseColorFactor": [0, 0, 1, 1]}, "extensions": {"KHR_materials_unlit": {}}},
        ]
        b.gltf.update({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                       "meshes": [{"primitives": [b.quad_primitive((-1, 0, 0), material=0),
                                                  b.quad_primitive((1, 0, 0), material=1)]}]})
        mesh = get_mesh(b.glb())
        assert mesh.material_slots[0]["emissive"] is not None
        image, _ = render(mesh, light_info=DARK)
        assert image[LEFT].tolist() == pytest.approx([0.0, 1.0, 0.0], abs=2e-3)
        assert image[RIGHT].tolist() == pytest.approx([0.0, 0.0, 1.0], abs=2e-3)


class TestSingleMaterialLighting:
    def test_the_base_color_factor_is_lit(self):
        mesh = get_mesh(single_material_glb({"pbrMetallicRoughness": {"baseColorFactor": [0, 1, 0, 1],
                                                                      "metallicFactor": 0}}))
        light_info = {"lights": [], "environment": {"color": "#ffffff", "intensity": math.pi}}
        image, _ = render(mesh, mode="auto", light_info=light_info)
        assert image[LEFT].tolist() == pytest.approx([0.0, 1.0, 0.0], abs=1e-2)

    def test_unlit_materials_ignore_the_lights(self):
        mesh = get_mesh(single_material_glb({"pbrMetallicRoughness": {"baseColorFactor": [0, 0, 1, 1]},
                                             "extensions": {"KHR_materials_unlit": {}}}))
        image, _ = render(mesh, mode="auto", light_info=DARK)
        assert image[LEFT].tolist() == pytest.approx([0.0, 0.0, 1.0], abs=2e-3)


class TestCreateLightInfoEnvironment:
    def test_the_editor_fill_lights_surfaces_the_lights_miss(self):
        light_info = CreateLightInfo.execute(editor_state=[behind_light()]).result[0]
        assert light_info["environment"] == {"color": "#ffffff", "groundColor": "#808080", "intensity": 0.2}
        image, _ = render(get_mesh(two_material_glb()), light_info=light_info)
        assert image[LEFT][0] > 0.1


class TestMaterialSlotsAreDroppedWithTheirFaces:
    def test_a_crease_split_keeps_the_slots(self):
        mesh = get_mesh(two_material_glb())
        out = MeshSmoothNormals.execute(mesh, 30.0).result[0]
        assert torch.equal(out.face_material_ids, mesh.face_material_ids)
        assert out.material_slots is mesh.material_slots


    def test_topology_nodes_drop_the_slots(self):
        mesh = get_mesh(two_material_glb())
        out = _process_mesh_batch(mesh, lambda v, f, c: (v, f, c)).result[0]
        assert out.face_material_ids is None and out.material_slots is None
        assert mesh.face_material_ids is not None

    def test_applying_a_texture_drops_the_slots(self):
        out = ApplyTextureToMesh.execute(get_mesh(two_material_glb()), torch.zeros((1, 4, 4, 3))).result[0]
        assert out.face_material_ids is None and out.material_slots is None


class TestLoad3DAdvancedLightInfo:
    def test_passes_the_viewport_lights_through(self):
        lights = {"lights": [behind_light()], "environment": {"color": "#ffffff", "intensity": 1.5}}
        result = Load3DAdvanced.execute("none", {"light_info": lights}, 512, 512).result
        assert result[5] == lights

    def test_without_viewport_lights_the_output_is_empty(self):
        assert Load3DAdvanced.execute("none", {}, 512, 512).result[5] is None


THREE_DFG_TEXELS = [
    ((0, 0), (0.1471, 0.8521)),
    ((0, 15), (0.8599, 0.0390)),
    ((5, 3), (0.8691, 0.1169)),
    ((8, 8), (0.8218, 0.0165)),
    ((12, 4), (0.9893, 0.0010)),
    ((15, 15), (0.3452, 0.0001)),
]
FACING_LIGHT = {"type": "directional", "color": "#ffffff", "intensity": 3.0, "castShadow": False,
                "position": {"x": 0, "y": 1, "z": 5}, "target": {"x": 0, "y": 1, "z": 0}}
AMBIENT_ONLY = {"lights": [], "environment": {"color": "#ffffff", "intensity": math.pi}}
CENTRE = (32, 32)


def pbr_material(metallic, roughness, **extra):
    return {"pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.5, 0.5, 1], "metallicFactor": metallic,
                                     "roughnessFactor": roughness}, **extra}


def centred_quad_glb(material, normal_rgb=None, mr_rgb=None, tangents=False) -> bytes:
    b = GltfBuilder()
    if normal_rgb is not None:
        material = {**material, "normalTexture": {"index": b.png(np.full((2, 2, 3), normal_rgb))}}
    if mr_rgb is not None:
        mr = {"metallicRoughnessTexture": {"index": b.png(np.full((2, 2, 3), mr_rgb))}}
        material = {**material, "pbrMetallicRoughness": {**material["pbrMetallicRoughness"], **mr}}
    b.gltf["materials"] = [material]
    extra = {}
    if tangents:
        extra = {"NORMAL": b.vec3([[0, 0, 1]] * 4),
                 "TANGENT": b.accessor(np.array([[1, 0, 0, 1]] * 4, np.float32), "VEC4", 5126)}
    b.gltf.update({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                   "meshes": [{"primitives": [b.quad_primitive(material=0, extra_attrs=extra)]}]})
    return b.glb()


def centre_brightness(glb, light_info):
    image, _ = render(get_mesh(glb), mode="auto", light_info=light_info)
    return float(image[CENTRE].sum())


class TestDfgTable:
    @pytest.mark.parametrize("texel, expected", THREE_DFG_TEXELS)
    def test_matches_the_three_js_table(self, texel, expected):
        assert lighting._dfg_lut()[texel].tolist() == pytest.approx(expected, abs=6e-3)

    def test_lookups_clamp_at_the_edges(self):
        inside = lighting.sample_dfg(torch.tensor([1 / 32]), torch.tensor([1 / 32]))
        outside = lighting.sample_dfg(torch.tensor([0.0]), torch.tensor([0.0]))
        assert outside[0].tolist() == pytest.approx(inside[0].tolist())


class TestSpecular:
    def test_metals_take_no_light_from_the_ambient_environment(self):
        metal = centre_brightness(centred_quad_glb(pbr_material(1.0, 0.5)), AMBIENT_ONLY)
        dielectric = centre_brightness(centred_quad_glb(pbr_material(0.0, 0.5)), AMBIENT_ONLY)
        assert metal == pytest.approx(0.0, abs=1e-3)
        assert dielectric > 0.5

    def test_a_smooth_surface_reflects_a_light_behind_the_camera_as_a_highlight(self):
        lights = {"lights": [FACING_LIGHT]}
        smooth = centre_brightness(centred_quad_glb(pbr_material(0.0, 0.2)), lights)
        rough = centre_brightness(centred_quad_glb(pbr_material(0.0, 1.0)), lights)
        assert smooth > rough + 0.3

    def test_a_metal_highlight_takes_the_base_colour_and_a_dielectric_one_stays_white(self):
        def blue_to_red(metallic):
            material = pbr_material(metallic, 0.4)
            material["pbrMetallicRoughness"]["baseColorFactor"] = [1.0, 0.5, 0.1, 1]
            image, _ = render(get_mesh(centred_quad_glb(material)), mode="auto",
                              light_info={"lights": [{**FACING_LIGHT, "intensity": 0.3}]})
            red, _, blue = image[CENTRE].tolist()
            return blue / red

        assert blue_to_red(1.0) < 0.75 * blue_to_red(0.0)

    @pytest.mark.parametrize("mr_rgb, metal", [((0, 255, 255), True), ((0, 255, 0), False)])
    def test_the_metallic_roughness_texture_blue_channel_scales_metalness(self, mr_rgb, metal):
        brightness = centre_brightness(centred_quad_glb(pbr_material(1.0, 1.0), mr_rgb=mr_rgb), AMBIENT_ONLY)
        assert (brightness < 1e-3) == metal

    def test_the_metallic_roughness_texture_green_channel_scales_roughness(self):
        lights = {"lights": [FACING_LIGHT]}
        smooth = centre_brightness(centred_quad_glb(pbr_material(0.0, 1.0), mr_rgb=(0, 25, 0)), lights)
        rough = centre_brightness(centred_quad_glb(pbr_material(0.0, 1.0), mr_rgb=(0, 255, 0)), lights)
        assert smooth > rough + 0.3

    def test_vertex_colour_mode_is_not_darkened_by_the_default_metallic_factor(self):
        b = GltfBuilder()
        b.gltf["materials"] = [{"pbrMetallicRoughness": {}}]
        colours = {"COLOR_0": b.vec3([[0, 1, 0]] * 4)}
        b.gltf.update({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                       "meshes": [{"primitives": [b.quad_primitive(material=0, extra_attrs=colours)]}]})
        image, _ = render(get_mesh(b.glb()), mode="vertex colors", light_info=AMBIENT_ONLY)
        assert image[CENTRE][1] > 0.9

    def test_solid_mode_keeps_the_clay_roughness_with_a_texture_input(self):
        mesh = get_mesh(centred_quad_glb(pbr_material(0.0, 1.0)))
        lights = {"lights": [FACING_LIGHT]}
        plain, _ = render(mesh, mode="solid", light_info=lights)
        with_texture, _ = render(mesh, mode="solid", texture=torch.full((1, 2, 2, 3), 0.5), light_info=lights)
        assert with_texture[CENTRE].tolist() == pytest.approx(plain[CENTRE].tolist(), abs=1e-4)

    def test_material_slots_carry_metalness_roughness_and_normal_maps(self):
        b = GltfBuilder()
        normal = b.png(np.full((2, 2, 3), (128, 128, 255)))
        b.gltf["materials"] = [pbr_material(0.25, 0.75, normalTexture={"index": normal, "scale": 0.5}),
                               pbr_material(1.0, 0.1)]
        b.gltf.update({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                       "meshes": [{"primitives": [b.quad_primitive((-1, 0, 0), material=0),
                                                  b.quad_primitive((1, 0, 0), material=1)]}]})
        first, second = get_mesh(b.glb()).material_slots
        assert (first["metallic_factor"], first["roughness_factor"], first["normal_scale"]) == (0.25, 0.75, 0.5)
        assert first["normal_map"] is not None and second["normal_map"] is None
        assert second["metallic_factor"] == 1.0

    @pytest.mark.parametrize("with_second_material", [False, True])
    def test_a_primitive_without_a_material_renders_as_save_glb_exports_it(self, with_second_material):
        b = GltfBuilder()
        prims = [b.quad_primitive((-1, 0, 0))]
        if with_second_material:
            b.gltf["materials"] = [pbr_material(0.0, 1.0)]
            prims.append(b.quad_primitive((1, 0, 0), material=0))
        b.gltf.update({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}], "meshes": [{"primitives": prims}]})
        mesh = get_mesh(b.glb())
        assert (mesh.material_slots is not None) == with_second_material
        image, _ = render(mesh, mode="texture", light_info=AMBIENT_ONLY)
        assert float(image[LEFT].sum()) > 0.5

    def test_material_slots_are_shaded_with_their_own_metalness(self):
        b = GltfBuilder()
        b.gltf["materials"] = [pbr_material(1.0, 0.5), pbr_material(0.0, 0.5)]
        b.gltf.update({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                       "meshes": [{"primitives": [b.quad_primitive((-1, 0, 0), material=0),
                                                  b.quad_primitive((1, 0, 0), material=1)]}]})
        image, _ = render(get_mesh(b.glb()), light_info=AMBIENT_ONLY)
        assert float(image[LEFT].sum()) == pytest.approx(0.0, abs=1e-3)
        assert float(image[RIGHT].sum()) > 0.5


SIDE_LIGHT = {"type": "directional", "color": "#ffffff", "intensity": 3.0, "castShadow": False,
              "position": {"x": 10, "y": 1, "z": 3}, "target": {"x": 0, "y": 1, "z": 0}}
TOP_LIGHT = {**SIDE_LIGHT, "position": {"x": 0, "y": 11, "z": 3}}
TILT_PLUS_U, FLAT, TILT_MINUS_U = (204, 128, 230), (128, 128, 255), (52, 128, 230)
TILT_UP = (128, 204, 230)


class TestNormalMaps:
    @pytest.mark.parametrize("tangents", [False, True])
    def test_a_normal_map_tilts_the_shading_towards_u(self, tangents):
        lights = {"lights": [SIDE_LIGHT]}
        plus, flat, minus = (
            centre_brightness(centred_quad_glb(pbr_material(0.0, 1.0), rgb, tangents=tangents), lights)
            for rgb in (TILT_PLUS_U, FLAT, TILT_MINUS_U))
        assert plus > flat > minus

    @pytest.mark.parametrize("tangents", [False, True])
    def test_green_tilts_the_shading_up(self, tangents):
        lights = {"lights": [TOP_LIGHT]}
        up = centre_brightness(centred_quad_glb(pbr_material(0.0, 1.0), TILT_UP, tangents=tangents), lights)
        flat = centre_brightness(centred_quad_glb(pbr_material(0.0, 1.0), FLAT, tangents=tangents), lights)
        assert up > flat

    def test_the_normal_scale_scales_the_tilt(self):
        lights = {"lights": [SIDE_LIGHT]}
        material = pbr_material(0.0, 1.0)
        full = centre_brightness(centred_quad_glb(material, TILT_PLUS_U), lights)
        b = GltfBuilder()
        half = {**material, "normalTexture": {"index": b.png(np.full((2, 2, 3), TILT_PLUS_U)), "scale": 0.0}}
        b.gltf["materials"] = [half]
        b.gltf.update({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                       "meshes": [{"primitives": [b.quad_primitive(material=0)]}]})
        unscaled = centre_brightness(b.glb(), lights)
        flat = centre_brightness(centred_quad_glb(material, FLAT), lights)
        assert unscaled == pytest.approx(flat, abs=2e-2)
        assert full > unscaled + 0.05

    def test_material_slots_use_their_normal_maps(self):
        def slot_brightness(rgb):
            b = GltfBuilder()
            b.gltf["materials"] = [{**pbr_material(0.0, 1.0),
                                    "normalTexture": {"index": b.png(np.full((2, 2, 3), rgb))}},
                                   pbr_material(0.0, 1.0)]
            b.gltf.update({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                           "meshes": [{"primitives": [b.quad_primitive((-1, 0, 0), material=0),
                                                      b.quad_primitive((1, 0, 0), material=1)]}]})
            image, _ = render(get_mesh(b.glb()), light_info={"lights": [SIDE_LIGHT]})
            return float(image[LEFT].sum())

        assert slot_brightness(TILT_PLUS_U) > slot_brightness(FLAT) > slot_brightness(TILT_MINUS_U)

    @pytest.mark.parametrize("light, rgb", [(SIDE_LIGHT, TILT_PLUS_U), (TOP_LIGHT, TILT_UP)])
    def test_derivative_and_vertex_tangent_frames_agree(self, light, rgb):
        lights = {"lights": [light]}
        derivative = centre_brightness(centred_quad_glb(pbr_material(0.0, 1.0), rgb), lights)
        tangent = centre_brightness(centred_quad_glb(pbr_material(0.0, 1.0), rgb, tangents=True), lights)
        assert derivative == pytest.approx(tangent, abs=2e-2)

    def test_the_normal_map_is_ignored_with_a_texture_override(self):
        lights = {"lights": [SIDE_LIGHT]}
        override = torch.full((1, 2, 2, 3), 0.5)
        tilted, _ = render(get_mesh(centred_quad_glb(pbr_material(0.0, 1.0), TILT_PLUS_U)), texture=override,
                           light_info=lights)
        flat, _ = render(get_mesh(centred_quad_glb(pbr_material(0.0, 1.0), FLAT)), texture=override,
                         light_info=lights)
        assert tilted[CENTRE].tolist() == pytest.approx(flat[CENTRE].tolist(), abs=1e-4)


class TestOcclusion:
    def occluded_quad(self, occlusion_rgb, strength):
        b = GltfBuilder()
        occlusion = {"index": b.png(np.full((2, 2, 3), occlusion_rgb)), "strength": strength}
        b.gltf["materials"] = [{**pbr_material(0.0, 1.0), "occlusionTexture": occlusion}, pbr_material(0.0, 1.0)]
        b.gltf.update({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                       "meshes": [{"primitives": [b.quad_primitive((-1, 0, 0), material=0),
                                                  b.quad_primitive((1, 0, 0), material=1)]}]})
        return get_mesh(b.glb())

    def test_the_occlusion_map_darkens_only_the_ambient_light(self):
        mesh = self.occluded_quad((0, 255, 255), 1.0)
        ambient, _ = render(mesh, light_info=AMBIENT_ONLY)
        lit, _ = render(mesh, light_info={"lights": [FACING_LIGHT]})
        assert float(ambient[LEFT].sum()) == pytest.approx(0.0, abs=1e-3)
        assert float(ambient[RIGHT].sum()) > 0.5
        assert float(lit[LEFT].sum()) == pytest.approx(float(lit[RIGHT].sum()), abs=2e-2)
        assert float(lit[LEFT].sum()) > 0.1

    def test_the_occlusion_strength_blends_towards_no_occlusion(self):
        image, _ = render(self.occluded_quad((0, 255, 255), 0.0), light_info=AMBIENT_ONLY)
        assert float(image[LEFT].sum()) == pytest.approx(float(image[RIGHT].sum()), abs=2e-2)


class TestGeometryRoughness:
    def test_quad_neighbours_pair_within_the_quad_and_fall_back_at_odd_edges(self):
        pixel = torch.tensor([0, 1, 4, 6, 14])
        horizontal, vertical = _quad_neighbour_pixels(pixel, 3, 5)
        assert horizontal.tolist() == [1, 0, 3, 5, 13]
        assert vertical.tolist() == [5, 6, 9, 1, 9]

    def test_a_flat_surface_adds_no_roughness_and_a_curved_one_does(self):
        corners = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        neighbour = (torch.tensor([[0.1, 0.1, 5.0]]), torch.tensor([[0.0, 0.0, -1.0]]))
        basis = torch.eye(3)
        up = torch.tensor([[0.0, 0.0, 1.0]])
        flat = _geometry_roughness(corners, lambda b: up.expand(b.shape[0], 3), up, [neighbour], basis)
        vertex_normals = torch.nn.functional.normalize(
            torch.tensor([[0.0, 0.0, 1.0], [0.5, 0.0, 1.0], [0.0, 0.5, 1.0]]), dim=-1)

        def curved_at(b):
            return torch.nn.functional.normalize(b @ vertex_normals, dim=-1)

        here = curved_at(torch.tensor([[0.6, 0.2, 0.2]]))
        curved = _geometry_roughness(corners, curved_at, here, [neighbour], basis)
        assert float(flat) == pytest.approx(0.0, abs=1e-6)
        assert float(curved) > 0.01


def checker(size=64):
    y, x = np.mgrid[0:size, 0:size]
    return torch.from_numpy(((x + y) % 2).astype(np.float32))[..., None].expand(size, size, 3).contiguous()


WHOLE_TEXTURE_STEP = [torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0]])]
HALF_TEXEL_STEP = [torch.tensor([[0.25 / 64, 0.0]]), torch.tensor([[0.0, 0.25 / 64]])]
TEXEL_CENTRE = torch.tensor([[0.5 / 64, 0.5 / 64]])


class TestMipmaps:
    def test_minified_textures_average_their_mip_levels(self):
        value = _MipTextures("cpu").sample(checker(), TEXEL_CENTRE, uv_grad=WHOLE_TEXTURE_STEP,
                                           texture_filter=(GLTF_LINEAR_MIPMAP_LINEAR, GLTF_LINEAR))
        assert value[0].tolist() == pytest.approx([0.5] * 3, abs=1e-4)

    def test_linear_min_filter_samples_the_full_size_image(self):
        value = _MipTextures("cpu").sample(checker(), TEXEL_CENTRE, uv_grad=WHOLE_TEXTURE_STEP,
                                           texture_filter=(GLTF_LINEAR, GLTF_LINEAR))
        assert value[0].tolist() == pytest.approx([0.0] * 3, abs=1e-4)

    def test_magnified_textures_use_the_mag_filter(self):
        between = torch.tensor([[1.0 / 64, 0.5 / 64]])
        linear = _MipTextures("cpu").sample(checker(), between, uv_grad=HALF_TEXEL_STEP,
                                            texture_filter=(GLTF_LINEAR_MIPMAP_LINEAR, GLTF_LINEAR))
        nearest = _MipTextures("cpu").sample(checker(), between + 0.1 / 64, uv_grad=HALF_TEXEL_STEP,
                                             texture_filter=(GLTF_LINEAR_MIPMAP_LINEAR, 9728))
        assert linear[0, 0] == pytest.approx(0.5, abs=1e-4)
        assert nearest[0, 0] == pytest.approx(1.0, abs=1e-4)

    def test_mipmap_nearest_takes_one_level(self):
        texture = torch.zeros((4, 4, 3))
        texture[:2] = 1.0
        three_texels = [torch.tensor([[0.75, 0.0]]), torch.tensor([[0.0, 0.75]])]
        nearest_level = _MipTextures("cpu").sample(texture, torch.tensor([[0.5, 0.25]]), uv_grad=three_texels,
                                                   texture_filter=(9985, GLTF_LINEAR))
        blended = _MipTextures("cpu").sample(texture, torch.tensor([[0.5, 0.25]]), uv_grad=three_texels,
                                             texture_filter=(GLTF_LINEAR_MIPMAP_LINEAR, GLTF_LINEAR))
        assert nearest_level[0, 0] == pytest.approx(0.5, abs=1e-4)
        assert 0.5 < float(blended[0, 0]) < 1.0

    def test_srgb_textures_are_averaged_in_linear_light(self):
        half_grey = checker() * 0.5
        value = _MipTextures("cpu").sample(half_grey, TEXEL_CENTRE, uv_grad=WHOLE_TEXTURE_STEP,
                                           texture_filter=(GLTF_LINEAR_MIPMAP_LINEAR, GLTF_LINEAR), srgb=True)
        expected = float(comfy_extras.nodes_images.srgb_to_linear(torch.tensor([0.5]))[0]) / 2
        assert value[0].tolist() == pytest.approx([expected] * 3, abs=1e-4)

    @pytest.mark.parametrize("wrap, expected", [((10497, 10497), 0.5), ((33071, 33071), 1.0)])
    def test_bilinear_taps_across_an_edge_follow_the_wrap_mode(self, wrap, expected):
        texture = torch.zeros((4, 4, 3))
        texture[:, 2:] = 1.0
        two_texels = [torch.tensor([[0.5, 0.0]]), torch.tensor([[0.0, 0.5]])]
        value = _MipTextures("cpu").sample(texture, torch.tensor([[1.001, 0.5]]), wrap, uv_grad=two_texels,
                                           texture_filter=(GLTF_LINEAR_MIPMAP_LINEAR, GLTF_LINEAR))
        assert value[0, 0] == pytest.approx(expected, abs=1e-2)

    def test_nan_uvs_do_not_fail_the_render(self):
        value = _MipTextures("cpu").sample(checker(), torch.tensor([[float("nan"), 0.5]]),
                                           uv_grad=[torch.tensor([[float("nan"), 0.0]])] * 2,
                                           texture_filter=(GLTF_LINEAR_MIPMAP_LINEAR, GLTF_LINEAR))
        assert bool(torch.isfinite(value).all())

    @pytest.mark.parametrize("sampler, expected", [
        (None, (GLTF_LINEAR_MIPMAP_LINEAR, GLTF_LINEAR)),
        ({"minFilter": 9729, "magFilter": 9728}, (9729, 9728)),
    ])
    def test_get_3d_components_reads_the_sampler_filters(self, sampler, expected):
        b = GltfBuilder()
        texture = b.png(np.full((2, 2, 3), 200))
        if sampler is not None:
            b.gltf["samplers"] = [sampler]
            b.gltf["textures"][texture]["sampler"] = 0
        b.gltf["materials"] = [pbr_material(0.0, 1.0), pbr_material(0.0, 1.0)]
        b.gltf["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = {"index": texture}
        b.gltf.update({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                       "meshes": [{"primitives": [b.quad_primitive((-1, 0, 0), material=0),
                                                  b.quad_primitive((1, 0, 0), material=1)]}]})
        mesh = get_mesh(b.glb())
        assert tuple(mesh.material["base_color_filter"]) == expected
        assert tuple(mesh.material_slots[0]["filter"]) == expected

    @pytest.mark.parametrize("lit", [False, True])
    @pytest.mark.parametrize("sampler, grey", [(None, True), ({"minFilter": 9729, "magFilter": 9729}, False)])
    def test_a_distant_checker_follows_the_files_min_filter(self, sampler, grey, lit):
        b = GltfBuilder()
        texture = b.png((checker(256).numpy() * 255).astype(np.uint8))
        if sampler is not None:
            b.gltf["samplers"] = [sampler]
            b.gltf["textures"][texture]["sampler"] = 0
        b.gltf["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": texture}, "metallicFactor": 0}}]
        b.gltf.update({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                       "meshes": [{"primitives": [b.quad_primitive(material=0)]}]})
        image, _ = render(get_mesh(b.glb()), light_info=AMBIENT_ONLY if lit else None)
        assert float(image[24:40, 24:40, 0].mean()) > 0.2
        centre = image[24:40, 24:40, 0]
        assert (float(centre.std()) < 0.05) == grey

    def test_material_slots_sample_through_mipmaps(self):
        b = GltfBuilder()
        texture = b.png((checker(256).numpy() * 255).astype(np.uint8))
        b.gltf["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": texture}, "metallicFactor": 0}},
                               pbr_material(0.0, 1.0)]
        b.gltf.update({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                       "meshes": [{"primitives": [b.quad_primitive((-1, 0, 0), material=0),
                                                  b.quad_primitive((1, 0, 0), material=1)]}]})
        image, _ = render(get_mesh(b.glb()))
        assert float(image[26:38, 12:26, 0].mean()) > 0.2
        assert float(image[26:38, 12:26, 0].std()) < 0.05
