from io import BytesIO

import numpy as np
import pytest
import torch
from PIL import Image

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

pytest.importorskip("comfy_ufbx")

from comfy_api.latest import Types  # noqa: E402
from comfy_extras.mesh3d.fileio import fbx_read  # noqa: E402
from comfy_extras.nodes_mesh_io import Get3DComponents  # noqa: E402

TEXTURED_QUAD = """; FBX 7.4.0 project file
FBXHeaderExtension:  {
	FBXHeaderVersion: 1003
	FBXVersion: 7400
}
GlobalSettings:  {
	Version: 1000
	Properties70:  {
		P: "UpAxis", "int", "Integer", "",1
		P: "UpAxisSign", "int", "Integer", "",1
		P: "FrontAxis", "int", "Integer", "",2
		P: "FrontAxisSign", "int", "Integer", "",1
		P: "CoordAxis", "int", "Integer", "",0
		P: "CoordAxisSign", "int", "Integer", "",1
		P: "UnitScaleFactor", "double", "Number", "",UNIT_SCALE
	}
}
Objects:  {
	Geometry: 100, "Geometry::Quad", "Mesh" {
		Vertices: *12 {
			a: 0,0,0, 1,0,0, 1,2,0, 0,2,0
		}
		PolygonVertexIndex: *4 {
			a: 0,1,2,-4
		}
		LayerElementUV: 0 {
			Version: 101
			Name: "UVMap"
			MappingInformationType: "ByPolygonVertex"
			ReferenceInformationType: "IndexToDirect"
			UV: *8 {
				a: 0,0, 1,0, 1,0.25, 0,0.25
			}
			UVIndex: *4 {
				a: 0,1,2,3
			}
		}
		Layer: 0 {
			Version: 100
			LayerElement:  {
				Type: "LayerElementUV"
				TypedIndex: 0
			}
		}
	}
	Model: 200, "Model::Quad", "Mesh" {
		Version: 232
		Properties70:  {
			P: "Lcl Translation", "Lcl Translation", "", "A",10,0,0
		}
	}
	Material: 300, "Material::Paint", "" {
		Version: 102
		ShadingModel: "phong"
		Properties70:  {
			P: "DiffuseColor", "Color", "", "A",1,0,0
		}
	}
	Texture: 400, "Texture::Diffuse", "" {
		Type: "TextureVideoClip"
		Version: 202
		FileName: "D:/authoring/machine/TEXTURE_FILE"
		RelativeFilename: "TEXTURE_FILE"
	}
}
Connections:  {
	C: "OO",200,0
	C: "OO",100,200
	C: "OO",300,200
	C: "OP",400,300, "DiffuseColor"
}
"""


def fbx_text(texture_file: str = "missing.png", centimeters_per_unit: int = 100) -> bytes:
    return (TEXTURED_QUAD.replace("TEXTURE_FILE", texture_file)
            .replace("UNIT_SCALE", str(centimeters_per_unit)).encode())


def mesh_from_stream(data: bytes, file_format: str = "fbx"):
    return Get3DComponents.execute(Types.File3D(BytesIO(data), file_format)).result[0]


def write_png(path, color):
    Image.new("RGB", (2, 2), color).save(path)


def test_quad_becomes_two_triangles_with_the_node_transform_applied():
    mesh = mesh_from_stream(fbx_text())

    vertices = mesh.vertices[0].numpy()
    assert mesh.faces.shape == (1, 2, 3)
    assert vertices.min(0).tolist() == [10.0, 0.0, 0.0]
    assert vertices.max(0).tolist() == [11.0, 2.0, 0.0]


def test_centimeter_file_is_converted_to_meters():
    vertices = mesh_from_stream(fbx_text(centimeters_per_unit=1)).vertices[0].numpy()

    assert vertices.max(0).tolist() == pytest.approx([0.11, 0.02, 0.0])


def test_uv_origin_moves_to_the_top_left():
    mesh = mesh_from_stream(fbx_text())

    v = mesh.uvs[0, :, 1].numpy()
    assert sorted(set(np.round(v, 4).tolist())) == [0.75, 1.0]


def test_ascii_fbx_is_recognised_without_a_declared_format():
    mesh = mesh_from_stream(fbx_text(), file_format="")

    assert mesh.faces.shape == (1, 2, 3)


def test_material_color_is_kept_when_the_texture_is_unavailable():
    mesh = mesh_from_stream(fbx_text())

    assert mesh.texture is None
    assert mesh.material["base_color_factor"] == [1.0, 0.0, 0.0, 1.0]


def test_texture_next_to_the_model_becomes_the_base_color(tmp_path):
    write_png(tmp_path / "diffuse.png", (0, 255, 0))
    model = tmp_path / "quad.fbx"
    model.write_bytes(fbx_text("diffuse.png"))

    mesh = Get3DComponents.execute(Types.File3D(str(model))).result[0]

    assert mesh.texture.shape == (1, 2, 2, 3)
    assert mesh.texture[0, 0, 0].tolist() == [0.0, 1.0, 0.0]
    assert "base_color_factor" not in mesh.material


def test_texture_outside_the_model_directory_is_not_read(tmp_path):
    write_png(tmp_path / "secret.png", (0, 0, 255))
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    model = model_dir / "quad.fbx"
    model.write_bytes(fbx_text("../secret.png").replace(b"D:/authoring/machine/../secret.png", b"../secret.png"))

    mesh = Get3DComponents.execute(Types.File3D(str(model))).result[0]

    assert mesh.texture is None


def test_invalid_fbx_reports_a_value_error():
    with pytest.raises(ValueError, match="invalid FBX file"):
        mesh_from_stream(b"Kaydara FBX Binary  \x00\x1a\x00" + b"\x00" * 16)


def test_file_that_exceeds_the_parser_memory_limit_reports_a_value_error(monkeypatch):
    monkeypatch.setattr(fbx_read, "MAX_PARSE_MEMORY_BYTES", 1024)

    with pytest.raises(ValueError, match="memory to parse"):
        mesh_from_stream(fbx_text())
