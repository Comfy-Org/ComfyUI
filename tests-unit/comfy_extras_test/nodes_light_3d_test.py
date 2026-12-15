import math
import sys
from unittest.mock import MagicMock

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

previous_server = sys.modules.get("server")
sys.modules["server"] = MagicMock()
import comfy.model_management  # noqa: E402
from comfy_extras.mesh3d import lighting  # noqa: E402
from comfy_extras.mesh3d.lighting import (  # noqa: E402
    clean_light,
    environment_contribution,
    hex_to_rgb01,
    light_info_lights,
    normalize_environment,
    normalize_light,
)
from comfy_extras.mesh3d.raycast import any_hit_rays_bvh  # noqa: E402
from comfy_extras.nodes_images import linear_to_srgb, srgb_to_linear  # noqa: E402
from comfy_extras.nodes_light_3d import CreateLightInfo, RenderLight  # noqa: E402
if previous_server is None:
    sys.modules.pop("server")
else:
    sys.modules["server"] = previous_server


def directional(**overrides):
    light = {
        "type": "directional",
        "color": "#ffffff",
        "intensity": 1.5,
        "position": {"x": 0.0, "y": 7.0, "z": 7.0},
        "target": {"x": 0.0, "y": 0.0, "z": 0.0},
    }
    light.update(overrides)
    return light


class TestHexToRgb01:
    def test_six_digit(self):
        assert hex_to_rgb01("#ff8000") == pytest.approx([1.0, 128 / 255, 0.0])

    def test_three_digit(self):
        assert hex_to_rgb01("#fff") == pytest.approx([1.0, 1.0, 1.0])

    def test_invalid_falls_back_to_white(self):
        assert hex_to_rgb01("not-a-color") == [1.0, 1.0, 1.0]


class TestCleanLight:
    def test_unknown_type_raises(self):
        with pytest.raises(ValueError, match="Unsupported light type"):
            clean_light({"type": "laser"})

    def test_directional_drops_range_and_cones(self):
        cleaned = clean_light(directional(range=5.0, innerConeAngle=10.0))
        assert cleaned["type"] == "directional"
        assert "range" not in cleaned
        assert "innerConeAngle" not in cleaned
        assert cleaned["target"] == {"x": 0.0, "y": 0.0, "z": 0.0}

    @pytest.mark.parametrize("inner,outer,expected", [
        (12.0, 20.0, (12.0, 20.0)),
        (60.0, 45.0, (45.0, 45.0)),
        (-5.0, 45.0, (0.0, 45.0)),
        (10.0, -1.0, (1.0, 1.0)),
        (30.0, 120.0, (30.0, 90.0)),
    ])
    def test_spot_cones_are_clamped(self, inner, outer, expected):
        cleaned = clean_light({"type": "spot", "innerConeAngle": inner, "outerConeAngle": outer})
        assert (cleaned["innerConeAngle"], cleaned["outerConeAngle"]) == expected

    def test_radius_and_cast_shadow_round_trip(self):
        cleaned = clean_light(directional(radius=0.5, castShadow=False))
        assert cleaned["radius"] == 0.5
        assert cleaned["castShadow"] is False
        assert "radius" not in clean_light(directional(radius=0))
        assert "castShadow" not in clean_light(directional())

    def test_point_drops_target_and_keeps_positive_range(self):
        cleaned = clean_light({
            "type": "point",
            "position": {"x": 1, "y": 2, "z": 3},
            "range": 8.0,
            "target": {"x": 9, "y": 9, "z": 9},
        })
        assert "target" not in cleaned
        assert cleaned["range"] == 8.0
        assert cleaned["position"] == {"x": 1.0, "y": 2.0, "z": 3.0}

    def test_point_zero_range_is_omitted(self):
        cleaned = clean_light({"type": "point", "range": 0.0})
        assert "range" not in cleaned

    def test_spot_keeps_cone_angles(self):
        cleaned = clean_light({
            "type": "spot",
            "innerConeAngle": 15,
            "outerConeAngle": 25,
        })
        assert cleaned["innerConeAngle"] == 15.0
        assert cleaned["outerConeAngle"] == 25.0

    def test_defaults_fill_missing_fields(self):
        cleaned = clean_light({"type": "directional"})
        assert cleaned["color"] == "#ffffff"
        assert cleaned["intensity"] == 1.0
        assert cleaned["position"] == {"x": 0.0, "y": 1.8, "z": 1.8}

    def test_negative_intensity_clamps_to_zero(self):
        assert clean_light(directional(intensity=-3))["intensity"] == 0.0

    def test_hemisphere_is_not_a_light_type(self):
        with pytest.raises(ValueError, match="Unsupported light type"):
            clean_light({"type": "hemisphere", "color": "#ffffff"})


class TestEnvironment:
    def test_missing_environment_adds_no_light(self):
        normals = torch.tensor([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
        assert normalize_environment(None) is None
        assert torch.equal(environment_contribution(None, normals, "cpu"), torch.zeros_like(normals))

    def test_sky_lights_up_facing_and_ground_lights_down_facing_surfaces(self):
        environment = normalize_environment({"color": "#ffffff", "groundColor": "#000000", "intensity": 2.0})
        up, side, down = environment_contribution(
            environment, torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]), "cpu")
        assert torch.allclose(up, torch.full((3,), 2.0))
        assert torch.allclose(side, torch.full((3,), 1.0))
        assert torch.allclose(down, torch.zeros(3))

    def test_without_ground_colour_the_environment_is_uniform_ambient(self):
        environment = normalize_environment({"color": "#336699", "intensity": 0.5})
        assert environment["ground"] == environment["sky"]


class TestLightInfoLights:
    @pytest.mark.parametrize("light_info,expected", [
        (None, []),
        ({}, []),
        ({"lights": None}, []),
        ({"lights": [None, "junk", {"type": "point"}]}, [{"type": "point"}]),
    ])
    def test_reads_only_dict_lights(self, light_info, expected):
        assert light_info_lights(light_info) == expected


class TestCreateLightInfo:
    def test_outputs_cleaned_editor_lights(self):
        out = CreateLightInfo.execute(editor_state=[
            directional(),
            {"type": "spot", "position": {"x": 0, "y": 4, "z": 0}},
        ])
        result = out.result[0]["lights"]
        assert [light["type"] for light in result] == ["directional", "spot"]
        assert result[1]["outerConeAngle"] == 45.0

    def test_empty_editor_outputs_empty_list(self):
        assert CreateLightInfo.execute(editor_state=None).result[0]["lights"] == []

    def test_non_dict_entries_are_skipped(self):
        out = CreateLightInfo.execute(editor_state=[None, "junk", directional()])
        assert len(out.result[0]["lights"]) == 1


class TestNormalizeLight:
    def test_unknown_type_raises(self):
        with pytest.raises(ValueError, match="Unsupported light type"):
            normalize_light({"type": "laser"})

    def test_defaults_fill_missing_fields(self):
        light = normalize_light({"type": "directional"})
        assert light["color"] == [1.0, 1.0, 1.0]
        assert light["intensity"] == 1.0
        assert light["target"] == [0.0, 0.0, 0.0]

    @pytest.mark.parametrize("inner,outer,expected", [
        (12.0, 20.0, (12.0, 20.0)),
        (60.0, 45.0, (45.0, 45.0)),
        (-5.0, 45.0, (0.0, 45.0)),
        (10.0, -1.0, (1.0, 1.0)),
        (30.0, 120.0, (30.0, 90.0)),
    ])
    def test_spot_cones_are_clamped_like_create_light_info(self, inner, outer, expected):
        light = normalize_light({"type": "spot", "innerConeAngle": inner, "outerConeAngle": outer})
        assert (light["inner_cone"], light["outer_cone"]) == expected


class TestRenderLightCamera:
    SIDE = {"position": {"x": 0, "y": 0, "z": 6}, "target": {"x": 0, "y": 0, "z": 0}, "fov": 35, "zoom": 1.0}

    @staticmethod
    def _render(camera_info):
        return RenderLight.execute(light_info={"lights": [directional()]}, width=64, height=64, ambient=0.2,
                                   camera_info=camera_info).result[0]

    def test_a_camera_list_renders_its_first_camera(self):
        other = {**self.SIDE, "position": {"x": 6, "y": 0, "z": 0}}
        assert torch.equal(self._render([self.SIDE, other]), self._render(self.SIDE))

    def test_orthographic_framing_does_not_depend_on_distance(self):
        far = {"position": {"x": 0, "y": 0, "z": 12}}
        ortho = {**self.SIDE, "cameraType": "orthographic", "frustum": {"top": 2.0, "bottom": -2.0}}
        assert torch.allclose(self._render(ortho), self._render({**ortho, **far}), atol=1e-3)
        assert not torch.allclose(self._render(self.SIDE), self._render({**self.SIDE, **far}), atol=1e-3)


class TestRenderLight:
    @staticmethod
    def _render(lights, **kwargs):
        defaults = dict(width=96, height=96, ambient=0.2)
        defaults.update(kwargs)
        light_info = lights if isinstance(lights, dict) else {"lights": lights}
        return RenderLight.execute(light_info=light_info, **defaults)

    def test_output_shape_and_range(self):
        lights = CreateLightInfo.execute(editor_state=[directional()]).result[0]
        image, _ = self._render(lights).result
        assert image.shape == (1, 96, 96, 3)
        assert 0.0 <= float(image.min()) and float(image.max()) <= 1.0

    def test_lambert_brdf_divides_by_pi(self):
        lights = CreateLightInfo.execute(editor_state=[directional(intensity=1.0)]).result[0]
        image, _ = self._render(lights, ambient=0.0).result
        expected = linear_to_srgb(srgb_to_linear(torch.tensor([0.8])) / math.pi)
        assert abs(float(image.max()) - float(expected)) < 0.01

    def test_near_field_falloff_is_clamped(self):
        lights = CreateLightInfo.execute(editor_state=[
            {"type": "point", "color": "#ffffff", "intensity": 0.01,
             "position": {"x": 3.0, "y": -0.999, "z": 0.0}}]).result[0]
        image, _ = self._render(lights, ambient=0.0).result
        expected = linear_to_srgb(srgb_to_linear(torch.tensor([0.541])) * 0.01 * 100.0 / math.pi)
        assert float(image.max()) < float(expected) + 0.01

    def test_light_direction_changes_the_image(self):
        def render_at(x):
            lights = [directional(position={"x": x, "y": 7.0, "z": 7.0})]
            return self._render(lights).result[0]

        assert not torch.allclose(render_at(-8.0), render_at(8.0))

    def test_multiple_lights_accumulate(self):
        one = self._render([directional(intensity=0.5)]).result[0]
        two = self._render([directional(intensity=0.5),
                            directional(intensity=0.5)]).result[0]
        assert float(two.sum()) > float(one.sum())

    def test_no_lights_renders_ambient_only(self):
        image, per_light = self._render([]).result
        assert float(image.std()) < 0.2
        assert float(image.max()) <= 0.55
        assert per_light.shape == image.shape

    @staticmethod
    def _shadow_rows(image):
        return image[0, -12:, :, 0]

    def test_light_radius_softens_the_shadow_edge(self):
        behind = dict(position={"x": 0.0, "y": 3.0, "z": -7.0}, intensity=1.0)
        hard, _ = self._render([directional(**behind)], ambient=0.0).result
        soft, _ = self._render([directional(radius=30.0, **behind)], ambient=0.0).result
        hard_levels = self._shadow_rows(hard).round(decimals=3).unique().numel()
        soft_levels = self._shadow_rows(soft).round(decimals=3).unique().numel()
        assert hard_levels <= 3
        assert soft_levels > hard_levels + 5

    def test_cast_shadow_false_disables_the_shadow(self):
        behind = dict(position={"x": 0.0, "y": 3.0, "z": -7.0}, intensity=1.0)
        shadowed, _ = self._render([directional(**behind)], ambient=0.0).result
        unshadowed, _ = self._render([directional(castShadow=False, **behind)], ambient=0.0).result
        assert float(self._shadow_rows(shadowed).min()) == 0.0
        assert float(self._shadow_rows(unshadowed).min()) > 0.1

    def test_per_light_isolates_each_light(self):
        left = directional(position={"x": -7.0, "y": 7.0, "z": 0.0}, intensity=1.0)
        right = directional(position={"x": 7.0, "y": 7.0, "z": 0.0}, intensity=1.0)
        _, per_light = self._render([left, right], ambient=0.2).result
        left_alone, _ = self._render([left], ambient=0.0).result
        assert per_light.shape == (2, 96, 96, 3)
        assert torch.allclose(per_light[0], left_alone[0])
        assert not torch.allclose(per_light[0], per_light[1])

    def test_hemisphere_fill_lights_up_facing_surfaces_from_the_sky(self):
        floor_lit, _ = self._render([], ambient=1.0, sky_color="#ffffff", ground_color="#000000").result
        floor_dark, _ = self._render([], ambient=1.0, sky_color="#000000", ground_color="#ffffff").result
        floor = (slice(None), slice(-8, None), slice(None), 0)
        assert float(floor_lit[floor].min()) > 0.3
        assert float(floor_dark[floor].max()) < 0.01

    def test_a_pending_interrupt_stops_the_render(self):
        lights = CreateLightInfo.execute(editor_state=[directional()]).result[0]
        comfy.model_management.interrupt_current_processing(True)
        try:
            with pytest.raises(comfy.model_management.InterruptProcessingException):
                self._render(lights)
        finally:
            comfy.model_management.interrupt_current_processing(False)

    def test_an_interrupt_during_soft_shadows_stops_at_the_next_sample(self, monkeypatch):
        traced = []

        def trace_then_cancel(*args, **kwargs):
            traced.append(1)
            comfy.model_management.interrupt_current_processing(True)
            return any_hit_rays_bvh(*args, **kwargs)

        monkeypatch.setattr(lighting, "any_hit_rays_bvh", trace_then_cancel)
        lights = CreateLightInfo.execute(editor_state=[directional(radius=5.0)]).result[0]
        try:
            with pytest.raises(comfy.model_management.InterruptProcessingException):
                self._render(lights, shadow_samples=16)
        finally:
            comfy.model_management.interrupt_current_processing(False)
        assert len(traced) == 1

    def test_an_interrupt_stops_before_the_next_light(self, monkeypatch):
        traced = []

        def trace_then_cancel(*args, **kwargs):
            traced.append(1)
            comfy.model_management.interrupt_current_processing(True)
            return any_hit_rays_bvh(*args, **kwargs)

        monkeypatch.setattr(lighting, "any_hit_rays_bvh", trace_then_cancel)
        lights = CreateLightInfo.execute(editor_state=[directional(), directional()]).result[0]
        try:
            with pytest.raises(comfy.model_management.InterruptProcessingException):
                self._render(lights)
        finally:
            comfy.model_management.interrupt_current_processing(False)
        assert len(traced) == 1

    def test_a_raw_spot_wider_than_90_degrees_renders_like_the_clamped_one(self):
        spot = {"type": "spot", "color": "#ffffff", "intensity": 8.0, "position": {"x": 0.0, "y": 2.0, "z": 0.0},
                "target": {"x": 0.0, "y": 0.0, "z": 0.0}, "innerConeAngle": 30.0, "castShadow": False}
        wide, _ = self._render([{**spot, "outerConeAngle": 120.0}]).result
        clamped, _ = self._render([{**spot, "outerConeAngle": 90.0}]).result
        assert torch.allclose(wide, clamped)

    def test_sky_matches_the_floor_color(self):
        image, _ = self._render([], camera_info={
            "position": {"x": 0, "y": 0.5, "z": 8}, "target": {"x": 0, "y": 0.5, "z": 0},
            "fov": 35, "zoom": 1.0, "cameraType": "perspective"}).result
        sky = image[0, :8, :, :]
        assert torch.allclose(sky, torch.full_like(sky, 0x8a / 255), atol=1e-3)

    def test_default_and_explicit_camera_differ(self):
        lights = [directional()]
        default_view = self._render(lights).result[0]
        side_view = self._render(lights, camera_info={
            "position": {"x": 8, "y": 1, "z": 0}, "target": {"x": 0, "y": 0, "z": 0},
            "fov": 35, "zoom": 1.0, "cameraType": "perspective"}).result[0]
        assert not torch.allclose(default_view, side_view)
