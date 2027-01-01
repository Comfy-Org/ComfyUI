import logging
from io import BytesIO

from typing_extensions import override

from comfy_api.latest import IO, ComfyExtension
from comfy_api_nodes.apis.quiver import (
    QuiverIconStyle,
    QuiverIconStyleAttributes,
    QuiverIconSubject,
    QuiverIconsRequest,
    QuiverIconsResponse,
    QuiverImageObject,
    QuiverImageToSVGRequest,
    QuiverSVGAttributes,
    QuiverSVGResponse,
    QuiverTextToSVGRequest,
    QuiverViewBox,
)
from comfy_api_nodes.util import (
    ApiEndpoint,
    router_op,
    sync_op,
    upload_image_to_comfyapi,
    validate_string,
)
from comfy_extras.nodes_images import SVG

_LEGACY_ARROW_MODELS = ["arrow-2", "arrow-2-telos"]
_ARROW_MODELS = ["arrow-2", "arrow-2-telos", "arrow-2.5", "arrow-2.5-telos"]
_EFFORT_LEVELS = ["low", "medium", "high", "xhigh"]
_TOKEN_MODEL_RATES = {
    "arrow-2": (4, 20),
    "arrow-2-telos": (6, 30),
    "arrow-2.5": (4, 20),
    "arrow-2.5-telos": (6, 30),
}
_NO_SAMPLING_MODELS = ("arrow-2-telos", "arrow-2.5-telos")
_ARROW_25_MODELS = ["arrow-2.5", "arrow-2.5-telos"]
_ICON_LINE_CAPS = ["default", "butt", "round", "square"]
_ICON_FILL_STYLES = ["default", "outline", "solid"]
_MAX_ICON_SUBJECTS = 9
_MAX_SUBJECT_CHARS = 256
# (min input, min output for one icon, min output per extra icon, then the same three maxima)
_ICON_TOKENS = (379, 3838, 1703, 1731, 14550, 5622)
_REFERENCE_CAP = 14

_GENERATION_TOKENS = {
    "arrow-2": {
        "low": (713, 1100, 723, 20000),
        "medium": (713, 2200, 723, 34000),
        "high": (713, 2200, 723, 36000),
        "xhigh": (713, 2200, 723, 38000),
    },
    "arrow-2-telos": {
        "low": (476, 1100, 749, 36000),
        "medium": (476, 1300, 749, 67000),
        "high": (476, 1300, 749, 71000),
        "xhigh": (476, 10000, 749, 106000),
    },
    "arrow-2.5": {
        "low": (1481, 3693, 1882, 66155),
        "medium": (1481, 3693, 1882, 66155),
        "high": (1481, 3693, 1882, 66155),
        "xhigh": (1481, 3693, 1882, 76977),
    },
    "arrow-2.5-telos": {
        "low": (988, 1943, 1256, 14616),
        "medium": (988, 1943, 1256, 33052),
        "high": (988, 1943, 1256, 67544),
        "xhigh": (988, 1943, 1256, 110400),
    },
}
_VECTORIZATION_TOKENS = {
    "arrow-2": {
        "low": (591, 600, 783, 23000),
        "medium": (591, 1300, 783, 36000),
        "high": (591, 1300, 783, 38000),
        "xhigh": (591, 1300, 783, 40000),
    },
    "arrow-2-telos": {
        "low": (394, 300, 522, 47000),
        "medium": (394, 300, 522, 48000),
        "high": (394, 300, 522, 101000),
        "xhigh": (394, 12000, 522, 115000),
    },
    "arrow-2.5": {
        "low": (864, 1398, 1126, 37581),
        "medium": (864, 1398, 1126, 37581),
        "high": (864, 1398, 1126, 37581),
        "xhigh": (864, 1398, 1126, 37581),
    },
    "arrow-2.5-telos": {
        "low": (576, 392, 752, 7138),
        "medium": (576, 392, 752, 10568),
        "high": (576, 392, 752, 25688),
        "xhigh": (576, 392, 752, 55876),
    },
}


def _effort_bands(model, tokens, effort):
    rate_in, rate_out = _TOKEN_MODEL_RATES[model]

    def band(level):
        min_in, min_out, max_in, max_out = tokens[model][level]
        return (
            '{"type":"range_usd",'
            f'"min_usd":({min_in} * {rate_in} + {min_out} * {rate_out}) * 1.43 / 1000000,'
            f'"max_usd":({max_in} * {rate_in} + {max_out} * {rate_out}) * 1.43 / 1000000,'
            '"format":{"approximate":true}}'
        )

    levels = [f'{effort} = "{level}" ? {band(level)}' for level in ("low", "medium", "xhigh")]
    return " : ".join([*levels, band("high")])


def _arrow_price_badge(tokens, models=None, effort="widgets.reasoning_effort", effort_widget="reasoning_effort"):
    models = models or _ARROW_MODELS
    *tested, fallback = models
    branches = [f'widgets.model = "{m}" ? ({_effort_bands(m, tokens, effort)})' for m in tested]
    expr = " : ".join([*branches, f"({_effort_bands(fallback, tokens, effort)})"])
    return IO.PriceBadge(
        depends_on=IO.PriceBadgeDepends(widgets=["model", effort_widget]),
        expr=f"({expr})",
    )


def _reasoning_effort_input():
    return IO.Combo.Input(
        "reasoning_effort",
        options=_EFFORT_LEVELS,
        default="high",
        optional=True,
        tooltip="How much reasoning the model spends before drawing. Higher levels improve "
        "detail and cost more tokens.",
    )


def _arrow_sampling_inputs():
    """Shared sampling inputs for all Arrow model variants."""
    return [
        IO.Float.Input(
            "temperature",
            default=1.0,
            min=0.0,
            max=2.0,
            step=0.1,
            display_mode=IO.NumberDisplay.slider,
            tooltip="Randomness control. Higher values increase randomness.",
            advanced=True,
        ),
        IO.Float.Input(
            "top_p",
            default=1.0,
            min=0.05,
            max=1.0,
            step=0.05,
            display_mode=IO.NumberDisplay.slider,
            tooltip="Nucleus sampling parameter.",
            advanced=True,
        ),
        IO.Float.Input(
            "presence_penalty",
            default=0.0,
            min=-2.0,
            max=2.0,
            step=0.1,
            display_mode=IO.NumberDisplay.slider,
            tooltip="Token presence penalty.",
            advanced=True,
        ),
    ]


def _v2_view_box_inputs(optional):
    return [
        IO.Int.Input(
            "width",
            default=0,
            min=0,
            max=8192,
            tooltip="Width of the output SVG canvas (viewBox), in user units. Set both width and "
            "height to control the output size and aspect ratio; leave either at 0 to let the model "
            "choose, which usually gives a square canvas.",
            advanced=True,
            optional=optional,
        ),
        IO.Int.Input(
            "height",
            default=0,
            min=0,
            max=8192,
            tooltip="Height of the output SVG canvas (viewBox), in user units. Set both width and "
            "height to control the output size and aspect ratio; leave either at 0 to let the model "
            "choose, which usually gives a square canvas.",
            advanced=True,
            optional=optional,
        ),
    ]


def _v2_seed_input(optional):
    return IO.Int.Input(
        "seed",
        default=42,
        min=0,
        max=2147483647,
        control_after_generate=True,
        tooltip="Seed to determine if node should re-run; "
        "actual results are nondeterministic regardless of seed.",
        optional=optional,
    )


def _v2_model_tail(model):
    inputs = [
        IO.Combo.Input(
            "reasoning_effort",
            options=_EFFORT_LEVELS,
            default="high",
            tooltip="How much reasoning the model spends before drawing. Higher levels improve "
            "detail and cost more tokens.",
        )
    ]
    if model not in _NO_SAMPLING_MODELS:
        inputs.extend(_arrow_sampling_inputs())
    inputs.extend(_v2_view_box_inputs(optional=False))
    inputs.append(_v2_seed_input(optional=False))
    return inputs


def _v2_text_option(model):
    cap = _REFERENCE_CAP
    return IO.DynamicCombo.Option(
        model,
        [
            IO.String.Input(
                "prompt",
                multiline=True,
                default="",
                tooltip="Text description of the desired SVG output.",
            ),
            IO.String.Input(
                "instructions",
                multiline=True,
                default="",
                tooltip="Additional style or formatting guidance.",
                optional=True,
                advanced=True,
            ),
            IO.Autogrow.Input(
                "reference_images",
                template=IO.Autogrow.TemplatePrefix(
                    IO.Image.Input("image"),
                    prefix="ref_",
                    min=0,
                    max=cap,
                ),
                tooltip=f"Up to {cap} reference images to guide the generation.",
                optional=True,
            ),
            *_v2_model_tail(model),
        ],
    )


def _v2_image_option(model):
    return IO.DynamicCombo.Option(
        model,
        [
            IO.Image.Input("image", tooltip="Input image to vectorize."),
            IO.Boolean.Input(
                "auto_crop",
                default=False,
                tooltip="Automatically crop to the dominant subject.",
                advanced=True,
            ),
            IO.Int.Input(
                "target_size",
                default=0,
                min=0,
                max=4096,
                tooltip="Square resize applied to the input image before vectorizing, in pixels, "
                "128 to 4096. 0 keeps the source size, which vectorizes more cleanly than forcing a "
                "resize. This does not set the output canvas; use width and height for that.",
                advanced=True,
            ),
            *_v2_model_tail(model),
        ],
    )


def _target_size(model):
    target_size = model.get("target_size") or 0
    return max(target_size, 128) if target_size else None


def _view_box_attributes(model):
    width = model.get("width") or 0
    height = model.get("height") or 0
    if width and height:
        return QuiverSVGAttributes(viewBox=QuiverViewBox(width=width, height=height))
    return None


def _v2_price_badge(tokens, models):
    return _arrow_price_badge(
        tokens,
        models=models,
        effort='$lookup(widgets, "model.reasoning_effort")',
        effort_widget="model.reasoning_effort",
    )


class QuiverTextToSVGNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="QuiverTextToSVGNode",
            display_name="Quiver Text to SVG (Legacy)",
            category="partner/image/Quiver",
            description="Generate an SVG from a text prompt using Quiver AI.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Text description of the desired SVG output.",
                ),
                IO.String.Input(
                    "instructions",
                    multiline=True,
                    default="",
                    tooltip="Additional style or formatting guidance.",
                    optional=True,
                    advanced=True,
                ),
                IO.Autogrow.Input(
                    "reference_images",
                    template=IO.Autogrow.TemplatePrefix(
                        IO.Image.Input("image"),
                        prefix="ref_",
                        min=0,
                        max=4,
                    ),
                    tooltip="Up to 4 reference images to guide the generation.",
                    optional=True,
                ),
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option(m, _arrow_sampling_inputs()) for m in _LEGACY_ARROW_MODELS
                    ],
                    tooltip="Model to use for SVG generation.",
                ),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=2147483647,
                    control_after_generate=True,
                    tooltip="Seed to determine if node should re-run; "
                    "actual results are nondeterministic regardless of seed.",
                ),
                _reasoning_effort_input(),
            ],
            outputs=[
                IO.SVG.Output(),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            is_deprecated=True,
            price_badge=_arrow_price_badge(_GENERATION_TOKENS, models=_LEGACY_ARROW_MODELS),
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        model: dict,
        seed: int,
        reasoning_effort: str = None,
        instructions: str = None,
        reference_images: IO.Autogrow.Type = None,
    ) -> IO.NodeOutput:
        validate_string(prompt, strip_whitespace=False, min_length=1)

        references = None
        if reference_images:
            references = []
            for key in reference_images:
                url = await upload_image_to_comfyapi(cls, reference_images[key], mime_type="image/png")
                references.append(QuiverImageObject(url=url))

        instructions_val = instructions.strip() if instructions else None
        if instructions_val == "":
            instructions_val = None

        response = await sync_op(
            cls,
            ApiEndpoint(path="/proxy/quiver/v1/svgs/generations", method="POST"),
            response_model=QuiverSVGResponse,
            data=QuiverTextToSVGRequest(
                model=model["model"],
                reasoning_effort=reasoning_effort,
                prompt=prompt,
                instructions=instructions_val,
                references=references,
                temperature=model.get("temperature"),
                top_p=model.get("top_p"),
                presence_penalty=model.get("presence_penalty"),
            ),
        )

        svg_data = [BytesIO(item.svg.encode("utf-8")) for item in response.data]
        return IO.NodeOutput(SVG(svg_data))


class QuiverImageToSVGNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="QuiverImageToSVGNode",
            display_name="Quiver Image to SVG (Legacy)",
            category="partner/image/Quiver",
            description="Vectorize a raster image into SVG using Quiver AI.",
            inputs=[
                IO.Image.Input(
                    "image",
                    tooltip="Input image to vectorize.",
                ),
                IO.Boolean.Input(
                    "auto_crop",
                    default=False,
                    tooltip="Automatically crop to the dominant subject.",
                    advanced=True,
                ),
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option(
                            m,
                            [
                                IO.Int.Input(
                                    "target_size",
                                    default=0,
                                    min=0,
                                    max=4096,
                                    tooltip="Square resize target in pixels, 128 to 4096. 0 keeps the source "
                                    "image size, which vectorizes more cleanly than forcing a resize.",
                                    advanced=True,
                                ),
                                *_arrow_sampling_inputs(),
                            ],
                        )
                        for m in _LEGACY_ARROW_MODELS
                    ],
                    tooltip="Model to use for SVG vectorization.",
                ),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=2147483647,
                    control_after_generate=True,
                    tooltip="Seed to determine if node should re-run; "
                    "actual results are nondeterministic regardless of seed.",
                ),
                _reasoning_effort_input(),
            ],
            outputs=[
                IO.SVG.Output(),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            is_deprecated=True,
            price_badge=_arrow_price_badge(_VECTORIZATION_TOKENS, models=_LEGACY_ARROW_MODELS),
        )

    @classmethod
    async def execute(
        cls,
        image,
        auto_crop: bool,
        model: dict,
        seed: int,
        reasoning_effort: str = None,
    ) -> IO.NodeOutput:
        image_url = await upload_image_to_comfyapi(cls, image, mime_type="image/png")

        response = await sync_op(
            cls,
            ApiEndpoint(path="/proxy/quiver/v1/svgs/vectorizations", method="POST"),
            response_model=QuiverSVGResponse,
            data=QuiverImageToSVGRequest(
                model=model["model"],
                reasoning_effort=reasoning_effort,
                image=QuiverImageObject(url=image_url),
                auto_crop=auto_crop if auto_crop else None,
                target_size=model.get("target_size") or None,
                temperature=model.get("temperature"),
                top_p=model.get("top_p"),
                presence_penalty=model.get("presence_penalty"),
            ),
        )

        svg_data = [BytesIO(item.svg.encode("utf-8")) for item in response.data]
        return IO.NodeOutput(SVG(svg_data))


async def _v2_text_request(cls: type[IO.ComfyNode], model: dict) -> QuiverTextToSVGRequest:
    validate_string(model["prompt"], strip_whitespace=False, min_length=1)

    references = None
    reference_images = model.get("reference_images")
    if reference_images:
        references = []
        for key in reference_images:
            url = await upload_image_to_comfyapi(cls, reference_images[key], mime_type="image/png")
            references.append(QuiverImageObject(url=url))

    instructions = (model.get("instructions") or "").strip() or None

    return QuiverTextToSVGRequest(
        model=model["model"],
        prompt=model["prompt"],
        instructions=instructions,
        references=references,
        reasoning_effort=model.get("reasoning_effort"),
        temperature=model.get("temperature"),
        top_p=model.get("top_p"),
        presence_penalty=model.get("presence_penalty"),
        attributes=_view_box_attributes(model),
    )


async def _v2_image_request(cls: type[IO.ComfyNode], model: dict) -> QuiverImageToSVGRequest:
    image_url = await upload_image_to_comfyapi(cls, model["image"], mime_type="image/png")

    return QuiverImageToSVGRequest(
        model=model["model"],
        image=QuiverImageObject(url=image_url),
        auto_crop=model.get("auto_crop") or None,
        target_size=_target_size(model),
        reasoning_effort=model.get("reasoning_effort"),
        temperature=model.get("temperature"),
        top_p=model.get("top_p"),
        presence_penalty=model.get("presence_penalty"),
        attributes=_view_box_attributes(model),
    )


class QuiverTextToSVGNodeV2(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="QuiverTextToSVGNodeV2",
            display_name="Quiver Text to SVG (Legacy)",
            category="partner/image/Quiver",
            description="Generate an SVG from a text prompt using Quiver AI.",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[_v2_text_option(model) for model in _ARROW_MODELS],
                    tooltip="Model to use for SVG generation.",
                ),
            ],
            outputs=[
                IO.SVG.Output(),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            is_deprecated=True,
            price_badge=_v2_price_badge(_GENERATION_TOKENS, _ARROW_MODELS),
        )

    @classmethod
    async def execute(cls, model: dict) -> IO.NodeOutput:
        response = await sync_op(
            cls,
            ApiEndpoint(path="/proxy/quiver/v1/svgs/generations", method="POST"),
            response_model=QuiverSVGResponse,
            data=await _v2_text_request(cls, model),
        )

        svg_data = [BytesIO(item.svg.encode("utf-8")) for item in response.data]
        return IO.NodeOutput(SVG(svg_data))


class QuiverImageToSVGNodeV2(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="QuiverImageToSVGNodeV2",
            display_name="Quiver Image to SVG (Legacy)",
            category="partner/image/Quiver",
            description="Vectorize a raster image into SVG using Quiver AI.",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[_v2_image_option(model) for model in _ARROW_MODELS],
                    tooltip="Model to use for SVG vectorization.",
                ),
            ],
            outputs=[
                IO.SVG.Output(),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            is_deprecated=True,
            price_badge=_v2_price_badge(_VECTORIZATION_TOKENS, _ARROW_MODELS),
        )

    @classmethod
    async def execute(cls, model: dict) -> IO.NodeOutput:
        response = await sync_op(
            cls,
            ApiEndpoint(path="/proxy/quiver/v1/svgs/vectorizations", method="POST"),
            response_model=QuiverSVGResponse,
            data=await _v2_image_request(cls, model),
        )

        svg_data = [BytesIO(item.svg.encode("utf-8")) for item in response.data]
        return IO.NodeOutput(SVG(svg_data))


class QuiverTextToSVGNodeV3(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="QuiverTextToSVGNodeV3",
            display_name="Quiver Text to SVG",
            category="partner/image/Quiver",
            description="Generate an SVG from a text prompt using Quiver AI.",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[_v2_text_option(model) for model in _ARROW_25_MODELS],
                    tooltip="Model to use for SVG generation.",
                ),
            ],
            outputs=[
                IO.SVG.Output(),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=_v2_price_badge(_GENERATION_TOKENS, _ARROW_25_MODELS),
        )

    @classmethod
    async def execute(cls, model: dict) -> IO.NodeOutput:
        response = await router_op(
            cls,
            f"quiver/{model['model']}",
            response_model=QuiverSVGResponse,
            data=await _v2_text_request(cls, model),
        )

        svg_data = [BytesIO(item.svg.encode("utf-8")) for item in response.data]
        return IO.NodeOutput(SVG(svg_data))


class QuiverImageToSVGNodeV3(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="QuiverImageToSVGNodeV3",
            display_name="Quiver Image to SVG",
            category="partner/image/Quiver",
            description="Vectorize a raster image into SVG using Quiver AI.",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[_v2_image_option(model) for model in _ARROW_25_MODELS],
                    tooltip="Model to use for SVG vectorization.",
                ),
            ],
            outputs=[
                IO.SVG.Output(),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=_v2_price_badge(_VECTORIZATION_TOKENS, _ARROW_25_MODELS),
        )

    @classmethod
    async def execute(cls, model: dict) -> IO.NodeOutput:
        response = await router_op(
            cls,
            f"quiver/{model['model']}-image-to-svg",
            response_model=QuiverSVGResponse,
            data=await _v2_image_request(cls, model),
        )

        svg_data = [BytesIO(item.svg.encode("utf-8")) for item in response.data]
        return IO.NodeOutput(SVG(svg_data))


def _icons_price_badge():
    count = '$count($filter($split(widgets.subjects, "\n"), function($l) { $trim($l) != "" }))'
    subjects = f"$min([$max([{count}, 1]), {_MAX_ICON_SUBJECTS}])"
    min_in, min_out, min_per, max_in, max_out, max_per = _ICON_TOKENS

    def band(model):
        rate_in, rate_out = _TOKEN_MODEL_RATES[model]
        return (
            '{"type":"range_usd",'
            f'"min_usd":({min_in} * {rate_in} + ({min_out} + {min_per} * ($s - 1)) * {rate_out}) * 1.43 / 1000000,'
            f'"max_usd":({max_in} * {rate_in} + ({max_out} + {max_per} * ($s - 1)) * {rate_out}) * 1.43 / 1000000,'
            '"format":{"approximate":true}}'
        )

    telos, base = band("arrow-2.5-telos"), band("arrow-2.5")
    return IO.PriceBadge(
        depends_on=IO.PriceBadgeDepends(widgets=["subjects", "model"]),
        expr=f'($s := {subjects}; widgets.model = "arrow-2.5-telos" ? {telos} : {base})',
    )


def _icon_subjects(subjects):
    lines = [line.strip() for line in subjects.splitlines() if line.strip()][:_MAX_ICON_SUBJECTS]
    for line in lines:
        if len(line) > _MAX_SUBJECT_CHARS:
            raise ValueError(f"Icon subjects are limited to {_MAX_SUBJECT_CHARS} characters: {line[:60]}")
    return [QuiverIconSubject(text=line) for line in lines]


def _icon_style(style_prompt, references, colors, stroke_width, line_cap, fill_style):
    attributes = QuiverIconStyleAttributes(
        colors=[c.strip() for c in colors.split(",") if c.strip()] or None,
        line_cap=line_cap if line_cap != "default" else None,
        outline_solid=fill_style if fill_style != "default" else None,
        stroke_width=stroke_width or None,
    )
    if not attributes.model_dump(exclude_none=True):
        attributes = None
    if not style_prompt and not references and attributes is None:
        return None
    return QuiverIconStyle(prompt=style_prompt, references=references, attributes=attributes)


class QuiverIconsNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="QuiverIconsNode",
            display_name="Quiver Icon Set",
            category="partner/image/Quiver",
            description="Generate a coordinated set of icon SVGs from one shared style brief using Quiver AI.",
            inputs=[
                IO.Autogrow.Input(
                    "style_reference_images",
                    template=IO.Autogrow.TemplatePrefix(
                        IO.Image.Input("image"),
                        prefix="ref_",
                        min=0,
                        max=_REFERENCE_CAP,
                    ),
                    tooltip=f"Up to {_REFERENCE_CAP} existing icons to copy the style from.",
                    optional=True,
                ),
                IO.String.Input(
                    "subjects",
                    multiline=True,
                    default="",
                    tooltip=f"One icon subject per line, up to {_MAX_ICON_SUBJECTS}. Subjects must differ from "
                    "each other; blank lines are ignored.",
                ),
                IO.Combo.Input(
                    "model",
                    options=_ARROW_25_MODELS,
                    default="arrow-2.5",
                    tooltip="Model to draw the set with. Telos reasons more about structure and holds detail "
                    "better on complex icons, for about the same price.",
                ),
                IO.String.Input(
                    "style_prompt",
                    multiline=True,
                    default="",
                    tooltip="The look shared by every icon in the set, such as stroke weight, line ends, "
                    "corners, colour and how much detail to use.",
                    optional=True,
                ),
                IO.String.Input(
                    "style_ref",
                    default="",
                    tooltip="A saved style id from an earlier run, to draw new subjects in that same style. "
                    "Takes precedence over the style prompt, reference images and the style widgets below.",
                    optional=True,
                ),
                IO.Boolean.Input(
                    "save_style",
                    default=False,
                    tooltip="Ask Quiver to save this run's style and return its id, so later runs can extend "
                    "the set. Subject to your Quiver organization's storage policy.",
                    advanced=True,
                    optional=True,
                ),
                IO.String.Input(
                    "colors",
                    default="",
                    tooltip="Comma-separated hex colours the set should be drawn from, such as "
                    "#0f172a, #f97316. Leave empty to let the model choose.",
                    advanced=True,
                    optional=True,
                ),
                IO.Float.Input(
                    "stroke_width",
                    default=0.0,
                    min=0.0,
                    max=1000.0,
                    step=0.25,
                    tooltip="Exact stroke width for every outline, in user units. 0 lets the model choose.",
                    advanced=True,
                    optional=True,
                ),
                IO.Combo.Input(
                    "line_cap",
                    options=_ICON_LINE_CAPS,
                    default="default",
                    tooltip="How open stroke ends are drawn.",
                    advanced=True,
                    optional=True,
                ),
                IO.Combo.Input(
                    "fill_style",
                    options=_ICON_FILL_STYLES,
                    default="default",
                    tooltip="Whether the icons are drawn as outlines or as filled shapes.",
                    advanced=True,
                    optional=True,
                ),
                *_v2_view_box_inputs(optional=True),
                _v2_seed_input(optional=True),
            ],
            outputs=[
                IO.SVG.Output(tooltip="One SVG per subject, in the order the subjects were listed."),
                IO.String.Output(
                    "style_ref",
                    tooltip="The saved style id, when save_style asked for one and Quiver saved it. "
                    "Feed it back into style_ref to add subjects in the same style.",
                ),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=_icons_price_badge(),
        )

    @classmethod
    async def execute(
        cls,
        subjects: str,
        model: str,
        style_prompt: str = "",
        style_reference_images: IO.Autogrow.Type = None,
        style_ref: str = "",
        save_style: bool = False,
        colors: str = "",
        stroke_width: float = 0.0,
        line_cap: str = "default",
        fill_style: str = "default",
        width: int = 0,
        height: int = 0,
        seed: int = 42,
    ) -> IO.NodeOutput:
        icon_subjects = _icon_subjects(subjects)
        if not icon_subjects:
            raise ValueError("Enter at least one icon subject.")

        saved_style = style_ref.strip() or None
        style = None
        if saved_style is None:
            references = None
            if style_reference_images:
                references = [
                    QuiverImageObject(url=await upload_image_to_comfyapi(cls, image, mime_type="image/png"))
                    for image in style_reference_images.values()
                ]
            style = _icon_style(
                style_prompt.strip() or None, references, colors, stroke_width, line_cap, fill_style
            )

        response = await router_op(
            cls,
            f"quiver/{model}-icon-set",
            response_model=QuiverIconsResponse,
            data=QuiverIconsRequest(
                model=model,
                subjects=icon_subjects,
                style=style,
                sRef=saved_style,
                allow_styles=save_style or None,
                attributes=_view_box_attributes({"width": width, "height": height}),
            ),
        )

        failed = [item.subject for item in response.data if item.status == "failed"]
        if failed:
            logging.warning("Quiver drew no icon for: %s", ", ".join(failed))
        svg_data = [BytesIO(item.svg.encode("utf-8")) for item in response.data if item.status != "failed"]
        if not svg_data:
            raise ValueError("Quiver returned no icons for these subjects.")
        return IO.NodeOutput(SVG(svg_data), response.sRef or "")


class QuiverExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            QuiverTextToSVGNode,
            QuiverImageToSVGNode,
            QuiverTextToSVGNodeV2,
            QuiverImageToSVGNodeV2,
            QuiverTextToSVGNodeV3,
            QuiverImageToSVGNodeV3,
            QuiverIconsNode,
        ]


async def comfy_entrypoint() -> QuiverExtension:
    return QuiverExtension()
