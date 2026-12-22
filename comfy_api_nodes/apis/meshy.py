from typing import TypedDict

from pydantic import BaseModel, Field

from comfy_api.latest import Input


class InputShouldRemesh(TypedDict):
    should_remesh: str
    topology: str
    target_polycount: int


class InputShouldTexture(TypedDict):
    should_texture: str
    enable_pbr: bool
    texture_resolution: str
    texture_prompt: str
    texture_image: Input.Image | None


class InputSmartTopologyModel(TypedDict):
    model: str
    topology: str


class MeshyTextToModelRequest(BaseModel):
    mode: str = Field("preview")
    prompt: str = Field(..., max_length=600)
    art_style: str = Field(...)
    topology: str | None = Field(..., description="'quad' or 'triangle'")
    target_polycount: int | None = Field(..., ge=100, le=300000)
    should_remesh: bool = Field(
        True,
        description="False returns the original mesh, ignoring topology and polycount.",
    )
    symmetry_mode: str = Field(..., description="'auto', 'off' or 'on'")
    pose_mode: str = Field(...)
    geometry_resolution: str | None = Field(None)
    seed: int = Field(...)
    moderation: bool = Field(False)


class MeshyRefineTask(BaseModel):
    mode: str = Field("refine")
    preview_task_id: str = Field(...)
    enable_pbr: bool | None = Field(...)
    texture_resolution: str = Field(...)
    texture_prompt: str | None = Field(...)
    texture_image_url: str | None = Field(...)
    moderation: bool = Field(False)


class MeshySmartTopologyTextToModelRequest(BaseModel):
    prompt: str = Field(...)
    should_texture: bool = Field(False)
    topology: str | None = Field(None)
    target_polycount: int = Field(...)
    pose_mode: str | None = Field(None)
    target_formats: list[str] = Field(...)
    moderation: bool = Field(False)


class MeshyImageToModelRequest(BaseModel):
    image_url: str | None = Field(None)
    image_urls: list[str] | None = Field(None)
    topology: str | None = Field(None)
    target_polycount: int | None = Field(None)
    should_remesh: bool | None = Field(None)
    should_texture: bool = Field(...)
    texture_model: str | None = Field(None)
    enable_pbr: bool | None = Field(None)
    texture_resolution: str | None = Field(None)
    texture_prompt: str | None = Field(None)
    texture_image_url: str | None = Field(None)
    pose_mode: str | None = Field(None)
    geometry_resolution: str | None = Field(None)
    target_formats: list[str] = Field(...)
    moderation: bool = Field(False)


class MeshyRiggingRequest(BaseModel):
    input_task_id: str = Field(...)
    height_meters: float = Field(...)
    animation_type: str | None = Field(None)
    skeleton_template: str | None = Field(None)


class MeshyAnimationRequest(BaseModel):
    rig_task_id: str = Field(...)
    action_id: int | None = Field(None)
    motion_task_id: str | None = Field(None)


class MeshyVideoToMotionRequest(BaseModel):
    video_url: str = Field(...)


class MeshyTextureRequest(BaseModel):
    input_task_id: str = Field(...)
    uv_mode: str | None = Field(None)
    enable_pbr: bool | None = Field(None)
    texture_resolution: str | None = Field(None)
    texture_prompt: str | None = Field(None)
    texture_image_url: str | None = Field(None)
    multiview_image_urls: list[str] | None = Field(None)
    target_formats: list[str] = Field(...)


class MeshyReliefRequest(BaseModel):
    image_url: str = Field(...)
    variant: str = Field(...)
    should_generate_model: bool = Field(...)
    size_mm: float = Field(...)
    carving_mode: str = Field(...)
    carving_depth_mm: float = Field(...)
    remove_base: bool = Field(...)
    removal_threshold: float | None = Field(None)
    base_thickness_mm: float | None = Field(None)
    bend_mode: str = Field(...)
    bend_axis: str | None = Field(None)
    bend_angle: float | None = Field(None)
    mesh_resolution: int = Field(...)
    target_formats: list[str] = Field(...)
    color_mapping: bool = Field(...)


class MeshyRiggingCheckRequest(BaseModel):
    input_task_id: str = Field(...)


class MeshyModelEditRequest(BaseModel):
    input_task_id: str | None = Field(None)
    model_url: str | None = Field(None)
    prompt: str = Field(...)
    reference_image_urls: list[str] | None = Field(None)


class MeshyModelsUrls(BaseModel):
    glb: str = Field("")
    fbx: str = Field("")
    usdz: str = Field("")
    obj: str = Field("")
    stl: str = Field("")
    three_mf: str = Field("", alias="3mf")


class MeshyV2TaskOutput(BaseModel):
    model_urls: MeshyModelsUrls = Field(MeshyModelsUrls())
    thumbnail_url: str | None = Field(None)
    depth_map_url: str | None = Field(None)
    rigged_character_glb_url: str | None = Field(None)
    rigged_character_fbx_url: str | None = Field(None)
    animation_glb_url: str | None = Field(None)
    animation_fbx_url: str | None = Field(None)
    motion_url: str | None = Field(None)


class MeshyV2Task(BaseModel):
    id: str = Field(...)
    output: MeshyV2TaskOutput = Field(...)


class MeshyRiggingCheckReason(BaseModel):
    code: str | None = Field(None)
    message: str | None = Field(None)


class MeshyRiggingCheckOutput(BaseModel):
    riggable: bool = Field(...)
    animatable: bool = Field(...)
    animation_type: str = Field(...)
    reasons: list[MeshyRiggingCheckReason] = Field([])


class MeshyRiggingCheckTask(BaseModel):
    id: str = Field(...)
    output: MeshyRiggingCheckOutput = Field(...)
