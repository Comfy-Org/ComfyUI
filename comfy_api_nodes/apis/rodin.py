from enum import Enum

from pydantic import BaseModel, Field


class Rodin3DGenerateRequest(BaseModel):
    seed: int = Field(..., description="seed_")
    tier: str = Field(..., description="Tier of generation.")
    material: str = Field(..., description="The material type.")
    quality_override: int = Field(..., description="The poly count of the mesh.")
    mesh_mode: str = Field(..., description="It controls the type of faces of generated models.")
    TAPose: bool | None = Field(None, description="")


class Rodin3DGen25Request(BaseModel):

    tier: str = Field(..., description="Gen-2.5 tier (e.g. Gen-2.5-High).")
    prompt: str | None = Field(None, description="Required for Text-to-3D; ignored otherwise.")
    seed: int | None = Field(None, description="0-65535.")
    material: str | None = Field(None, description="PBR | Shaded | All | None.")
    geometry_file_format: str | None = Field(None, description="glb | usdz | fbx | obj | stl.")
    texture_mode: str | None = Field(None, description="legacy | extreme-low | low | medium | high.")
    mesh_mode: str | None = Field(None, description="Raw (triangular) | Quad.")
    quality_override: int | None = Field(None, description="Mesh face count override.")
    geometry_instruct_mode: str | None = Field(None, description="faithful | creative.")
    bbox_condition: list[int] | None = Field(None, description="Bounding box [Width(Y), Height(Z), Length(X)] in cm.")
    height: int | None = Field(None, description="Approximate model height in cm.")
    TAPose: bool | None = Field(None, description="T/A pose for human-like models.")
    hd_texture: bool | None = Field(None, description="Enhanced texture quality.")
    texture_delight: bool | None = Field(None, description="Remove baked lighting from textures.")
    is_micro: bool | None = Field(None, description="Micro detail (Extreme-High only).")
    use_original_alpha: bool | None = Field(None, description="Preserve image transparency.")
    preview_render: bool | None = Field(None, description="Generate high-quality preview render.")
    addons: list[str] | None = Field(None, description='Optional addons, e.g. ["HighPack"].')


class RodinRiggingRequest(BaseModel):

    asset_id: str | None = Field(None, description="Task uuid of a Rodin model; exclusive with the model file.")
    bone_template: str = Field(..., description="auto | human | quadruped | bird | dragon | kaiju.")
    skinning_method: str = Field(..., description="shell | core.")
    animation_preset: str | None = Field(None, description="Stock animation id, e.g. human_000089.")
    in_place: bool | None = Field(None, description="Export looping animations without travel.")
    geometry_file_format: str = Field(..., description="glb | fbx | usdz.")
    export_skeleton_type: str = Field(..., description="rodin | ue5 | unity | actorcore.")


class RodinPolygenRequest(BaseModel):

    asset_id: str | None = Field(None, description="Task uuid of a Rodin Gen-2 or Gen-2.5 model.")
    prompt: str | None = Field(None, description="Text input, up to 1024 characters.")
    face_count: int = Field(..., description="Triangle budget, 200-10000.")
    mesh_mode: str = Field(..., description="Quad | Raw (triangular) | NGon.")
    geometry_file_format: str = Field(..., description="glb | usdz | fbx | obj | stl.")
    material: str | None = Field(None, description="PBR | Shaded; geometry only when omitted.")
    texture_mode: str | None = Field(None, description="extreme-low | low | medium | high | extreme-high.")
    uhd_texture: bool | None = Field(None, description="Sharper base color texture.")
    resolution: str | None = Field(None, description="Basic | High.")
    transfer_texture: bool | None = Field(None, description="Uploaded models only: keep the original texture.")


class GenerateJobsData(BaseModel):
    uuids: list[str] = Field(..., description="str LIST")
    subscription_key: str = Field(..., description="subscription key")


class Rodin3DGenerateResponse(BaseModel):
    message: str | None = Field(None, description="Return message.")
    error: str | None = Field(None, description="Rejection code; Rodin sends it with HTTP status 201.")
    prompt: str | None = Field(None, description="Generated Prompt from image.")
    submit_time: str | None = Field(None, description="Submit Time")
    uuid: str | None = Field(None, description="Task str")
    jobs: GenerateJobsData | None = Field(None, description="Details of jobs")


class JobStatus(str, Enum):
    """
    Status for jobs
    """

    Done = "Done"
    Failed = "Failed"
    Generating = "Generating"
    Waiting = "Waiting"


class Rodin3DCheckStatusRequest(BaseModel):
    subscription_key: str = Field(..., description="subscription from generate endpoint")


class JobItem(BaseModel):
    uuid: str = Field(..., description="uuid")
    status: JobStatus = Field(..., description="Status Currently")


class Rodin3DCheckStatusResponse(BaseModel):
    jobs: list[JobItem] = Field(..., description="Job status List")


class Rodin3DDownloadRequest(BaseModel):
    task_uuid: str = Field(..., description="Task str")


class RodinResourceItem(BaseModel):
    url: str = Field(..., description="Download Url")
    name: str = Field(..., description="File name with ext")


class Rodin3DDownloadResponse(BaseModel):
    items: list[RodinResourceItem] = Field(..., alias="list", description="Source List")
