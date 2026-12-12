from pydantic import BaseModel, Field


class Hi3DGenerateRequest(BaseModel):
    request_type: str = Field(...)
    resolution: str = Field(...)
    pbr: str | None = Field(None)
    rmbg: str | None = Field(None)
    face: int | None = Field(None)
    format: str = Field(...)
    images: str | None = Field(None)
    multi_images: list[str] | None = Field(None)
    multi_images_bit: str | None = Field(None)
    mesh_url: str | None = Field(None)


class Hi3DReliefRequest(BaseModel):
    image: str = Field(...)
    model_type: str = Field(...)
    width: int = Field(...)
    height_relief: float = Field(...)
    sculpmode: str = Field(...)
    rmbg: str = Field(...)
    degree_rmbg: float | None = Field(None)
    shape_base: str | None = Field(None)
    thickness_base: float | None = Field(None)
    format: str = Field(...)


class Hi3DSplitRequest(BaseModel):
    mesh_url: str = Field(...)
    model: str = Field(...)
    part: str | None = Field(None)
    joint: str | None = Field(None)
    merge: str | None = Field(None)
    level: str | None = Field(None)
    format: str = Field(...)


class Hi3DMulticolorRequest(BaseModel):
    mesh_url: str = Field(...)
    number_color: int = Field(...)
    format: str = Field(...)


class Hi3DTaskData(BaseModel):
    task_id: str | None = Field(None)
    state: str | None = Field(None)
    url: str | None = Field(None)
    cover_url: str | None = Field(None)


class Hi3DTaskResult(BaseModel):
    code: int | None = Field(None)
    msg: str | None = Field(None)
    data: Hi3DTaskData | None = Field(None)
