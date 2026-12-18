from pydantic import BaseModel, Field


class QuiverImageObject(BaseModel):
    url: str = Field(...)


class QuiverViewBox(BaseModel):
    minX: int = Field(default=0)
    minY: int = Field(default=0)
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)


class QuiverSVGAttributes(BaseModel):
    viewBox: QuiverViewBox | None = Field(default=None)


class QuiverTextToSVGRequest(BaseModel):
    model: str = Field(...)
    prompt: str = Field(...)
    reasoning_effort: str | None = Field(default=None)
    instructions: str | None = Field(default=None)
    references: list[QuiverImageObject] | None = Field(default=None, max_length=14)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    attributes: QuiverSVGAttributes | None = Field(default=None)


class QuiverImageToSVGRequest(BaseModel):
    model: str = Field(...)
    image: QuiverImageObject = Field(...)
    reasoning_effort: str | None = Field(default=None)
    auto_crop: bool | None = Field(default=None)
    target_size: int | None = Field(default=None, ge=128, le=4096)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    attributes: QuiverSVGAttributes | None = Field(default=None)


class QuiverSVGResponseItem(BaseModel):
    svg: str = Field(...)
    mime_type: str | None = Field(default="image/svg+xml")


class QuiverSVGUsage(BaseModel):
    total_tokens: int | None = Field(default=None)
    input_tokens: int | None = Field(default=None)
    output_tokens: int | None = Field(default=None)


class QuiverSVGResponse(BaseModel):
    id: str | None = Field(default=None)
    created: int | None = Field(default=None)
    data: list[QuiverSVGResponseItem] = Field(...)
    usage: QuiverSVGUsage | None = Field(default=None)


class QuiverIconStyleAttributes(BaseModel):
    colors: list[str] | None = Field(default=None, max_length=32)
    line_cap: str | None = Field(default=None)
    outline_solid: str | None = Field(default=None)
    stroke_width: float | None = Field(default=None, gt=0)
    viewbox_size: int | None = Field(default=None, gt=0)


class QuiverIconStyle(BaseModel):
    prompt: str | None = Field(default=None, max_length=10000)
    attributes: QuiverIconStyleAttributes | None = Field(default=None)
    references: list[QuiverImageObject] | None = Field(default=None, max_length=14)


class QuiverIconSubject(BaseModel):
    text: str = Field(..., min_length=1, max_length=256)


class QuiverIconsRequest(BaseModel):
    model: str = Field(...)
    subjects: list[QuiverIconSubject] = Field(..., min_length=1, max_length=9)
    style: QuiverIconStyle | None = Field(default=None)
    sRef: str | None = Field(default=None)
    allow_styles: bool | None = Field(default=None)
    attributes: QuiverSVGAttributes | None = Field(default=None)


class QuiverIconsResponseItem(BaseModel):
    subject: str = Field(...)
    svg: str = Field(...)
    artwork_id: str | None = Field(default=None)
    status: str | None = Field(default=None)
    mime_type: str | None = Field(default="image/svg+xml")


class QuiverIconsResponse(BaseModel):
    id: str | None = Field(default=None)
    created: int | None = Field(default=None)
    data: list[QuiverIconsResponseItem] = Field(...)
    sRef: str | None = Field(default=None)
    style_created: bool | None = Field(default=None)
    usage: QuiverSVGUsage | None = Field(default=None)
