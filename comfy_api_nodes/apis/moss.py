from pydantic import BaseModel, Field


class MossImageWatermark(BaseModel):
    enabled: bool = Field(...)


class MossImageRequest(BaseModel):
    model: str = Field(...)
    prompt: str = Field(...)
    negative_prompt: str | None = Field(None)
    prompt_enhance: bool = Field(...)
    size: str = Field(..., description="Output resolution as 'widthxheight'.")
    seed: int = Field(...)
    num_inference_steps: int = Field(...)
    guidance_scale: float = Field(...)
    output_watermark: MossImageWatermark = Field(...)


class MossImageData(BaseModel):
    url: str = Field(...)


class MossImageResponse(BaseModel):
    data: list[MossImageData] = Field(..., min_length=1)
