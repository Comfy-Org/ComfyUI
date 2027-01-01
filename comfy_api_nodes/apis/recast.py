from pydantic import BaseModel, Field


class RecastProRequest(BaseModel):
    video_url: str = Field(...)
    reference_image_urls: list[str] = Field(...)
    prompt: str | None = Field(None)
    keep_original_outfit: bool = Field(...)
    resolution: str = Field(...)


class RecastProVideo(BaseModel):
    url: str = Field(...)


class RecastProResult(BaseModel):
    video: RecastProVideo = Field(...)
