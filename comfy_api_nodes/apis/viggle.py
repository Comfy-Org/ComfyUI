from pydantic import BaseModel, Field


class ViggleRenderRequest(BaseModel):
    image_url: str = Field(...)
    motion_video_url: str = Field(...)
    model: str = Field(...)
    background_mode: str = Field(...)
    bg_color: str | None = Field(None)


class ViggleVideo(BaseModel):
    id: str = Field(...)
    status: str = Field(...)
    video_url: str | None = Field(None)
    alpha_url: str | None = Field(None)
