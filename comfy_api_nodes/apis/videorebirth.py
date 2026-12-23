from pydantic import BaseModel, Field


class BachReferenceInput(BaseModel):
    type: str = Field(...)
    url: str = Field(...)


class BachVideoInput(BaseModel):
    task: str = Field(...)
    task_mode: str | None = Field(None)
    prompt: str = Field(...)
    duration: int | None = Field(None)
    generate_audio: bool = Field(...)
    aspect_ratio: str | None = Field(None)
    resolution: str = Field(...)
    seed: int = Field(...)
    image_url: str | None = Field(None)
    end_image_url: str | None = Field(None)
    reference_inputs: list[BachReferenceInput] | None = Field(None)


class BachVideoRequest(BaseModel):
    model_name: str = Field(...)
    input: BachVideoInput = Field(...)


class BachVideoTaskData(BaseModel):
    video_url: str = Field(...)


class BachVideoTask(BaseModel):
    data: BachVideoTaskData = Field(...)
