<div align="center">

# ComfyUI

**The most powerful and modular AI engine for content creation.**

[![Website](https://img.shields.io/badge/comfy.org-4285F4?style=flat)](https://www.comfy.org/)
[![Discord](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Finvites%2Fcomfyorg%3Fwith_counts%3Dtrue&query=%24.approximate_member_count&logo=discord&logoColor=white&label=Discord&color=green&suffix=%20total)](https://discord.com/invite/comfyorg)
[![Twitter](https://img.shields.io/twitter/follow/ComfyUI)](https://x.com/ComfyUI)
<br>
[![Release](https://img.shields.io/github/v/release/Comfy-Org/ComfyUI?style=flat&sort=semver)](https://docs.comfy.org/changelog)
[![Downloads](https://img.shields.io/github/downloads/Comfy-Org/ComfyUI/total?style=flat)](https://github.com/Comfy-Org/ComfyUI/releases)

<img width="1024" height="720" alt="ComfyDefaultWorkflow" src="https://github.com/user-attachments/assets/59232d56-277e-4144-9a77-9fc972925874" />

</div>

ComfyUI is the AI creation engine for visual professionals who demand control over every model, every parameter, and every output. Its powerful and modular node graph interface empowers creatives to generate images, videos, 3D models, audio, and more...

- ComfyUI natively supports the latest open-source state of the art models.
- It is by far the most optimized inference engine for diffusion models in the world with a focus on local consumer hardware.
- Can run even the biggest open source models on as low as 4GB vram + 8GB ram relatively quickly (saturating your GPU compute) using our state of the art asynchronous weight streaming technology.
- [Partner nodes](https://docs.comfy.org/tutorials/partner-nodes/overview#partner-nodes) provide access to the best closed source models such as Nano Banana, Seedance, Hunyuan3D, etc.
- It is available on Windows, Linux, and macOS, locally with our [desktop application](https://www.comfy.org/download), our [portable install](docs/installation.md#windows-portable) or on our [cloud](https://www.comfy.org/cloud).
- The most sophisticated workflows can be exposed through a simple UI thanks to App Mode.
- It integrates seamlessly into production pipelines with our API endpoints.

## Features

- A visual node graph for building and reusing image, video, audio, 3D, and text workflows without code.
- Broad native model support. This is a representative list; browse the [workflow library](https://comfy.org/workflows/) for maintained, ready-to-run templates.
  - [Image generation](https://comfy.org/workflows/tag/text-to-image/) — Stable Diffusion 1.5, SDXL, SD3.5, Flux.1, Flux.2, Qwen Image, Qwen Image 2.1, Z-Image, Hunyuan Image 2.1, HiDream, Lumina Image 2.0, Chroma, Anima, LongCat Image, Ideogram 4 and 4.6, Krea 2, MageFlow, Microsoft Lens, PixelDiT, Kandinsky 5, Ernie Image, MOSS-Image, Ming-Image, SenseNova U1.5 and U1.6, MiniMax H3 Image.
  - [Image editing](https://comfy.org/workflows/tag/image-edit/) — Flux Kontext, Flux.2 Klein, Flux 3 Image Klein, Qwen Image Edit, Qwen Image 2.1, HiDream E1.1 and O1, OmniGen2, Boogu, JoyImage Edit, MageFlow Edit, LongCat Image Edit, Fibo 2.0, MOSS-Image Edit, Ming-Image, SenseNova U1.5 and U1.6, Ideogram 4.6, MiniMax H3 Image.
  - [Video generation](https://comfy.org/workflows/tag/video-generation/): Wan 2.1 and 2.2, LTX-Video 2 and 2.3, HunyuanVideo 1.5, Kandinsky 5 Video, CogVideoX, Cosmos Predict2, Bernini-R, SCAIL 2, and PAN2.
  - [Audio and video generation](https://comfy.org/workflows/): MiniMax H3 and LTX-AV.
  - [Audio generation](https://comfy.org/workflows/tag/text-to-audio/) — ACE-Step 1.5, ACE Music V1 Flash, Stable Audio 3, MiniMax Music 3, and YuE2.
  - [Upscaling](https://comfy.org/workflows/) — SeedVR2, SUPIR, Kandinsky ImageSR 2.0, RelayVSR, and many others provided by the [spandrel](https://github.com/chaiNNer-org/spandrel#single-image-super-resolution) library.
  - [3D generation and texturing](https://comfy.org/workflows/) — Hunyuan3D 2.1, TripoSplat, TRELLIS.2, Pixal3D, SAM 3D Body, Direct3D-V3 and Direct3D-V3-1.1, SDForcer, UltraTex, SUPRA-Tex, [Comfy Tatami](https://comfy.org/comfy-tatami/).
  - [Computer vision](https://comfy.org/workflows/) — Depth Anything 3, MoGe-1, MoGe-2, MoGe-3, Marigold V2, SAM 3 and 3.1, RT-DETRv4, WeVisOne-VL, BiRefNet, and BiRefNet-v2.
  - [Text generation](https://comfy.org/workflows/tag/text-generation/) — Gemma 3 and 4, Qwen3 (including Qwen3-1.7B), Qwen3.5, Qwen3.8, Qwen3-VL (including Qwen3-VL-2B) and Muse-Glimmer-1.5-30B. Multimodal models can also accept image, video, or audio inputs.
- Efficient local execution with asynchronous queueing, partial graph re-execution, smart VRAM and RAM management, model offloading, and support for quantized models.
- Reusable subgraphs, workflow templates, [App Mode](https://docs.comfy.org/interface/app-mode), and a [local API](https://docs.comfy.org/development/comfyui-server/api-examples) for integrating workflows into applications.
- Load complete checkpoints or separate diffusion models, VAEs, text encoders, LoRAs, ControlNets, adapters, and upscalers from supported model formats.
- Built-in tools for inpainting, outpainting, reference conditioning, masks and compositing, model merging, upscaling, frame interpolation, segmentation, depth estimation, and media processing.
- Save and load workflows as JSON. You can also drag any image, video, audio, or 3D file made with ComfyUI onto the canvas to get back the full workflow that made it, seeds included.
- Runs fully offline: core does not download anything unless you request it. Use `--offline` to disable the optional paid [Comfy API nodes](https://docs.comfy.org/tutorials/api-nodes/overview) and force all built-in functionality to stay offline, or `--disable-partner-nodes` to only disable the API nodes.
- Extend ComfyUI with custom nodes, installed and updated through [ComfyUI-Manager](docs/installation.md#comfyui-manager).
- Configure additional model locations with [`extra_model_paths.yaml`](extra_model_paths.yaml.example).
- Support for saving and loading high bit depth images and videos: 16 bit PNG images, 32 bit EXR, 10 bit AVIF are supported and more, including HDR.

## Products

| Product | Who it's for |
| --- | --- |
| [Comfy Desktop](https://www.comfy.org/download) | Anyone who wants ComfyUI running locally from a normal installer, on Windows or macOS. The easiest way to start. |
| [Developer Platform](https://www.comfy.org/platform) | Developers who want to take Comfy to production. Deploy a workflow as an API endpoint that scales, or call thousands of models through one API. |
| [Comfy Cloud](https://www.comfy.org/cloud) | Running Comfy without local hardware. Good for experimentation and lightweight workflows. |
| [Comfy Agent](https://www.comfy.org/agent) | Describing what you want inside ComfyUI and having it plan, build and run the workflow, editing the canvas alongside you. |
| [Comfy MCP](https://www.comfy.org/mcp) | Driving ComfyUI from an MCP client, local or cloud: generate media, search models, nodes and templates, and run real workflows. |
| [Comfy CLI](https://www.comfy.org/cli) | Driving the whole engine from a terminal. Built for CI jobs, scripting, and piping outputs somewhere else. |
| [Comfy Enterprise](https://www.comfy.org/enterprise) | Organizations standardizing ComfyUI across teams: one approved reproducible build everywhere, dedicated GPU capacity and SLAs, commercial licensing and security review. |

## Installing

### [Comfy Desktop](https://www.comfy.org/download) is the recommended way to install ComfyUI

It is the easiest and best way to get started, on Windows and macOS.

Other paths:

- **[Windows Portable](docs/installation.md#windows-portable)** for a self-contained build you can unzip and run.
- **[Comfy Cloud](https://www.comfy.org/cloud)** if you would rather not run it locally at all.
- **[comfy-cli](https://www.comfy.org/cli)** if you prefer a CLI: `pip install comfy-cli && comfy install`.
- **[Developer Platform](https://www.comfy.org/platform)** if you are deploying a workflow as a production API endpoint rather than running the app yourself.
- **Manual install**, below, when you need control over your Python and Torch versions.

### Manual install

First you need a python environment with a working pytorch, you can find instructions for that in the [docs/installation.md](docs/installation.md).

```bash
git clone https://github.com/Comfy-Org/ComfyUI.git
cd ComfyUI
pip install -r requirements.txt
python main.py
```

ComfyUI's minimum Python version is 3.10. Python 3.12 to 3.14 are recommended. Python 3.15 works but there may be dependency and custom nodes issues. torch 2.7 is minimally supported and cu130 or above is required on Nvidia 20 series and above; if your pytorch is more than 6 months old, please update it.

Put your checkpoints in `models/checkpoints` and your VAE in `models/vae`.

**[docs/installation.md](docs/installation.md) has the full detail:** PyTorch commands
for NVIDIA, AMD ROCm on Linux and Windows, Intel Arc, Apple Silicon, Huawei Ascend NPU,
Cambricon MLU and Iluvatar Corex, plus ComfyUI-Manager setup, portable builds, previews
and TLS.

## Troubleshooting

Here are the most common things you can do to fix ComfyUI performance and other issues:

* Nvidia: Make sure you are on pytorch cu130 or higher.
* Remove all GGUF related nodes and models and delete them completely from your system. Use ComfyUI native formats like convrot int8 or w6a8 instead, they will be more than 2x faster.
* Try the --disable-all-custom-nodes to disable all your custom nodes. Temporarily renaming the custom_nodes directory also works.
* Remove all command line flags from ComfyUI. All of the command line flags that people claim improve performance do the opposite.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to ask questions, report issues, open pull
requests, and how releases are cut across core, Desktop and the frontend.

## Community

Ask questions in [#help or #feedback on Discord](https://comfy.org/discord).

_psst, we're hiring:_ [comfy.org/careers](https://www.comfy.org/careers)

## References

| Resource | Link |
| --- | --- |
| Documentation | https://docs.comfy.org |
| Installing (this repo) | [docs/installation.md](docs/installation.md) |
| Keyboard shortcuts | https://docs.comfy.org/interface/shortcuts |
| Launch / startup flags | https://docs.comfy.org/development/comfyui-server/startup-flags |
| Changelog | https://docs.comfy.org/changelog |
| Workflow templates | https://comfy.org/workflows |
| Older example workflows | https://comfyanonymous.github.io/ComfyUI_examples/ |
| Built-in node reference | https://docs.comfy.org/built-in-nodes/overview |
| Writing custom nodes | https://docs.comfy.org/custom-nodes/overview |
| Prompt syntax: weighting, `{wildcards}`, `embedding:`, `//` comments | https://docs.comfy.org/built-in-nodes/ClipTextEncode |
| Recovering a workflow from generated media | https://docs.comfy.org/development/api-development/workflow-metadata |
| Troubleshooting | https://docs.comfy.org/troubleshooting/overview |
| Which GPU should I buy? | https://github.com/Comfy-Org/ComfyUI/wiki/Which-GPU-should-I-buy-for-ComfyUI |
| Blog | https://blog.comfy.org |
| Discord | https://comfy.org/discord |
| Frontend repository | https://github.com/Comfy-Org/ComfyUI_frontend |
