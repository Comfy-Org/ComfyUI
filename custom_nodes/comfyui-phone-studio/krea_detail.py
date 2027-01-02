"""Build a single Krea detail pass from the selected saved image's generation settings."""
import asyncio
import json
from pathlib import PurePosixPath

from aiohttp import web
from PIL import Image

from .media_library import resolve

DETAIL = ("Preserve the exact composition, viewpoint, faces, poses, clothing, colors, "
          "background and framing in the source photograph. Refine existing fine texture.")


def output_job(server, job_id, name):
    if not job_id:
        return {}, {}, None
    entry = server.prompt_queue.get_history(prompt_id=job_id).get(job_id, {})
    outputs = entry.get("outputs", {})
    for node_id, result in outputs.items():
        for item in result.get("images", []):
            if isinstance(item, dict) and item.get("type") == "output":
                path = PurePosixPath(item.get("subfolder", ""), item["filename"])
                if path.as_posix().replace("\\", "/") == name:
                    return entry["prompt"][2], outputs, node_id
    return {}, {}, None


def is_sampler_output(graph, name, output_id):
    saves = {key: n["inputs"] for key, n in graph.items() if n["class_type"] == "SaveImage"}
    if output_id is None and len(saves) > 1:
        saves = {key: n for key, n in saves.items() if isinstance(n.get("filename_prefix"), str)
                 and name.startswith(n["filename_prefix"].replace("\\", "/") + "_")}
    if output_id is None and len(saves) == 1:
        output_id = next(iter(saves))
    def sourced(wire, seen):
        if not isinstance(wire, list) or len(wire) != 2 or wire[1] != 0:
            return False
        key = str(wire[0])
        if key == "7":
            return True
        if key in seen:
            return False
        item = graph[key]
        inputs, kind = item["inputs"], item["class_type"]
        if kind == "easy anythingIndexSwitch":
            options = [v for k, v in inputs.items() if k.startswith("value")]
            if isinstance(inputs.get("index"), int):
                options = [inputs.get("value" + str(inputs["index"]))]
            return bool(options) and all(sourced(v, seen | {key}) for v in options)
        port = {"VAEDecode":"samples", "KreaSheetDecode":"samples", "KreaVRAMPeakStampEnd":"trigger", "easy cleanGpuUsed":"anything",
                "SeedVR2VideoUpscaler":"image", "ImageScale":"image"}.get(kind)
        return bool(port) and sourced(inputs.get(port), seen | {key})
    return output_id in saves and sourced(saves[output_id]["images"], set())


def build_detail(graph, outputs, name, size):
    # Recognize the studio's saved Krea graph, including files from before sheet presets.
    # Build only the loaders, text conditioning and single sampler required for this image.
    def node(key, *types):
        record = graph[str(key)]
        if record["class_type"] not in types:
            raise ValueError("unsupported workflow")
        return record["inputs"]

    def link(value):
        if not isinstance(value, list) or len(value) != 2 or value[1] != 0:
            raise ValueError("unsupported link")
        return str(value[0])

    def literals(key, kind, fields):
        source = node(key, kind)
        values = {field: source[field] for field in fields}
        if not all(isinstance(v, (str, int, float)) for v in values.values()):
            raise ValueError("linked widget")
        return {"class_type": kind, "inputs": values}

    sampler = node(7, "KSampler", "KreaSheetKSampler")
    if node(2, "CLIPLoader")["type"] != "krea2":
        raise ValueError("not a Krea 2 image")
    enc = node(4, "CLIPTextEncode", "KreaSheetTextEncode")
    neg = node(5, "CLIPTextEncode")
    if enc["clip"] != ["2", 0] or neg["clip"] != ["2", 0] or sampler["negative"] != ["5", 0]:
        raise ValueError("unsupported conditioning path")

    result = {"1": literals(1, "UNETLoader", ["unet_name", "weight_dtype"]),
              "2": literals(2, "CLIPLoader", ["clip_name", "type"]),
              "3": literals(3, "VAELoader", ["vae_name"])}
    if "device" in graph["2"]["inputs"]:
        result["2"] = literals(2, "CLIPLoader", ["clip_name", "type", "device"])

    model = link(sampler["model"])
    if graph[model]["class_type"] == "KreaVRAMPeakStampStart":
        model = link(node(model, "KreaVRAMPeakStampStart")["trigger"])
    current = model
    while current != "1":
        if current in result or not current.isdecimal() or int(current) < 60:
            raise ValueError("unsupported model path")
        loader = literals(current, "LoraLoaderModelOnly", ["lora_name", "strength_model"])
        parent = link(node(current, "LoraLoaderModelOnly")["model"])
        loader["inputs"]["model"] = [parent, 0]
        result[current] = loader
        current = parent

    pos = link(sampler["positive"])
    if graph[pos]["class_type"] == "easy anythingIndexSwitch":
        switch = graph[pos]["inputs"]
        pos = link(switch["value"+str(switch["index"])])
    if pos != "4":
        if pos != "22" or node(pos, "ConditioningKrea2Rebalance")["conditioning"] != ["4", 0]:
            raise ValueError("unsupported rebalance")
        result["22"] = literals(22, "ConditioningKrea2Rebalance", ["multiplier", "per_layer_weights"])
        result["22"]["inputs"]["conditioning"] = ["4", 0]

    preview = outputs.get("65", {}).get("text", [])
    text = enc["text"] if isinstance(enc["text"], str) else ""
    if isinstance(preview, list) and preview and isinstance(preview[0], str):
        text = preview[0]
    writer_link = enc["text"]
    saved_writer = isinstance(writer_link, list) and graph.get(str(writer_link[0]), {}).get("class_type") == "PhoneStudioKreaPromptReuse"
    if "layout" in enc or saved_writer:
        preset = graph.get("64", {}).get("inputs", {})
        if str(preset.get("preset", "")).startswith("캐릭터 시트"):
            if preset.get("sheet_method") == "세 시점 따로 생성":
                # The split renderer's text preview describes only its front panel.
                text = enc["text"] if isinstance(enc["text"], str) else ""
            elif "layout" in enc and text and not preview and preset.get("sheet_method") == "한 장으로 생성":
                import nodes
                layout = nodes.NODE_CLASS_MAPPINGS["KreaCompositionPreset"]().compose(
                    preset["preset"], "", "", "", preset["sheet_method"])[0]
                text, = nodes.NODE_CLASS_MAPPINGS["KreaSheetPrompt"]().format(text, layout)
    fallback = not bool(text.strip())
    seed = sampler["seed"]
    if not isinstance(seed, int) or not isinstance(neg["text"], str):
        raise ValueError("unsupported sampler settings")

    def add(key, kind, **inputs):
        result[key] = {"class_type": kind, "inputs": inputs}

    add("4", "CLIPTextEncode", clip=["2", 0], text=text if not fallback else DETAIL)
    add("5", "CLIPTextEncode", clip=["2", 0], text=neg["text"])
    add("10", "LoadImage", image=name+" [output]")
    pixels = ["10", 0]
    width, height = size
    if width % 16 or height % 16:
        add("11", "ImageScale", image=pixels, upscale_method="lanczos", crop="disabled",
            width=(width+15)//16*16, height=(height+15)//16*16)
        pixels = ["11", 0]
    add("6", "VAEEncode", pixels=pixels, vae=["3", 0])
    add("7", "KSampler", model=[model, 0], positive=[pos, 0], negative=["5", 0], latent_image=["6", 0],
        seed=str(seed), steps=12, cfg=1.0, sampler_name="euler", scheduler="simple", denoise=.15)
    add("8", "VAEDecode", samples=["7", 0], vae=["3", 0])
    preset=graph.get("64",{}).get("inputs",{})
    if str(preset.get("preset","")).startswith("캐릭터 시트"):
        import nodes
        layout=nodes.NODE_CLASS_MAPPINGS["KreaCompositionPreset"]().compose(preset["preset"],"","","",preset.get("sheet_method","한 장으로 생성"))[0]
        add("8","KreaSheetDecode",samples=["7",0],vae=["3",0],layout=layout)
    elif graph.get("8",{}).get("class_type")=="KreaSheetDecode" and isinstance(graph["8"]["inputs"]["layout"],str):
        add("8","KreaSheetDecode",samples=["7",0],vae=["3",0],layout=graph["8"]["inputs"]["layout"])
    image = ["8", 0]
    if pixels[0] == "11":
        add("12", "ImageScale", image=image, upscale_method="lanczos", crop="disabled", width=width, height=height)
        image = ["12", 0]
    add("9", "SaveImage", images=image, filename_prefix="Krea2/Detail12/"+PurePosixPath(name).stem[:80])
    return result, fallback


def register_detail(routes, server):
    @routes.get("/mobile/krea-detail")
    async def detail(request):
        name = request.query.get("name", "")
        path = resolve("output", name)
        def inspect():
            graph, outputs, output_id = output_job(server, request.query.get("job", ""), name)
            with Image.open(path) as image:
                if not graph:
                    graph = json.loads(image.info.get("prompt", "{}"))
                if not is_sampler_output(graph, name, output_id):
                    return {"available": False}
                prompt, fallback = build_detail(graph, outputs, name, image.size)
                return {"available": True, "fallback": fallback, "prompt": prompt}
        try:
            data = await asyncio.to_thread(inspect)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, OSError):
            data = {"available": False}
        return web.json_response(data, headers={"Cache-Control":"no-store"})
