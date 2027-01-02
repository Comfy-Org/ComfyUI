"""Composition and QwenVL writing instructions for the Civitai dual-mode graph."""

SHEET = "캐릭터 시트 · 얼굴 / 전신 앞 / 전신 뒤"
SHEET_SCENE = "시트 참조 · 다른 장면/행동"
POV = "1인칭 POV · 촬영자 눈높이"
IPHONE = "아이폰 핸드헬드 · 일상 사진"
NONE = "없음 · 원작 방식"
SINGLE = "한 장으로 생성"
SEPARATE = "세 시점 따로 생성"
SINGLE_LAYOUT = (
    "Landscape photographic model sheet. A large beauty headshot of the subject at the LEFT, a small "
    "standing full-length FRONT view in the MIDDLE with the entire head and face visible, and a full-length BACK view at the RIGHT. "
    "Photograph both standing views from the same camera distance and height, crown to soles, knees straight. "
    "Align both shoulder lines and both pairs of shoes. Leave grey wall above both heads and floor below the shoes. Both pairs of shoes and their shadows "
    "are surrounded by floor on all sides. Matching scale and outfit. Middle: squared shoulders and hips, both "
    "knees and toes facing the viewer. Right: head squarely aligned with shoulders, nose pointing straight away "
    "from the lens, only the back of the hair and nape visible, back of the same outfit, heels facing viewer. "
    "Left: head and collarbones at much larger scale. Softly lit continuous grey sweep, no writing or boxes."
)
LAYOUTS = {
    SHEET: ("A studio character reference sheet of the same person and outfit in exactly three adjacent "
            "equal-width photographs. Left: a close frontal portrait from crown to collarbones. Middle: "
            "front clothing view from the base of the neck to both shoes, with the head entirely outside the frame. Only the left view shows a face. Right: full-length rear view including the back "
            "of the head and both shoes. Center each subject horizontally within their own panel with "
            "balanced margins on both sides. Even soft lighting, plain light gray backdrop, no lettering."),
    SHEET_SCENE: ("A single finished photograph of one person in a real location — not a character sheet, "
                  "montage, three-panel layout, or plain grey studio backdrop. One camera view, natural light "
                  "and environment matching the requested action and setting."),
    POV: ("A single photograph from the viewer's literal first-person perspective, through their own eyes. "
          "Frame the scene from where the viewer stands or sits. The viewer is behind the viewpoint. "
          "Include the viewer's own limbs only when the requested action calls for them."),
    IPHONE: ("A single candid handheld iPhone photograph. Natural available light, a smartphone main-camera "
             "perspective, casual off-center framing, realistic detail and a small natural handheld tilt."),
}
# Always appended to photo-mode instructions so an uploaded character sheet is read for identity
# even when the composition preset is 「없음」(phone studio has no separate sheet-loader slot).
SHEET_REFERENCE_CLAUSE = (
    "\nIf the reference is a character sheet, all views show ONE person. "
    "Take facial identity only from the face close-up. Use the body views for build, clothing and accessories. Discard the sheet's layout, "
    "studio backdrop and demonstration poses. Describe that person performing the requested "
    "action in the new setting. If it is a single photograph, retain details compatible with the request."
)


class KreaCompositionPreset:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "preset": ([*LAYOUTS, NONE], {"display_name":"사진 프리셋",
                "tooltip":"없음을 선택하면 자세·배경 요청을 건너뛰고 선택된 instruction만 사용합니다."}),
            "scene_request": ("STRING", {"default":"", "multiline":True, "display_name":"자세·배경 요청",
                "placeholder":"예: 인물이 도서관 창가에 앉아 내 쪽으로 노란 종이컵을 건넨다."}),
            "text_instruction": ("STRING", {"forceInput":True}),
            "photo_instruction": ("STRING", {"forceInput":True}),
        }, "optional": {"sheet_method": ([SINGLE, SEPARATE], {"default": SINGLE, "display_name": "시트 생성 방식"})}}

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("구도", "모드 A 작성 지시", "모드 B 사진 지시")
    FUNCTION = "compose"
    CATEGORY = "Krea2"

    def compose(self, preset, scene_request, text_instruction, photo_instruction, sheet_method=SINGLE):
        if preset == NONE:
            return "", text_instruction, photo_instruction + SHEET_REFERENCE_CLAUSE
        layout = LAYOUTS[preset]
        shared = ("\nTarget photographic composition: " + layout +
                  "\nWrite one concise English image prompt. Preserve the specified actor, target, "
                  "pose, setting and wardrobe. Follow the requested scene over source-image staging or "
                  "style examples. Do not add unrequested people, visible limbs, props or text.")
        if preset == SHEET:
            if sheet_method == SINGLE:
                layout = SINGLE_LAYOUT
            shared = ("\nDescribe the single subject for a studio character reference in English. Preserve the "
                      "specified identity, appearance, hair, clothing, colors and accessories. The renderer "
                      "supplies the camera layout. Write only the character description.")
        elif preset == SHEET_SCENE:
            shared = ("\nRestage the person from the character-sheet reference into the user's requested action and setting. "
                      "Preserve facial identity from the face close-up and body, clothing and accessories from the full-body views. "
                      "Discard the sheet's panel layout, grey studio backdrop and demonstration poses. "
                      "Write one natural English photograph prompt of that same person doing the requested action in the new location. "
                      "Do not describe a reference sheet.")
        if scene_request.strip():
            shared += "\nUser's scene direction (translate faithfully to English): " + scene_request.strip()
        photo = photo_instruction + SHEET_REFERENCE_CLAUSE
        return layout + " ", text_instruction + shared, photo + shared


class KreaSheetPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"text": ("STRING", {"forceInput": True}), "layout": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "format"
    CATEGORY = "Krea2"

    def format(self, text, layout):
        from character_sheet_framing import STANDING_POSE
        if layout.strip() == SINGLE_LAYOUT:
            text = SINGLE_LAYOUT + " " + STANDING_POSE + "Subject description: " + text
        elif layout.strip() == LAYOUTS[SHEET]:
            text = ("One single full-length studio photograph, one standing person seen directly from the front. "
                    "Leave a clear margin above the head and below both shoes. Plain pale grey background. "
                    + STANDING_POSE + "Character and clothing description: " + text +
                    " For this exposure render only the straight-on full body, head to toe, centered. "
                    "One camera view, one figure, no montage, no portrait inset.")
        return (text,)


class KreaSheetDecode:
    @classmethod
    def INPUT_TYPES(cls):
        import nodes
        inputs=nodes.VAEDecode.INPUT_TYPES()
        inputs["required"]["layout"]=("STRING",{"forceInput":True})
        return inputs

    RETURN_TYPES=("IMAGE",)
    FUNCTION="decode"
    CATEGORY="Krea2"

    def decode(self,vae,samples,layout):
        import nodes
        from character_sheet_framing import frame_sheet
        image,=nodes.VAEDecode().decode(vae,samples)
        if layout.strip() in (SINGLE_LAYOUT,LAYOUTS[SHEET]):
            image=frame_sheet(image,hide_front_face=layout.strip()==LAYOUTS[SHEET])
        return (image,)


class KreaSheetTextEncode:
    @classmethod
    def INPUT_TYPES(cls):
        import nodes
        inputs = nodes.CLIPTextEncode.INPUT_TYPES()
        inputs["required"]["layout"] = ("STRING", {"forceInput": True})
        return inputs

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "encode"
    CATEGORY = "Krea2"

    def encode(self, clip, text, layout):
        import nodes
        text, = KreaSheetPrompt().format(text, layout)
        return nodes.CLIPTextEncode().encode(clip, text)


class KreaSheetKSampler:
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "Krea2"

    @classmethod
    def INPUT_TYPES(cls):
        import nodes
        inputs = nodes.KSampler.INPUT_TYPES()
        inputs["required"].update({
            "layout": ("STRING", {"forceInput": True}),
            "vae": ("VAE",),
            "sheet_quality": (["20스텝", "20+12스텝"], {"display_name": "캐릭터 시트 생성 품질",
                "tooltip": "사진 프리셋이 캐릭터 시트일 때 적용합니다. 20+12는 1.5배 확대 후 디노이즈 0.15로 보정합니다."}),
        })
        inputs["optional"] = {"clip": ("CLIP",)}
        return inputs

    def sample(self, model, seed, steps, cfg, sampler_name, scheduler, positive, negative,
               latent_image, layout, vae, sheet_quality, denoise=1.0, clip=None):
        import nodes
        sampler = nodes.KSampler()
        if layout.strip() == SINGLE_LAYOUT:
            def draw(source, count, strength):
                return sampler.sample(model, seed, count, 1.0, "euler", "simple", positive, negative, source, strength)
            base = draw(latent_image, 20, 1.0)
            if sheet_quality == "20스텝":
                return base
            image, = nodes.VAEDecode().decode(vae, base[0])
            image, = nodes.ImageScaleBy().upscale(image, "lanczos", 1.5)
            latent, = nodes.VAEEncode().encode(vae, image)
            return draw(latent, 12, 0.15)
        if layout.strip() != LAYOUTS[SHEET]:
            return sampler.sample(model, seed, steps, cfg, sampler_name, scheduler,
                                  positive, negative, latent_image, denoise)
        if clip is None:
            raise ValueError("캐릭터 시트의 세 시점을 그리려면 새로 저장된 Krea 2 워크플로우를 다시 열어 주세요.")
        return self.sheet(model, clip, vae, positive, negative, latent_image, seed, sheet_quality)

    @staticmethod
    def sheet(model, clip, vae, positive, negative, latent_image, seed, quality):
        from character_sheet_framing import STANDING_POSE
        import nodes
        import numpy as np
        import torch
        from PIL import Image, ImageOps

        samples = latent_image["samples"]
        if samples.shape[0] > 1:
            results = [KreaSheetKSampler.sheet(model, clip, vae, positive, negative,
                       {"samples": sample.unsqueeze(0)}, (seed + 3*i) % (2**64), quality)[0]["samples"]
                       for i, sample in enumerate(samples)]
            return ({"samples": torch.cat(results)},)
        h, w = [side * 8 for side in samples.shape[-2:]]
        # A small or very wide output must still have enough working pixels for a whole person.
        unit = max(16, min(32, round(min(w / 3, h * 2 / 3) / 32)))
        body_size = (unit * 32, unit * 48)
        head_side = unit * 48
        detail = quality == "20+12스텝"

        def render(view_model, pos, neg, latent, view_seed):
            sampler = nodes.KSampler()
            def draw(source, steps, denoise):
                result, = sampler.sample(view_model, view_seed, steps, 1.0, "euler", "simple",
                                         pos, neg, source, denoise)
                return nodes.VAEDecode().decode(vae, result)[0][..., :3]
            pixels = draw(latent, 20, 1.0)
            if detail:
                enlarged, = nodes.ImageScaleBy().upscale(pixels, "lanczos", 1.5)
                latent, = nodes.VAEEncode().encode(vae, enlarged)
                return draw(latent, 12, 0.15)
            return pixels

        empty = nodes.EmptyLatentImage().generate(*body_size, 1)[0]
        front = render(model, positive, negative, empty, seed)
        portrait_plan = nodes.NODE_CLASS_MAPPINGS["H3SheetPortraitPlan"]()
        # The full-body shot is centered. Search its upper half to retain small facial landmarks.
        upper = front[:, :front.shape[1] // 2]
        head, _ = portrait_plan.prepare(upper, 0, portrait_plan.PROMPT)
        head["dims"] = (head_side, head_side)
        back = {"refs": [front], "dims": body_size, "restage_person": True,
                "prompt": "Turn the same person completely away from the camera. A single full-length photograph "
                          "taken directly behind them. Show the back of their head, the back of the same outfit "
                          "and the heels of both shoes. Their face is hidden. Center the standing figure from "
                          "head to toe with clear margins on a plain light grey studio backdrop. " + STANDING_POSE}
        def edit(plan, offset):
            encoder = nodes.NODE_CLASS_MAPPINGS["StoryImageConditioning"]()
            patched, pos, neg, latent, _ = encoder.encode(plan, "Krea 2 Turbo", model, clip, vae)
            return render(patched, pos, neg, latent, (seed + offset) % (2**64))

        portrait = edit(head, 1)
        rear = edit(back, 2)
        if detail:
            w, h = w * 3 // 2, h * 3 // 2
        canvas = Image.new("RGB", (w, h), (210, 210, 210))
        for index, image in enumerate((portrait, front, rear)):
            panel = Image.fromarray(image[0].detach().cpu().clamp(0, 1).mul(255).round().byte().numpy())
            left, right = index * w // 3, (index + 1) * w // 3
            panel = ImageOps.contain(panel, (right - left, h), Image.Resampling.LANCZOS)
            canvas.paste(panel, (left + (right - left - panel.width) // 2, (h - panel.height) // 2))
        pixels = torch.from_numpy(np.array(canvas, dtype=np.float32) / 255).unsqueeze(0)
        return nodes.VAEEncode().encode(vae, pixels)


NODE_CLASS_MAPPINGS = {"KreaSheetDecode":KreaSheetDecode, "KreaSheetPrompt": KreaSheetPrompt, "KreaSheetTextEncode": KreaSheetTextEncode, "KreaCompositionPreset": KreaCompositionPreset, "KreaSheetKSampler": KreaSheetKSampler}
NODE_DISPLAY_NAME_MAPPINGS = {"KreaCompositionPreset": "사진 프리셋 · 자세와 배경",
                              "KreaSheetKSampler": "Krea 2 샘플러 · 캐릭터 시트 생성 품질"}
