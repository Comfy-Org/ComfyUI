import json

import pytest
import safetensors.torch
import torch
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.sd
from comfy import sd1_clip
from comfy.supported_models_base import ClipTarget
from comfy.text_encoders import longcat_image, moss_image, qwen35, yue2
from comfy_extras.nodes_model_merging import CLIPSave


def tokenizer_json(first="alpha", second="beta", padded=False):
    # Exercise the tokenizer.json format used in existing checkpoints on both library versions.
    vocab = {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, first: 3, second: 4}
    data = {
        "version": "1.0",
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"},
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": {"type": "BertProcessing", "cls": ["[BOS]", 1], "sep": ["[EOS]", 2]},
        "added_tokens": [{"id": i, "content": word, "special": True, "normalized": False,
                          "single_word": False, "lstrip": False, "rstrip": False} for word, i in vocab.items() if i < 3],
    }
    if padded:
        data["padding"] = {"strategy": {"Fixed": 8}, "direction": "Right", "pad_token": "[PAD]", "pad_id": 5, "pad_type_id": 0}
        data["truncation"] = {"max_length": 3, "strategy": "LongestFirst", "direction": "Right", "stride": 0}
    return json.dumps(data, ensure_ascii=False)


def test_yue2_tokenizer_metadata_round_trip(tmp_path):
    data = tokenizer_json("café", "猫")
    target = ClipTarget(yue2.YuE2Tokenizer, yue2.YuE2TEModel)
    target.params["config"] = {"vocab_size": 5, "hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 1,
                               "num_attention_heads": 1, "num_key_value_heads": 1}
    options = {"load_device": torch.device("cpu"), "offload_device": torch.device("cpu"), "dtype": torch.float32}
    clip = comfy.sd.CLIP(target, tokenizer_data={"yue2_tokenizer_json": data}, model_options=options)
    saver = CLIPSave()
    saver.output_dir = str(tmp_path)
    saver.save(clip, "yue2")
    with safetensors.safe_open(next(tmp_path.glob("*.safetensors")), framework="pt") as f:
        assert f.metadata()["yue2_tokenizer_json"] == data
        saved = f.get_tensor("yue2_tokenizer_json")
    assert saved.numpy().tobytes() == data.encode("utf-8")
    loaded = yue2.YuE2Tokenizer(tokenizer_data={"yue2_tokenizer_json": saved})
    assert loaded.tokenize_with_weights("", abc="café 猫")["abc_ids"] == [1, 3, 4, 2]


def test_embedded_tokenizers_are_scoped_and_invalid_json_is_not_ignored():
    metadata = {"clip_l_tokenizer_json": tokenizer_json(), "clip_g_tokenizer_json": tokenizer_json("beta", "alpha")}
    left = sd1_clip.SDTokenizer(tokenizer_path="/nonexistent", tokenizer_data=metadata)
    right = sd1_clip.SDTokenizer(tokenizer_path="/nonexistent", embedding_key="clip_g", tokenizer_data=metadata)
    assert [t[0] for t in left.tokenize_with_weights("alpha beta")[0]][:4] == [1, 3, 4, 2]
    assert [t[0] for t in right.tokenize_with_weights("alpha beta")[0]][:4] == [1, 4, 3, 2]
    assert left.decode([1, 3, 4, 2]) == "alpha beta"
    with pytest.raises(Exception, match="expected"):
        sd1_clip.SDTokenizer(tokenizer_data={"clip_l_tokenizer_json": "not json"})


def test_embedded_tokenizer_leaves_padding_and_chunking_to_sd_tokenizer():
    wrapped = sd1_clip.SDTokenizer(tokenizer_data={"clip_l_tokenizer_json": tokenizer_json(padded=True)}, max_length=8)
    assert wrapped.tokenizer("alpha beta", add_special_tokens=False)["input_ids"] == [3, 4]
    batches = wrapped.tokenize_with_weights("alpha beta " * 4)
    ids = [[t[0] for t in batch] for batch in batches]
    assert ids == [[1, 3, 4, 3, 4, 3, 4, 2], [1, 3, 4, 2, 2, 2, 2, 2]]
    assert wrapped.decode(torch.tensor(ids)) == ["alpha beta alpha beta alpha beta", "alpha beta"]
    assert wrapped.decode([5, 3]) == "alpha"


def test_clip_metadata_survives_load_clone_save_and_reload(tmp_path, monkeypatch):
    config = {"hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2, "num_hidden_layers": 2, "vocab_size": 5}
    options = {"clip_l_model_config": config, "model_config": config, "load_device": torch.device("cpu"), "offload_device": torch.device("cpu"), "initial_device": torch.device("cpu"), "dtype": torch.float32}
    model = sd1_clip.SD1ClipModel(device="cpu", dtype=torch.float32, model_options=options)
    weights = model.clip_l.transformer.state_dict()
    weights = {k: torch.zeros_like(v) for k, v in weights.items()}
    path = tmp_path / "input.safetensors"
    metadata = {"clip_l_tokenizer_json": tokenizer_json(), "prompt": "not tokenizer state"}
    safetensors.torch.save_file(weights, str(path), metadata=metadata)
    clip = comfy.sd.load_clip([str(path)], model_options=options, disable_dynamic=True).clone()
    assert [t[0] for t in clip.tokenize("alpha beta")["l"][0]][:4] == [1, 3, 4, 2]

    # The tokenizer is required model data even when optional prompt metadata is disabled.
    monkeypatch.setattr(args, "disable_metadata", True)
    saver = CLIPSave()
    saver.output_dir = str(tmp_path)
    saver.save(clip, "saved")
    saved = next(tmp_path.glob("saved*.safetensors"))
    with safetensors.safe_open(saved, framework="pt") as f:
        assert f.metadata() == {"clip_l_tokenizer_json": metadata["clip_l_tokenizer_json"]}
    loaded = comfy.sd.load_clip([str(saved)], model_options=options, disable_dynamic=True)
    assert loaded.tokenize("alpha beta") == clip.tokenize("alpha beta")


def test_longcat_tokenizes_raw_prompts_and_quoted_image_edits():
    tokenizer = longcat_image.LongCatImageTokenizer()
    raw = tokenizer.tokenize_with_weights("<|im_start|>cat<|im_end|>")["qwen25_7b"][0]
    assert [t[0] for t in raw[:3]] == [151644, 4616, 151645]

    image = torch.zeros(1, 16, 16, 3)
    edited = tokenizer.tokenize_with_weights('"cat"', images=[image])["qwen25_7b"][0]
    index = next(i for i, t in enumerate(edited) if isinstance(t[0], dict))
    assert edited[index][0]["data"] is image
    assert [t[0] for t in edited[index + 1:index + 7]] == [151653, 1, 66, 64, 83, 1]


def test_qwen_uses_embedded_special_ids_and_reduced_geometry():
    vocab = {"[UNK]": 0, "hello": 1, "<|endoftext|>": 2, "<|im_end|>": 3, "<|image_pad|>": 4, "<|im_start|>": 5}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens([AddedToken(t, special=True) for t in vocab if t.startswith("<|")])
    data = tokenizer.to_str()
    wrapped = qwen35.Qwen35ImageTokenizer(tokenizer_data={"qwen35_2b_tokenizer_json": data})
    assert wrapped.qwen35_2b.tokenize_with_weights("") == [[(2, 1.0)]]
    image = torch.zeros(1, 1, 3)
    tokens = wrapped.tokenize_with_weights("<|im_start|>hello<|image_pad|><|im_end|>", images=[image])["qwen35_2b"][0]
    assert [t[0] for t in tokens[:2]] == [5, 1]
    assert tokens[2][0]["data"] is image
    assert tokens[3][0] == 3

    # Meta construction exercises real model configuration without allocating weights.
    model = qwen35.te(model_type="qwen35_27b", vocab_size=9, tokenizer_json=data)(device="meta", dtype=torch.float32)
    inner = model.qwen35_27b
    assert inner.transformer.model.embed_tokens.weight.shape == (9, 5120)
    assert inner.transformer.model.lm_head.weight.shape == (9, 5120)
    assert inner.special_tokens == {"pad": 2}
    assert inner.transformer.model.config.stop_tokens == [2, 3]

    inner = moss_image.te(vocab_size=9, tokenizer_json=data)(device="meta", dtype=torch.float32).qwen35_9b
    assert inner.transformer.model.embed_tokens.weight.shape == (9, 4096)
    assert inner.special_tokens == {"pad": 2}
    assert inner.transformer.model.config.stop_tokens == [2, 3]


@pytest.mark.parametrize("embedded", [False, True])
def test_qwen_video_frames_survive_tokenization(embedded):
    tokenizer_data = {}
    if embedded:
        vocab = {"[UNK]": 0, "<|endoftext|>": 1, "<|im_end|>": 2, "<|image_pad|>": 3, "<|im_start|>": 4,
                 "<|video_pad|>": 5, "<|vision_start|>": 6, "<|vision_end|>": 7}
        tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tokenizer.add_special_tokens([AddedToken(t, special=True) for t in vocab if t.startswith("<|")])
        tokenizer_data["qwen35_2b_tokenizer_json"] = tokenizer.to_str()
    wrapped = qwen35.Qwen35ImageTokenizer(tokenizer_data=tokenizer_data)
    frames = torch.rand(4, 28, 28, 3)
    tokens = wrapped.tokenize_with_weights("Describe this video", video=frames, fps=2)["qwen35_2b"]
    embeds = [token[0] for batch in tokens for token in batch if isinstance(token[0], dict)]
    assert len(embeds) == 2
    for i, embed in enumerate(embeds):
        assert embed["type"] == "video"
        torch.testing.assert_close(embed["data"], frames[2 * i:2 * i + 2])


@pytest.mark.parametrize("explicit_image", [False, True])
def test_qwen_raw_prompt_keeps_images_and_video(explicit_image):
    tokenizer = qwen35.Qwen35ImageTokenizer()
    images = [torch.zeros(28, 28, 3), torch.ones(28, 28, 3)]
    video = torch.rand(4, 28, 28, 3)
    image_slots = "<|vision_start|><|image_pad|><|vision_end|>" * len(images)
    prompt = "Describe " + (image_slots if explicit_image else "") + "these frames"
    tokens = tokenizer.tokenize_with_weights(prompt, images=images, video=video, fps=2, skip_template=True)["qwen35_2b"][0]
    embeds = [t for t, _ in tokens if isinstance(t, dict)]
    image_embeds = [e["data"] for e in embeds if e["type"] == "image"]
    assert all(actual is expected for actual, expected in zip(image_embeds, images, strict=True))
    torch.testing.assert_close(torch.cat([e["data"] for e in embeds if e["type"] == "video"]), video)
    ids = [t for t, _ in tokens if isinstance(t, int)]
    assert tokenizer.image_token_id not in ids
    assert tokenizer.qwen35_2b.tokenizer.get_vocab()["<|im_start|>"] not in ids


def test_bundled_qwen_tokenizer_stays_unchanged():
    tokenizer = qwen35.Qwen35Tokenizer()
    assert tokenizer.tokenize_with_weights("Hello world") == [[(9419, 1.0), (1814, 1.0)]]
    assert tokenizer.tokenize_with_weights("") == [[(248044, 1.0)]]
    assert tokenizer.decode([9419, 1814]) == "Hello world"
