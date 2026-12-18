from pathlib import Path

import pytest

from comfy.text_encoders import tokenizer


ENCODERS = Path(tokenizer.__file__).parent


def test_special_ids_follow_the_vocabulary(tmp_path):
    (tmp_path / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhi\n", encoding="utf-8")
    bert = tokenizer.BertTokenizer.from_pretrained(tmp_path)
    assert bert("hi")["input_ids"] == [2, 5, 3]

    (tmp_path / "vocab.json").write_text('{"a</w>": 0, "<|startoftext|>": 1, "<|endoftext|>": 2}', encoding="utf-8")
    (tmp_path / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    clip = tokenizer.CLIPTokenizer.from_pretrained(tmp_path)
    assert clip("a")["input_ids"] == [1, 0, 2]


def test_hydit_bert_tokenizer():
    bert = tokenizer.BertTokenizer.from_pretrained(ENCODERS / "hydit_clip_tokenizer")
    assert bert("")["input_ids"] == [101, 102]
    assert bert("a" * 101)["input_ids"] == [101, 100, 102]
    assert bert("a\u061d a\u166d a\U000111c9b")["input_ids"] == [101, 100, 143, 100, 143, 100, 144, 102]
    ids = bert("CAFÉ\t世界 [MASK] 😺!?")["input_ids"]
    assert ids == [101, 8377, 686, 4518, 103, 100, 106, 136, 102]
    assert bert.decode(ids) == "[CLS] cafe 世 界 [MASK] [UNK]!? [SEP]"
    assert bert.decode(ids, skip_special_tokens=True) == "cafe 世 界!?"


def test_byt5_bytes_and_sentinels():
    byt5 = tokenizer.ByT5Tokenizer.from_pretrained(ENCODERS / "byt5_tokenizer")
    assert byt5("")["input_ids"] == [1]
    ids = byt5("é <pad><unk><extra_id_0>猫<extra_id_124></s>")["input_ids"]
    assert ids == [198, 172, 35, 0, 2, 259, 234, 143, 174, 383, 1]
    assert byt5.decode(ids) == "é <pad><unk><extra_id_0>猫<extra_id_124></s>"
    assert byt5.decode(ids, skip_special_tokens=True) == "é <extra_id_0>猫<extra_id_124>"


def test_t5_whitespace_around_sentinels():
    t5 = tokenizer.T5TokenizerFast.from_pretrained(ENCODERS / "t5_tokenizer")
    assert t5("")["input_ids"] == [1]
    ids = t5("café  dog <extra_id_0>cat !</s>")["input_ids"]
    assert ids == [11949, 1782, 32099, 1712, 3, 55, 1, 1]
    assert t5.decode(ids) == "café dog<extra_id_0> cat!</s></s>"
    assert t5.decode(ids, skip_special_tokens=True) == "café dog cat!"
    assert t5.decode(t5("I 'm  sure !")["input_ids"], skip_special_tokens=True) == "I'm sure!"


@pytest.mark.parametrize("name,ids,special_ids", [
    ("qwen25", [151644, 34, 2577, 963, 220, 16, 17, 18, 198, 151667, 151655, 151645],
     [151645, 151643, 151644, *range(151646, 151657)]),
    ("qwen35", [248045, 34, 2492, 933, 220, 16, 17, 18, 198, 248068, 248056, 248046],
     [248046, 248044, 248070, 248071, 248076, 248056, 248057, 248053, 248054, 248045, *range(248047, 248053), 248055]),
])
def test_qwen_tokenizer(name, ids, special_ids):
    qwen = tokenizer.Qwen2Tokenizer.from_pretrained(ENCODERS / (name + "_tokenizer"))
    assert qwen.all_special_ids == special_ids
    assert qwen("")["input_ids"] == []
    text = "<|im_start|>Cafe\u0301 123\n<think><|image_pad|><|im_end|>"
    assert qwen(text)["input_ids"] == ids
    assert qwen.decode(ids, skip_special_tokens=True) == "Café 123\n<think>"
    assert qwen.decode(ids) == "<|im_start|>Café 123\n<think><|image_pad|><|im_end|>"


def test_clip_tokenizer():
    clip = tokenizer.CLIPTokenizer.from_pretrained(ENCODERS.parent / "sd1_tokenizer")
    assert clip("")["input_ids"] == [49406, 49407]
    ids = clip("Cafe\u0301  WE'RE\t123 🦊")["input_ids"]
    assert ids == [49406, 15304, 649, 982, 272, 273, 274, 6040, 488, 49407]
    assert clip.decode(ids, skip_special_tokens=True) == "café we 're 1 2 3 🦊"
    assert clip.decode(ids) == "<|startoftext|>café we 're 1 2 3 🦊 <|endoftext|>"
    assert clip("<|STARTOFTEXT|>Hi<|ENDOFTEXT|>")["input_ids"] == [49406, 49406, 1883, 49407, 49407]
    assert clip("X\u1c89.")["input_ids"] == [49406, 87, 157, 110, 488, 269, 49407]
    assert clip("A\ua7dd.\U0001df40")["input_ids"] == [49406, 320, 166, 253, 251, 13, 6874, 121, 478, 49407]
    assert clip("\x0001\ua7dd")["input_ids"] == [49406, 444, 271, 272, 166, 253, 507, 49407]
