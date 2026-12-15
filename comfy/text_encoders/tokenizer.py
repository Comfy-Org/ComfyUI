import base64
import json
import os
import re

from tokenizers import AddedToken, BertWordPieceTokenizer, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors


class FastTokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.all_special_tokens = []

    @classmethod
    def from_str(cls, tokenizer_json):
        tokenizer = Tokenizer.from_str(tokenizer_json)
        # SDTokenizer handles padding and splitting, including for embedded tokenizers.
        if tokenizer.padding is not None:
            pad = tokenizer.padding["pad_token"]
            if tokenizer.token_to_id(pad) not in tokenizer.get_added_tokens_decoder():
                tokenizer.add_special_tokens([pad])
            tokenizer.no_padding()
        tokenizer.no_truncation()
        return cls(tokenizer)

    def __call__(self, text):
        return {"input_ids": self.tokenizer.encode(text).ids}

    def encode(self, text, add_special_tokens=True, split_special_tokens=False):
        self.tokenizer.encode_special_tokens = split_special_tokens
        try:
            return self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids
        finally:
            self.tokenizer.encode_special_tokens = False

    def __len__(self):
        return self.tokenizer.get_vocab_size()

    def get_vocab(self):
        return self.tokenizer.get_vocab()

    @property
    def added_tokens_decoder(self):
        return self.tokenizer.get_added_tokens_decoder()

    def add_tokens(self, tokens):
        return self.tokenizer.add_tokens(tokens)

    def add_special_tokens(self, tokens):
        extra = tokens["additional_special_tokens"]
        self.all_special_tokens = list(dict.fromkeys(self.all_special_tokens + [str(t) for t in extra]))
        return self.tokenizer.add_special_tokens(extra)

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            return self.tokenizer.token_to_id(tokens)
        return [self.tokenizer.token_to_id(t) for t in tokens]

    @property
    def all_special_ids(self):
        return self.convert_tokens_to_ids(self.all_special_tokens)

    def decode(self, token_ids, skip_special_tokens=False):
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        if token_ids and isinstance(token_ids[0], (list, tuple)):
            return self.tokenizer.decode_batch(token_ids, skip_special_tokens=skip_special_tokens)
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)


class BertTokenizer(FastTokenizer):
    @classmethod
    def from_pretrained(cls, path):
        return cls(BertWordPieceTokenizer.from_file(os.path.join(path, "vocab.txt")))


class ByT5Tokenizer:
    @classmethod
    def from_pretrained(cls, path):
        with open(os.path.join(path, "tokenizer_config.json"), encoding="utf-8") as f:
            return cls(json.load(f)["added_tokens_decoder"])

    def __init__(self, added_tokens):
        self.added_tokens = {int(i): token["content"] for i, token in added_tokens.items()}
        self.token_ids = {token: i for i, token in self.added_tokens.items()}
        self.pattern = re.compile("(" + "|".join(map(re.escape, self.token_ids)) + ")")

    def get_vocab(self):
        return {chr(i): i + 3 for i in range(256)} | self.token_ids

    def __call__(self, text):
        ids = []
        for part in self.pattern.split(text):
            if part in self.token_ids:
                ids.append(self.token_ids[part])
            else:
                ids.extend(b + 3 for b in part.encode("utf-8"))
        if not ids or ids[-1] != 1:
            ids.append(1)
        return {"input_ids": ids}

    def decode(self, token_ids, skip_special_tokens=False):
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        if isinstance(token_ids, int):
            return self.decode([token_ids])
        if token_ids and isinstance(token_ids[0], (list, tuple)):
            return [self.decode(ids, skip_special_tokens) for ids in token_ids]
        data = bytearray()
        for token in token_ids:
            if token in self.added_tokens:
                # ByT5 keeps the extra_id sentinels even when skipping pad, EOS and UNK.
                if not skip_special_tokens or token >= 3:
                    data.extend(self.added_tokens[token].encode("utf-8"))
            else:
                data.append(token - 3)
        return data.decode("utf-8", errors="ignore")


class T5TokenizerFast(FastTokenizer):
    @classmethod
    def from_pretrained(cls, path):
        # Parse scores with Python's JSON decoder to preserve the original Unigram scores.
        with open(os.path.join(path, "tokenizer.json"), encoding="utf-8") as f:
            data = json.load(f)
        tokenizer = Tokenizer(models.Unigram([tuple(v) for v in data["model"]["vocab"]], unk_id=2))
        charsmap = data["normalizer"]["normalizers"][0]["precompiled_charsmap"]
        tokenizer.normalizer = normalizers.Precompiled(base64.b64decode(charsmap))
        tokenizer.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Metaspace()])
        tokenizer.decoder = decoders.Metaspace()
        tokenizer.add_special_tokens([token["content"] for token in data["added_tokens"]])
        tokenizer.post_processor = processors.TemplateProcessing(single="$A </s>", pair="$A </s> $B </s>", special_tokens=[("</s>", 1)])
        return cls(tokenizer)

    def decode(self, token_ids, skip_special_tokens=False):
        text = super().decode(token_ids, skip_special_tokens)
        if isinstance(text, list):
            return text
        for suffix in (".", "?", "!", ","):
            text = text.replace(" " + suffix, suffix)
        text = text.replace(" ' ", "'")
        for suffix in ("n't", "'m", "'s", "'ve", "'re"):
            text = text.replace(" " + suffix, suffix)
        return text


def _byte_level_bpe(path, **kwargs):
    model = models.BPE.from_file(os.path.join(path, "vocab.json"), os.path.join(path, "merges.txt"),
                                 continuing_subword_prefix="", **kwargs)
    tokenizer = Tokenizer(model)
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


class Qwen2Tokenizer(FastTokenizer):
    @classmethod
    def from_pretrained(cls, path):
        with open(os.path.join(path, "tokenizer_config.json"), encoding="utf-8") as f:
            config = json.load(f)
        tokenizer = _byte_level_bpe(path, end_of_word_suffix="")
        tokenizer.normalizer = normalizers.NFC()
        pattern = Regex(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
        tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(pattern, behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
        added = config["added_tokens_decoder"]
        tokenizer.add_tokens([AddedToken(**added[i]) for i in sorted(added, key=int)])
        result = cls(tokenizer)
        result.all_special_tokens = [config["eos_token"], config["pad_token"], *config["extra_special_tokens"].values()]
        return result


class CLIPTokenizer(FastTokenizer):
    @classmethod
    def from_pretrained(cls, path):
        start, end = "<|startoftext|>", "<|endoftext|>"
        tokenizer = _byte_level_bpe(path, end_of_word_suffix="</w>", unk_token=end)
        tokenizer.normalizer = normalizers.Sequence([
            normalizers.NFC(), normalizers.Replace(Regex(r"\s+"), " "), normalizers.Lowercase(),
        ])
        pattern = Regex(r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+")
        tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(pattern, behavior="removed", invert=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False),
        ])
        tokenizer.add_special_tokens([AddedToken(t, normalized=True, special=True) for t in (start, end)])
        tokenizer.post_processor = processors.RobertaProcessing(
            sep=(end, tokenizer.token_to_id(end)), cls=(start, tokenizer.token_to_id(start)),
            add_prefix_space=False, trim_offsets=False,
        )
        return cls(tokenizer)

    def decode(self, token_ids, skip_special_tokens=False):
        text = super().decode(token_ids, skip_special_tokens)
        if isinstance(text, list):
            return [s.replace("</w>", " ").strip() for s in text]
        return text.replace("</w>", " ").strip()
