import base64
import json
import os
import re

import tokenizers
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors


# tokenizers 1.0 separates the editable configuration from the compiled tokenizer.
TOKENIZERS_V1 = hasattr(Tokenizer, "compile")


def compile_tokenizer(tokenizer):
    return tokenizer.compile() if TOKENIZERS_V1 else tokenizer


def tokenizer_from_json(data):
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    return compile_tokenizer(Tokenizer.from_str(data))


class FastTokenizer:
    def __init__(self, tokenizer):
        self._builder = tokenizer
        self.tokenizer = compile_tokenizer(tokenizer)
        self.all_special_tokens = []

    @classmethod
    def from_str(cls, tokenizer_json):
        tokenizer = Tokenizer.from_str(tokenizer_json)
        # SDTokenizer handles padding and splitting, including for embedded tokenizers.
        padding = tokenizer.padding
        if TOKENIZERS_V1:
            tokenizer.padding = None
            tokenizer.truncation = None
        else:
            tokenizer.no_padding()
            tokenizer.no_truncation()
        result = cls(tokenizer)
        if padding is not None:
            pad = padding.pad_token if TOKENIZERS_V1 else padding["pad_token"]
            if result.convert_tokens_to_ids(pad) not in result.added_tokens_decoder:
                result.add_tokens([AddedToken(pad, special=True)])
        return result

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids}

    def encode(self, text, add_special_tokens=True, split_special_tokens=False):
        if TOKENIZERS_V1:
            return self.tokenizer.encode(text, add_special_tokens=add_special_tokens, encode_special_tokens=split_special_tokens).ids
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
        return self.tokenizer.added_tokens if TOKENIZERS_V1 else self.tokenizer.get_added_tokens_decoder()

    def add_tokens(self, tokens):
        count = self._builder.add_tokens(tokens)
        self.tokenizer = compile_tokenizer(self._builder)
        return count

    def add_special_tokens(self, tokens):
        extra = tokens["additional_special_tokens"]
        self.all_special_tokens = list(dict.fromkeys(self.all_special_tokens + [str(t) for t in extra]))
        count = self._builder.add_special_tokens(extra)
        self.tokenizer = compile_tokenizer(self._builder)
        return count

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
            return [self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens) for ids in token_ids]
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)


def _wrap_sequence(start_id, end_id):
    return processors.TemplateProcessing(single=[{"ids": [start_id]}, {"seq": "A"}, {"ids": [end_id]}])


class BertTokenizer(FastTokenizer):
    @classmethod
    def from_pretrained(cls, path):
        vocab_file = os.path.join(path, "vocab.txt")
        if not TOKENIZERS_V1:
            return cls(tokenizers.BertWordPieceTokenizer.from_file(vocab_file))
        with open(vocab_file, encoding="utf-8") as f:
            vocab = {word.rstrip(): i for i, word in enumerate(f)}
        tokenizer = Tokenizer(models.WordPiece(vocab, max_input_chars_per_word=100))
        tokenizer.normalizer = normalizers.BertNormalizer()
        # Match the old BertPreTokenizer's Unicode 8 punctuation, including two reclassified characters.
        punctuation = Regex(r"[[:punct:]\u{166D}\u{111C9}[\p{P}&&\p{Age=8.0}]]")
        tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Split(punctuation, behavior="isolated"),
        ])
        tokenizer.decoder = decoders.WordPiece()
        tokenizer.add_special_tokens(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"])
        tokenizer.post_processor = _wrap_sequence(vocab["[CLS]"], vocab["[SEP]"])
        return cls(tokenizer)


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
        if TOKENIZERS_V1:
            tokenizer.piece_normalizer = tokenizers.piece_normalizers.Metaspace(whitespace_match="any_unicode")
            tokenizer.pre_tokenizer = pre_tokenizers.Split("▁", behavior="merged_with_next")
            tokenizer.post_processor = processors.TemplateProcessing(single=[{"seq": "A"}, {"ids": [1]}])
        else:
            tokenizer.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Metaspace()])
            tokenizer.post_processor = processors.TemplateProcessing(single="$A </s>", pair="$A </s> $B </s>", special_tokens=[("</s>", 1)])
        tokenizer.decoder = decoders.Metaspace()
        tokenizer.add_special_tokens([token["content"] for token in data["added_tokens"]])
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


def _byte_level_bpe(vocab, merges, pattern, *, invert=False, **kwargs):
    if TOKENIZERS_V1:
        model = models.BPE(vocab, merges, byte_level=True, continuing_subword_prefix="", **kwargs)
        pattern = Regex(pattern, syntax="oniguruma")
    else:
        model = models.BPE.from_file(vocab, merges, continuing_subword_prefix="", **kwargs)
        pattern = Regex(pattern)
    tokenizer = Tokenizer(model)
    split = pre_tokenizers.Split(pattern, behavior="removed" if invert else "isolated", invert=invert)
    if not TOKENIZERS_V1:
        split = pre_tokenizers.Sequence([split, pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=invert)])
    tokenizer.pre_tokenizer = split
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


class Qwen2Tokenizer(FastTokenizer):
    @classmethod
    def from_pretrained(cls, path):
        with open(os.path.join(path, "tokenizer_config.json"), encoding="utf-8") as f:
            config = json.load(f)
        pattern = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        tokenizer = _byte_level_bpe(os.path.join(path, "vocab.json"), os.path.join(path, "merges.txt"), pattern, end_of_word_suffix="")
        tokenizer.normalizer = normalizers.NFC()
        added = config["added_tokens_decoder"]
        tokenizer.add_tokens([AddedToken(**added[i]) for i in sorted(added, key=int)])
        result = cls(tokenizer)
        special_tokens = [config["eos_token"], config["pad_token"], *config["extra_special_tokens"].values()]
        result.all_special_tokens = list(dict.fromkeys(special_tokens + config.get("additional_special_tokens", [])))
        return result


def _clip_lowercase():
    if not TOKENIZERS_V1:
        return normalizers.Lowercase()
    # Preserve Unicode 17 casing. Escape the new Unicode 18 capitals and the escape prefix itself.
    capitals = (0xA7DD, 0xA7E2, 0xAB6C, 0xAB6D, 0x1DF40, 0x1DF48, 0x1DF4A, 0x1DF4D, 0x1DF51,
                *range(0x1DF68, 0x1DF70, 2), *range(0x1DF72, 0x1DF80, 2))
    escapes = [(chr(code), f"\0{i:02}") for i, code in enumerate((0, *capitals))]
    return normalizers.Sequence([
        *[normalizers.Replace(char, escape) for char, escape in escapes],
        normalizers.Lowercase(),
        *[normalizers.Replace(escape, char) for char, escape in reversed(escapes)],
    ])


class CLIPTokenizer(FastTokenizer):
    @classmethod
    def from_pretrained(cls, path):
        start, end = "<|startoftext|>", "<|endoftext|>"
        pattern = r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"
        vocab = os.path.join(path, "vocab.json")
        if TOKENIZERS_V1:
            with open(vocab, encoding="utf-8") as f:
                vocab = json.load(f)
        tokenizer = _byte_level_bpe(vocab, os.path.join(path, "merges.txt"), pattern, invert=True, end_of_word_suffix="</w>", unk_token=end)
        tokenizer.normalizer = normalizers.Sequence([
            normalizers.NFC(), normalizers.Replace(Regex(r"\s+"), " "), _clip_lowercase(),
        ])
        tokenizer.add_special_tokens([AddedToken(t, normalized=True, special=True) for t in (start, end)])
        if TOKENIZERS_V1:
            tokenizer.post_processor = _wrap_sequence(vocab[start], vocab[end])
        else:
            tokenizer.post_processor = processors.RobertaProcessing(
                (end, tokenizer.token_to_id(end)), (start, tokenizer.token_to_id(start)),
                add_prefix_space=False, trim_offsets=False,
            )
        return cls(tokenizer)

    def decode(self, token_ids, skip_special_tokens=False):
        text = super().decode(token_ids, skip_special_tokens)
        if isinstance(text, list):
            return [s.replace("</w>", " ").strip() for s in text]
        return text.replace("</w>", " ").strip()
