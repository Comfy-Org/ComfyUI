import json
import os
import re

from tokenizers import BertWordPieceTokenizer


class FastTokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, text):
        return {"input_ids": self.tokenizer.encode(text).ids}

    def get_vocab(self):
        return self.tokenizer.get_vocab()

    def decode(self, token_ids, skip_special_tokens=False):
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
