"""Compact, public pixel record. Error correction is not authentication."""

import unicodedata
from datetime import datetime, timezone
from functools import lru_cache
from struct import Struct
from uuid import UUID, uuid4
from zlib import crc32

try:
    from reedsolo import ReedSolomonError, RSCodec
except ImportError as exc:
    raise RuntimeError("Image provenance requires reedsolo. Install the updated ComfyUI requirements.") from exc

_FIELDS = ("provider", "system", "version", "model_id")
_KEYS = {*_FIELDS, "action", "assistive", "uid", "timestamp"}
_TIME = "%Y-%m-%dT%H:%M:%SZ"
_HEADER = Struct(">3sBI16s4B")
_MAGIC = b"BP1"
_DATA_SIZE = 144
_ECC = RSCodec(40)


def validate(record: dict) -> None:
    if not isinstance(record, dict) or set(record) != _KEYS:
        raise ValueError("Expected an exact Blood Provenance v1 field set")
    for field in _FIELDS:
        text = record[field]
        if (
            not isinstance(text, str)
            or not text
            or text != text.strip()
            or not text.isprintable()
            or unicodedata.normalize("NFC", text) != text
        ):
            raise ValueError(f"{field} must be nonempty, printable, trimmed NFC text")
        if "\\" in text or "@" in text or ("/" in text and field != "model_id"):
            raise ValueError(f"Use a public {field} label, without paths or email addresses")
        if text.startswith(("/", ".")) or ".." in text or "://" in text:
            raise ValueError(f"Invalid public label for {field}")
    model = record["model_id"]
    if ":" in model or model.count("/") > 1 or model.endswith("/") or "/." in model:
        raise ValueError("Use a public model name or owner/model ID")
    if sum(len(record[k].encode()) for k in _FIELDS) > 111:
        raise ValueError("Combined provider, system, version and model_id exceed 111 UTF-8 bytes")
    if type(record["assistive"]) is not bool or record["action"] not in ("created", "altered"):
        raise ValueError("Expected a boolean assistive flag and a created or altered action")
    if not isinstance(record["uid"], str) or not isinstance(record["timestamp"], str):
        raise ValueError("Invalid uid or timestamp")
    identity = UUID(record["uid"])
    if identity.version != 4 or str(identity) != record["uid"]:
        raise ValueError("Expected a canonical content UUIDv4")
    time = datetime.strptime(record["timestamp"], _TIME).replace(tzinfo=timezone.utc)
    if time.strftime(_TIME) != record["timestamp"] or not 0 <= time.timestamp() <= 0xFFFFFFFF:
        raise ValueError("Expected UTC seconds in the unsigned 32-bit Unix time range")


def new_record(
    provider: str, system: str, version: str, model_id: str, action: str, assistive: bool = False
) -> dict:
    record = dict(
        provider=provider,
        system=system,
        version=version,
        model_id=model_id,
        action=action,
        assistive=assistive,
        uid=str(uuid4()),
        timestamp=datetime.now(timezone.utc).strftime(_TIME),
    )
    validate(record)
    return record


def encode(record: dict) -> bytes:
    validate(record)
    fields = [record[k].encode() for k in _FIELDS]
    flags = int(record["action"] == "altered") | (record["assistive"] << 1)
    timestamp = int(datetime.fromisoformat(record["timestamp"].replace("Z", "+00:00")).timestamp())
    header = _HEADER.pack(_MAGIC, flags, timestamp, UUID(record["uid"]).bytes, *map(len, fields))
    block = (header + b"".join(fields)).ljust(_DATA_SIZE - 4, b"\0")
    return bytes(_ECC.encode(block + crc32(block).to_bytes(4, "big")))


def decode(packet: bytes, *, erasures: list[int] | None = None) -> dict | None:
    if len(packet) != 184:
        return None
    try:
        data = bytes(_ECC.decode(packet, erase_pos=erasures)[0])
        if crc32(data[:-4]) != int.from_bytes(data[-4:], "big"):
            return None
        magic, flags, seconds, uid, *lengths = _HEADER.unpack_from(data)
        if magic != _MAGIC or flags > 3 or sum(lengths) > 111:
            return None
        record = dict(
            action="altered" if flags & 1 else "created",
            assistive=bool(flags & 2),
            uid=str(UUID(bytes=uid)),
            timestamp=datetime.fromtimestamp(seconds, timezone.utc).strftime(_TIME),
        )
        at = _HEADER.size
        for key, length in zip(_FIELDS, lengths):
            record[key] = data[at : at + length].decode("utf-8")
            at += length
        if any(data[at:-4]):
            return None
        validate(record)
        return record
    except (ReedSolomonError, ValueError, IndexError, ZeroDivisionError):
        return None


@lru_cache(maxsize=1)
def _parity_columns():
    # The existing systematic Reed-Solomon code is linear over bits. A column
    # is the change in its 40 parity bytes when one packet bit is flipped.
    data = [int.from_bytes(_ECC.encode((1 << i).to_bytes(_DATA_SIZE, "big"))[_DATA_SIZE:], "big")
            for i in reversed(range(_DATA_SIZE * 8))]
    return tuple(data + [1 << i for i in reversed(range(320))])


def decode_soft(packet: bytes, weakest: list[int]) -> dict | None:
    """Correct scattered bit losses using existing parity, without guessing fields."""
    if len(packet) != 184 or len(weakest) != 288:
        return None
    columns = _parity_columns()
    basis = {}

    def reduce_column(value, mask):
        remainder = 0
        while value:
            index = value.bit_length() - 1
            if index in basis:
                vector, flips = basis[index]
                value ^= vector
                mask ^= flips
            else:
                remainder |= 1 << index
                value ^= 1 << index
        return remainder, mask

    # Reserve 32 parity constraints for up to two additional bit errors.
    # Reject dependent erasures and ambiguous solutions.
    for pos in weakest:
        vector, flips = reduce_column(columns[pos], 1 << (1471 - pos))
        if not vector:
            return None
        basis[vector.bit_length() - 1] = vector, flips

    expected = _ECC.encode(packet[:_DATA_SIZE])[_DATA_SIZE:]
    syndrome = int.from_bytes(expected, "big") ^ int.from_bytes(packet[_DATA_SIZE:], "big")
    target, correction = reduce_column(syndrome, 0)
    if target:
        seen = {0: 0}
        extra = None
        erased = set(weakest)
        for pos, column in enumerate(columns):
            if pos in erased:
                continue
            key, mask = reduce_column(column, 1 << (1471 - pos))
            if key in seen:
                return None
            if key ^ target in seen:
                if extra is not None:
                    return None
                extra = mask ^ seen[key ^ target]
            seen[key] = mask
        if extra is None:
            return None
        correction ^= extra

    corrected = (int.from_bytes(packet, "big") ^ correction).to_bytes(len(packet), "big")
    return decode(corrected)
