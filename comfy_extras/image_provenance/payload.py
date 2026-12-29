"""Compact, public pixel record. Error correction is not authentication."""

import unicodedata
from datetime import datetime, timezone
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
