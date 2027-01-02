import mimetypes

from utils import mime_types


def test_mime_initialization_recognizes_jxl_without_a_system_mapping(monkeypatch):
    # Use Python's built-in MIME table without reading any host mime.types files.
    database = mimetypes.MimeTypes()
    database.types_map[True].pop(".jxl", None)
    monkeypatch.setattr(mime_types, "_initialized", False)
    monkeypatch.setattr(mimetypes, "init", lambda: None)
    monkeypatch.setattr(mimetypes, "add_type", database.add_type)
    monkeypatch.setattr(mimetypes, "guess_type", database.guess_type)

    mime_types.init_mime_types()

    assert mimetypes.guess_type("output.jxl") == ("image/jxl", None)
    assert mimetypes.guess_type("output.png") == ("image/png", None)
