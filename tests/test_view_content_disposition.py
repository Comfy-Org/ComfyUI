from email.message import Message
from pathlib import Path


def test_view_preview_disposition_is_parseable():
    source = Path(__file__).parents[1].joinpath("server.py").read_text()
    assert 'Content-Disposition": f"filename=' not in source
    assert source.count('Content-Disposition": f"inline; filename=') == 3

    message = Message()
    message["Content-Disposition"] = 'inline; filename="preview.png"'
    assert message.get_content_disposition() == "inline"
    assert message.get_filename() == "preview.png"
