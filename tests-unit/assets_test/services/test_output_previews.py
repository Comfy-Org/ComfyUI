"""An output registers already linked to the preview its save node named."""

from unittest.mock import patch

from sqlalchemy import event
from sqlalchemy.orm import Session

from app.assets.database.models import Asset, AssetContent
from app.assets.services import ingest
from app.assets.services.ingest import register_executed_output

from .preview_helpers import write_exr, write_preview, write_prores


def test_the_output_row_is_never_committed_without_its_preview(session, mock_create_session, roots):
    ref = write_preview(roots)
    committed: list = []

    def before_commit(s):
        if s.in_nested_transaction():
            return  # a savepoint, not the commit that makes the row visible
        s.flush()
        committed.extend(a.preview_id for a in s.identity_map.values() if isinstance(a, Asset) and a.name == "frame.exr")

    event.listen(Session, "before_commit", before_commit)
    try:
        result = register_executed_output(str(write_exr(roots / "output" / "frame.exr", 8, 8)), "job", ref)
    finally:
        event.remove(Session, "before_commit", before_commit)

    assert committed and None not in committed
    preview = session.get(Asset, result.preview_id)
    assert preview.name == ref["filename"] and preview.mime_type == "image/jpeg"
    assert [t.name for t in preview.tags] == ["preview"]
    assert preview.system_metadata == {"kind": "image", "width": 4, "height": 3}
    assert session.get(AssetContent, preview.content_id).hash == f"blake3:{ref['filename'][:64]}"


def test_a_prores_output_registers_linked_to_its_preview_made_before_the_write_lock(session, mock_create_session, roots):
    source = write_prores(roots / "output" / "clip.mov", 64, 48)
    calls: list[str] = []
    write_session, write_preview = ingest.create_write_session, ingest.write_video_preview

    def transcode(path, interrupt_check=None):
        calls.append("transcode")
        return write_preview(path, interrupt_check)

    def locked():
        calls.append("write_session")
        return write_session()

    with patch.object(ingest, "write_video_preview", transcode), patch.object(ingest, "create_write_session", locked):
        result = register_executed_output(str(source), "job")

    assert calls == ["transcode", "write_session"]
    preview = session.get(Asset, result.preview_id)
    assert preview.name.endswith(".mp4") and preview.mime_type == "video/mp4"
    assert [t.name for t in preview.tags] == ["preview"]
    assert preview.system_metadata == {"kind": "video", "width": 64, "height": 48}


def test_a_video_browsers_play_gets_no_preview(session, mock_create_session, roots):
    import av

    path = roots / "output" / "clip.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=8)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        frame = av.VideoFrame(64, 48, "yuv420p")
        frame.pts = 0
        out.mux(stream.encode(frame))
        out.mux(stream.encode(None))

    with patch.object(ingest, "write_video_preview") as transcode:
        result = register_executed_output(str(path), "job")

    assert not transcode.called and result.preview_id is None


def test_an_unchanged_video_reuses_its_preview(session, mock_create_session, roots):
    source = write_prores(roots / "input" / "clip.mov", 64, 48)
    first = register_executed_output(str(source), "job-1")

    with patch.object(ingest, "write_video_preview") as transcode:
        second = register_executed_output(str(source), "job-2")

    assert not transcode.called
    assert first.preview_id is not None and second.preview_id == first.preview_id


def test_a_changed_video_gets_a_new_preview(session, mock_create_session, roots):
    source = write_prores(roots / "input" / "clip.mov", 64, 48, value=0.25)
    first = register_executed_output(str(source), "job-1")
    write_prores(source, 64, 48, value=0.75)

    second = register_executed_output(str(source), "job-2")

    assert second.preview_id not in (None, first.preview_id)


def test_an_interrupted_preview_still_registers_the_output(session, mock_create_session, roots):
    source = write_prores(roots / "output" / "clip.mov", 64, 48)

    result = register_executed_output(str(source), "job", interrupt_check=lambda: True)

    assert result is not None and result.preview_id is None
    assert list((roots / "previews").iterdir()) == []
