"""Media album merge logic (no Telegram network)."""

from types import SimpleNamespace

from src.media_groups import (
    album_job_name,
    album_store_key,
    append_album_part,
    pick_reply_message,
    text_from_message_list,
)


def test_album_store_key():
    assert album_store_key(99, "ag-1") == "album:99:ag-1"


def test_album_job_name():
    key = album_store_key(1, "x")
    assert album_job_name(key) == f"flush_{key}"


def test_text_from_message_list_uses_first_caption():
    """Simulate 4-photo album: only last item has channel caption."""
    parts = [
        SimpleNamespace(text=None, caption=None),
        SimpleNamespace(text=None, caption=None),
        SimpleNamespace(text=None, caption=None),
        SimpleNamespace(text=None, caption="Official ministry statement today"),
    ]
    assert text_from_message_list(parts) == "Official ministry statement today"


def test_text_from_message_list_all_empty():
    parts = [SimpleNamespace(text=None, caption=None) for _ in range(4)]
    assert text_from_message_list(parts) is None


def test_pick_reply_message_prefers_caption():
    with_text = SimpleNamespace(text=None, caption="caption here")
    without = SimpleNamespace(text=None, caption=None)
    parts = [without, without, with_text, without]
    assert pick_reply_message(parts) is with_text  # type: ignore[arg-type]


def test_append_album_part_accumulates():
    store: dict = {}
    append_album_part(store, SimpleNamespace(message_id=1))
    append_album_part(store, SimpleNamespace(message_id=2))
    assert len(store["messages"]) == 2