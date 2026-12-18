"""What every preview generator shares: the source size it refuses, and how it says so."""

# A decode costs ~30 MB per MP, and running out of memory can't be caught.
PREVIEW_MAX_SOURCE_PIXELS = 17_000_000


class PreviewSkipped(Exception):
    """A preview Core declines to make; the argument is the event's reason."""
