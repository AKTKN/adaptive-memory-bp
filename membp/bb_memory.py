"""Release clean file-backed pages at coarse boundaries on Linux."""

import mmap


def discard_pages(array, flush=False):
    if flush:
        array.flush()
    mapping = getattr(array, "_mmap", None)
    if (
        mapping is not None
        and hasattr(mapping, "madvise")
        and hasattr(mmap, "MADV_DONTNEED")
    ):
        mapping.madvise(mmap.MADV_DONTNEED)
