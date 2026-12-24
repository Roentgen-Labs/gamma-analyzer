"""Keeps a file from getting lost in Streamlit's uploader."""

from __future__ import annotations

from functools import wraps
from typing import Any


def keep_upload_answers() -> None:
    """Make Streamlit keep its answers to upload requests when a new run of the app starts.

    For every file the page first asks where to send it. Streamlit (1.51 to 1.68 at least) empties the queue of outgoing
    messages when a run starts. An answer that waits there at that moment, a matter of milliseconds, is dropped: the file
    is never sent and never listed, and there is no message about it.
    """
    try:
        from streamlit.runtime.forward_msg_queue import ForwardMsgQueue
    except ImportError:  # moved in a later version: Streamlit then works as it comes
        return
    clear = ForwardMsgQueue.clear
    if getattr(clear, "keeps_upload_answers", False):
        return

    @wraps(clear)
    def clear_but_keep_answers(self: Any, *args: Any, **kwargs: Any) -> Any:
        starting = kwargs.get("retain_lifecycle_msgs", args[0] if args else False)  # False: the messages were sent
        queue = getattr(self, "_queue", None)
        answers = ([m for m in queue if m.WhichOneof("type") == "file_urls_response"]
                   if starting and isinstance(queue, list) else [])
        result = clear(self, *args, **kwargs)
        if answers and isinstance(self._queue, list):
            self._queue[:0] = [m for m in answers if m not in self._queue]
        return result

    clear_but_keep_answers.keeps_upload_answers = True  # type: ignore[attr-defined]
    ForwardMsgQueue.clear = clear_but_keep_answers  # type: ignore[method-assign]
