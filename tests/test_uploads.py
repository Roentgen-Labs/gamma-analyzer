"""No file may get lost in the uploader: Streamlit must keep its answer to an upload request when a new run starts."""

import pytest

pytest.importorskip("streamlit")

from streamlit.proto.ForwardMsg_pb2 import ForwardMsg  # noqa: E402
from streamlit.runtime.forward_msg_queue import ForwardMsgQueue  # noqa: E402

from gamma_analyzer.uploads import keep_upload_answers  # noqa: E402


def answers(messages: list[ForwardMsg]) -> list[str]:
    return [m.file_urls_response.response_id for m in messages if m.WhichOneof("type") == "file_urls_response"]


def test_answers_to_upload_requests_survive_the_start_of_a_run():
    keep_upload_answers()
    keep_upload_answers()  # the app calls it at every run
    queue = ForwardMsgQueue()
    for k in (1, 2):
        old = ForwardMsg()  # something drawn by the run that is replaced
        old.delta.new_element.text.body = f"old {k}"
        old.metadata.delta_path[:] = [0, k]
        queue.enqueue(old)
        answer = ForwardMsg()
        answer.file_urls_response.response_id = f"request {k}"
        queue.enqueue(answer)
    queue.clear(retain_lifecycle_msgs=True)  # what Streamlit does when a run starts
    new = ForwardMsg()
    new.delta.new_element.text.body = "new"
    new.metadata.delta_path[:] = [0, 1]
    queue.enqueue(new)
    sent = queue.flush()
    assert answers(sent) == ["request 1", "request 2"]
    assert [m.delta.new_element.text.body for m in sent if m.WhichOneof("type") == "delta"] == ["new"]
    assert queue.flush() == []  # each answer is sent once
