from pathlib import Path

import pytest

from insight_agent.eval.journal import append_prediction, prediction_rows, run_lock


def test_interrupted_tail_is_preserved_and_completed_rows_survive(tmp_path: Path):
    journal = tmp_path / "predictions.jsonl"
    first = {"case_id": "S01", "variant": "A", "answer": "合成数据"}
    second = {"case_id": "S01", "variant": "B"}
    with journal.open("ab") as stream:
        append_prediction(stream, first)
        stream.write(b'{"case_id":"S01"')

    assert list(prediction_rows(journal, recover_tail=True)) == [first]
    assert journal.with_suffix(".incomplete").read_bytes() == b'{"case_id":"S01"\n'
    with journal.open("ab") as stream:
        append_prediction(stream, second)
    assert list(prediction_rows(journal)) == [first, second]


def test_corrupt_complete_record_is_rejected_without_changes(tmp_path: Path):
    journal = tmp_path / "predictions.jsonl"
    original = b'{}\n{bad}\n'
    journal.write_bytes(original)
    with pytest.raises(ValueError, match="Invalid complete prediction line 2"):
        list(prediction_rows(journal, recover_tail=True))
    assert journal.read_bytes() == original


def test_only_one_writer_can_lock_output(tmp_path: Path):
    with run_lock(tmp_path), pytest.raises(ValueError, match="active benchmark writer"), run_lock(tmp_path):
        pytest.fail("A second writer acquired the same output directory")
    with run_lock(tmp_path):
        assert (tmp_path / ".run.lock").is_file()
