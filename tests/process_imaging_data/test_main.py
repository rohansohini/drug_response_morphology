'''
Run directly: python3 tests/process_imaging_data/test_main.py
'''
import contextlib
import io
import os
import shutil
import sys
import tempfile
from unittest.mock import patch

ANALYSIS_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'process_imaging_data')
sys.path.insert(0, ANALYSIS_DIR)
import config
import main


@contextlib.contextmanager
def _sandboxed_config(drug_dirs, day0_frames):
    '''
    Point config.DRUG_DIRS / config.DAY0_FRAMES / config.PROCESSED_DATA_DIR /
    config.COMBINED_MASKS_DIR at a throwaway temp dir + fake values for the
    duration of the `with` block, restoring the originals afterwards - so
    these tests never touch real raw data or real processed-data paths.
    '''
    tmp_dir = tempfile.mkdtemp()
    processed_dir = os.path.join(tmp_dir, 'processed')
    masks_dir = os.path.join(tmp_dir, 'masks')
    os.makedirs(processed_dir, exist_ok=True)

    orig_drug_dirs    = config.DRUG_DIRS
    orig_day0_frames  = config.DAY0_FRAMES
    orig_processed    = config.PROCESSED_DATA_DIR
    orig_masks        = config.COMBINED_MASKS_DIR
    try:
        config.DRUG_DIRS          = drug_dirs
        config.DAY0_FRAMES        = day0_frames
        config.PROCESSED_DATA_DIR = processed_dir
        config.COMBINED_MASKS_DIR = masks_dir
        yield processed_dir
    finally:
        config.DRUG_DIRS          = orig_drug_dirs
        config.DAY0_FRAMES        = orig_day0_frames
        config.PROCESSED_DATA_DIR = orig_processed
        config.COMBINED_MASKS_DIR = orig_masks
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_all_succeed_no_exception_and_no_sys_exit():
    drug_dirs   = {'a': '/fake/a', 'b': '/fake/b', 'c': '/fake/c'}
    day0_frames = {'a': 1, 'b': 1, 'c': 1}
    calls = []

    def fake_process_drug(drug, drug_dir, day0_frame):
        calls.append(drug)

    with _sandboxed_config(drug_dirs, day0_frames):
        with patch('main.process_drug', side_effect=fake_process_drug):
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                main.main()  # must NOT raise SystemExit

    assert calls == ['a', 'b', 'c'], "every condition should have been attempted"
    log = captured.getvalue()
    assert "Succeeded (3): ['a', 'b', 'c']" in log
    assert "Failed (0): []" in log
    print("PASS: all conditions succeeding does not raise SystemExit and reports a clean summary")


def test_one_failure_does_not_block_other_conditions_and_exits_nonzero():
    drug_dirs   = {'a': '/fake/a', 'b': '/fake/b', 'c': '/fake/c'}
    day0_frames = {'a': 1, 'b': 1, 'c': 1}
    calls = []

    def fake_process_drug(drug, drug_dir, day0_frame):
        calls.append(drug)
        if drug == 'b':
            raise ValueError("corrupt .mat file for condition b")

    with _sandboxed_config(drug_dirs, day0_frames):
        with patch('main.process_drug', side_effect=fake_process_drug):
            captured = io.StringIO()
            try:
                with contextlib.redirect_stdout(captured):
                    main.main()
            except SystemExit as e:
                assert e.code == 1, f"expected exit code 1 when a condition fails, got {e.code!r}"
            else:
                raise AssertionError("expected main() to sys.exit(1) when a condition failed")

    # THE central behavior this fix exists for: b's failure must not have
    # prevented c (which comes after it in the loop) from being attempted
    assert calls == ['a', 'b', 'c'], (
        f"expected all three conditions to be attempted despite b's failure, got {calls}"
    )
    log = captured.getvalue()
    assert "FAILED: b" in log
    assert "corrupt .mat file for condition b" in log
    assert "Succeeded (2): ['a', 'c']" in log
    assert "FAILED (1):" in log
    assert "b: corrupt .mat file for condition b" in log
    print("PASS: a failing condition is reported loudly, does not stop later conditions from being attempted, and main() exits non-zero")


def test_skipped_already_done_conditions_are_not_counted_as_failures():
    drug_dirs   = {'a': '/fake/a', 'b': '/fake/b', 'c': '/fake/c'}
    day0_frames = {'a': 1, 'b': 1, 'c': 1}
    calls = []

    def fake_process_drug(drug, drug_dir, day0_frame):
        calls.append(drug)

    with _sandboxed_config(drug_dirs, day0_frames) as processed_dir:
        # pre-create 'a's metadata csv so main() treats it as already done
        open(os.path.join(processed_dir, 'a_metadata.csv'), 'w').close()

        with patch('main.process_drug', side_effect=fake_process_drug):
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                main.main()  # everything that runs succeeds -> no SystemExit

    # 'a' was skipped (already done), never actually attempted
    assert calls == ['b', 'c'], f"expected only b, c to be attempted (a already done), got {calls}"
    log = captured.getvalue()
    assert "Skipping a:" in log
    assert "Skipped, already done (1): ['a']" in log
    assert "Succeeded (2): ['b', 'c']" in log
    assert "Failed (0): []" in log
    print("PASS: an already-done (skipped) condition is reported as skipped, not as failed or succeeded")


def test_skip_and_failure_combined_only_genuine_failures_trigger_nonzero_exit():
    drug_dirs   = {'a': '/fake/a', 'b': '/fake/b', 'c': '/fake/c'}
    day0_frames = {'a': 1, 'b': 1, 'c': 1}
    calls = []

    def fake_process_drug(drug, drug_dir, day0_frame):
        calls.append(drug)
        if drug == 'c':
            raise RuntimeError("malformed track table for c")

    with _sandboxed_config(drug_dirs, day0_frames) as processed_dir:
        open(os.path.join(processed_dir, 'a_metadata.csv'), 'w').close()  # a: already done

        with patch('main.process_drug', side_effect=fake_process_drug):
            captured = io.StringIO()
            try:
                with contextlib.redirect_stdout(captured):
                    main.main()
            except SystemExit as e:
                assert e.code == 1
            else:
                raise AssertionError("expected SystemExit(1) since c genuinely failed")

    assert calls == ['b', 'c'], f"expected a to be skipped (not attempted) and b, c attempted, got {calls}"
    log = captured.getvalue()
    assert "Skipped, already done (1): ['a']" in log
    assert "Succeeded (1): ['b']" in log
    assert "FAILED (1):" in log
    assert "c: malformed track table for c" in log
    print("PASS: skipped conditions and genuine failures are both reflected correctly, with only the genuine failure driving the non-zero exit")


if __name__ == '__main__':
    test_all_succeed_no_exception_and_no_sys_exit()
    test_one_failure_does_not_block_other_conditions_and_exits_nonzero()
    test_skipped_already_done_conditions_are_not_counted_as_failures()
    test_skip_and_failure_combined_only_genuine_failures_trigger_nonzero_exit()
    print("\nAll tests passed.")
