'''
Run directly: python3 tests/shared/test_repeat_mode.py
'''
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from shared.repeat_mode import is_repeat_run, repeat_drug, repeat_output_dir


def _clear_env():
    os.environ.pop('REPEAT_RUN', None)


def test_off_by_default():
    _clear_env()
    assert not is_repeat_run()
    assert repeat_drug('vem_1uM') == 'vem_1uM'
    assert repeat_output_dir('output') == 'output'
    print("PASS: repeat mode is off by default - names/paths pass through unchanged")


def test_on_when_env_var_set():
    os.environ['REPEAT_RUN'] = '1'
    try:
        assert is_repeat_run()
        assert repeat_drug('vem_1uM') == 'vem_1uM_repeat'
        assert repeat_output_dir('output') == 'output_repeat'
    finally:
        _clear_env()
    print("PASS: REPEAT_RUN=1 turns repeat mode on and suffixes both drug names and output dirs")


def test_off_for_any_other_value():
    # only the exact string '1' turns it on - '0', 'true', 'yes', etc.
    # must NOT silently enable it (a stray truthy-looking value shouldn't
    # accidentally redirect a real run's output)
    for value in ['0', 'true', 'True', 'yes', '']:
        os.environ['REPEAT_RUN'] = value
        try:
            assert not is_repeat_run(), f"REPEAT_RUN={value!r} unexpectedly turned repeat mode on"
        finally:
            _clear_env()
    print("PASS: only REPEAT_RUN=1 exactly turns repeat mode on, no other value does")


def test_repeat_drug_and_output_dir_are_independent_toggles_of_the_same_switch():
    # both helpers must stay in sync with each other (same REPEAT_RUN
    # check) - a config.py that calls one but forgets the other would
    # silently collide repeat output with the original's
    os.environ['REPEAT_RUN'] = '1'
    try:
        assert repeat_drug('naive').endswith('_repeat')
        assert repeat_output_dir('output').endswith('_repeat')
    finally:
        _clear_env()
    print("PASS: repeat_drug and repeat_output_dir agree on when repeat mode is active")


if __name__ == '__main__':
    test_off_by_default()
    test_on_when_env_var_set()
    test_off_for_any_other_value()
    test_repeat_drug_and_output_dir_are_independent_toggles_of_the_same_switch()
    print("\nAll tests passed.")
