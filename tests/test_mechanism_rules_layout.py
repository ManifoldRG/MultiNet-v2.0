"""Every rule in the verbose rules block starts on its own line."""
from prompting_experiments.prompt_templates import system


def test_each_rule_bullet_starts_its_own_line():
    rules = system.MECHANISM_RULES
    assert rules.count("  - ") == rules.count("\n  - ")
    for line in rules.splitlines():
        assert line.count("  - ") <= 1, line
