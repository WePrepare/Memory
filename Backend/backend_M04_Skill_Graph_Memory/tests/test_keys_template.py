"""The committed key template sets nothing (GitHub issue #5, 2026-12-10).

`required_keys.txt` shipped `ANTHROPIC_API_KEY=sk-ant-replace-me` uncommented, beside a
header saying no key is required. A copied template then carried a real-looking fake key,
which fails as a confusing auth error and trips secret scanners. Every value in the
template is an example, so every one is commented.
"""

from __future__ import annotations

import re
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parents[3] / "required_keys.txt"


def test_the_template_sets_no_value():
    assert TEMPLATE.is_file()
    live = [
        line.strip()
        for line in TEMPLATE.read_text(encoding="utf-8").splitlines()
        if re.match(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*=", line)
    ]
    assert live == [], f"uncommented values in required_keys.txt: {live}"
