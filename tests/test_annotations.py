"""Runtime inspection of the encoder's public signature."""

from typing import get_type_hints

from parsernaam.text import encode


def test_encoder_type_hints():
    assert "names" in get_type_hints(encode)
