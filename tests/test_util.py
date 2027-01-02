"""Tests for utility functions."""

from typing import Any, cast

import pytest

from mapox_trainer.util import format_count


class TestFormatCount:
    def test_small_numbers(self):
        assert format_count(0) == "0"
        assert format_count(999) == "999"

    def test_thousands(self):
        assert format_count(1000) == "1.00K"
        assert format_count(1500) == "1.50K"
        assert format_count(999_999) == "1000.00K"

    def test_millions(self):
        assert format_count(1_000_000) == "1.00M"
        assert format_count(10_500_000) == "10.50M"

    def test_billions(self):
        assert format_count(1_000_000_000) == "1.00B"

    def test_rejects_non_numbers(self):
        with pytest.raises(TypeError):
            format_count(cast(Any, "abc"))
