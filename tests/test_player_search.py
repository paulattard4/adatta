"""Player search (D91): a whole name or word ranks before a word's start, which ranks before a
match inside a word, so a short surname finds its player first."""

from __future__ import annotations

from adatta.api.players import match_rank


def test_whole_words_rank_before_starts_and_inner_matches() -> None:
    assert match_rank("B. Saka", "saka") == 0
    assert match_rank("K. Wa Saka", "Saka") == 0
    assert match_rank("I. Sakamoto", "saka") == 1
    assert match_rank("A. Wan-Bissaka", "saka") == 2
    assert match_rank("H. Mnatsakanyan", "saka") == 2


def test_a_full_name_and_a_name_start_count() -> None:
    assert match_rank("Bukayo Saka", "bukayo saka") == 0
    assert match_rank("Bukayo Saka", "bukayo s") == 1
    assert match_rank("N'Golo Kanté", "golo") == 0
