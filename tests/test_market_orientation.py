"""Swapped-venue cup ties: the odds feed's sides read against the served 1X2, and flipped
into the listed sides' terms when the bookmakers list them the other way."""

from __future__ import annotations

from adatta.api import market as mk


def test_orientation_reads_the_side_the_market_agrees_with() -> None:
    served = (0.207, 0.263, 0.530)  # Fiorentina v Napoli at Naples, as listed
    assert mk.orientation(served, (0.543, 0.240, 0.217)) == "reversed"
    assert mk.orientation(served, (0.220, 0.250, 0.530)) == "listed"
    assert mk.orientation((0.36, 0.28, 0.36), (0.38, 0.27, 0.35)) == "unclear"  # even sides
    assert mk.orientation(None, (0.5, 0.3, 0.2)) == "unclear"
    assert mk.orientation(served, None) == "unclear"


def test_flip_maps_every_sided_market_to_the_listed_sides() -> None:
    assert mk.flip("1X2", None, "home") == ("1X2", None, "away")
    assert mk.flip("1X2", None, "Draw") == ("1X2", None, "Draw")
    assert mk.flip("DNB", None, "away") == ("DNB", None, "home")
    assert mk.flip("AH", -1.5, "home") == ("AH", 1.5, "away")  # feed home -1.5 = listed away
    assert mk.flip("EH", 1.0, "draw") == ("EH", -1.0, "draw")
    assert mk.flip("DC", None, "1X") == ("DC", None, "X2")
    assert mk.flip("DC", None, "12") == ("DC", None, "12")
    assert mk.flip("HT1X2", None, "1") == ("HT1X2", None, "2")
    assert mk.flip("HTFT", None, "1/X") == ("HTFT", None, "2/X")
    assert mk.flip("SCORE", None, "2-0") == ("SCORE", None, "0-2")
    assert mk.flip("TTH", 1.5, "over") == ("TTA", 1.5, "over")
    assert mk.flip("CLEANA", None, "yes") == ("CLEANH", None, "yes")
    assert mk.flip("OU", 2.5, "over") == ("OU", 2.5, "over")
    assert mk.flip("BTTS", None, "yes") == ("BTTS", None, "yes")


def test_oriented_flips_reversed_drops_unclear_and_keeps_the_rest() -> None:
    rows = [(1, "AH", -0.5, "home", 0.6), (2, "1X2", None, "home", 0.5),
            (3, "1X2", None, "away", 0.2)]  # fmt: skip
    out = mk.oriented(rows, {1: "reversed", 2: "unclear"}, (1, 2, 3))
    assert out == [(1, "AH", 0.5, "away", 0.6), (3, "1X2", None, "away", 0.2)]
    assert mk.oriented(rows, {}, (1, 2, 3)) == rows
