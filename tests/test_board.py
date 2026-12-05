import pytest

from catan_reader.board import AXIAL, PORT_SLOTS, Board


def sample():
    return Board.from_compact(
        {
            "tiles": [
                "wheat 5", "ore 8", "wheat 4",
                "sheep 2", "wood 10", "sheep 3", "sheep 11",
                "wood 6", "wood 9", "ore 11", "brick 6", "sheep 12",
                "wheat 3", "wheat 4", "brick 5", "brick 9",
                "desert", "wood 8", "ore 10",
            ],
            "ports": ["3:1", "3:1", "ore", "wheat", "3:1", "wood", "sheep", "3:1", "brick"],
        }
    )


def test_layout_shape():
    assert len(AXIAL) == 19 and len(set(AXIAL)) == 19
    assert AXIAL[9] == (0, 0)  # centre hex
    assert len(PORT_SLOTS) == 9


def test_valid_board_has_no_problems():
    assert sample().validate() == []


def test_validate_catches_misread():
    b = sample()
    b.hexes[0].number = 9  # a 5 misread as 9
    probs = b.validate()
    assert "expected 2x number 5, found 1" in probs
    assert "expected 2x number 9, found 3" in probs


def test_fixes():
    b = sample()
    b.hexes[0].confidence = 0.2
    b.apply_fix("hex 0 ore 9")
    assert (b.hexes[0].resource, b.hexes[0].number, b.hexes[0].confidence) == ("ore", 9, 1.0)
    b.apply_fix("hex 0 desert")
    assert b.hexes[0].number is None
    b.apply_fix("port 2 3:1")
    assert b.ports[2].type == "3:1"
    b.apply_fix("port 2 wheat")
    assert b.ports[2].type == "wheat"
    with pytest.raises(ValueError):
        b.apply_fix("hex 0 7")
    with pytest.raises(ValueError):
        b.apply_fix("port 1 gold")


def test_json_round_trip(tmp_path):
    b = sample()
    b.save(tmp_path / "b.json")
    assert Board.load(tmp_path / "b.json").to_dict() == b.to_dict()


def test_pips():
    b = sample()
    assert b.hexes[1].pips == 5  # 8
    assert b.hexes[16].pips == 0  # desert
