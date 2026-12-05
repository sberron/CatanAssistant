from pathlib import Path

from catan_reader.board import Board
from catan_reader.cli import main

SHOT = Path(__file__).parent / "fixtures" / "screenshots" / "board1.png"


def test_read_fix_show(tmp_path, capsys):
    out = tmp_path / "b.json"
    assert main(["read", str(SHOT), "-o", str(out), "--png", str(tmp_path / "b.png")]) == 0
    assert (tmp_path / "b.png").exists()
    assert main(["fix", str(out), "hex 0 ore 9"]) == 0
    assert "PROBLEMS" in capsys.readouterr().out  # now there are too many ore and 9s
    assert Board.load(out).hexes[0].number == 9
    assert main(["fix", str(out), "hex 0 wheat 5"]) == 0
    assert "looks legal" in capsys.readouterr().out


def test_bad_image(tmp_path, capsys):
    bad = tmp_path / "x.png"
    bad.write_bytes(b"not an image")
    assert main(["read", str(bad)]) == 1
