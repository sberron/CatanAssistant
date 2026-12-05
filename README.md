# CatanAssistant

A Catan placement helper for colonist.io (base game, 4 players). It reads
screenshots only: it never automates play and never talks to colonist.io.

## Milestone 1: screenshot reader

Turns a board screenshot into JSON: each hex's resource and number, and the
type of each of the 9 ports.

```bash
pip install -e ".[dev]"

python -m catan_reader read shot.png -o board.json --png check.png
```

`check.png` shows the screenshot next to the board as it was read, so a
misread is easy to spot. The command also prints a text summary, checks the
board against the base-game counts (4 wood, 3 ore, two 6s, four 3:1 ports and
so on), and lists anything the reader was unsure about with a `?`.

### Fixing a misread

```bash
python -m catan_reader fix board.json "hex 7 ore 9" "port 2 wheat"
python -m catan_reader fix board.json "hex 16 desert"
# or fix while reading:
python -m catan_reader read shot.png -o board.json --fix "hex 7 ore 9"
```

Hexes are numbered 0 to 18 in reading order, and ports 0 to 8 clockwise from
the top-left (add `--ids` to label hexes on the `--png` picture):

```
row 0:        0   1   2
row 1:      3   4   5   6
row 2:    7   8   9  10  11
row 3:     12  13  14  15
row 4:       16  17  18
```

### How it works

No machine learning; each step is a simple rule you can check.

1. **Find the number tokens.** They are the only solid, near-white squares of
   their size on the board.
2. **Fit a hex grid** to the token centres. That gives the board's position and
   scale, so any crop or zoom works. The grid spot with no token is the desert.
3. **Resource:** pixels around each hex centre vote for the nearest tile colour.
4. **Number:** count the pips (that narrows it to a pair, like 5 or 9), then
   tell the pair apart by width (12 is wider than 2) or by holes in the digit
   (9 has one, 5 has none; 8 has two, 6 has one). Red should mean 6 or 8, and
   the pip row's width is a second count, so disagreements lower confidence.
5. **Ports** are always in the same 9 places on colonist.io's base map; the
   reader reads each one's flag colour.

### What it handles, and what it doesn't (yet)

- Tested on 4 real boards, also shrunk to half size, enlarged, padded and
  cropped: all read exactly (`pytest`).
- Settlements, roads and the robber on the board are fine.
- Crop the screenshot to the board (macOS: Cmd+Shift+4). A full-window shot
  with the chat and player panels is untested.
- Small, heavily compressed JPEGs misread pip counts. PNG screenshots are fine.
- Assumes colonist.io's default theme and the base 4-player map.

### JSON format

```json
{
  "source": "shot.png",
  "hexes": [{"id": 0, "q": 0, "r": -2, "resource": "wheat", "number": 5, "confidence": 0.97}, "..."],
  "ports": [{"id": 0, "hex": 0, "side": "NW", "type": "3:1", "confidence": 0.98}, "..."],
  "notes": []
}
```

`q`, `r` are axial hex coordinates with the centre hex at (0, 0). A port's
`hex` and `side` say which coastal edge it is on.
