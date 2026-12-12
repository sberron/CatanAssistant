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

## Milestone 2: spot scorer

Scores all 54 settlement spots on a board JSON, overall and for four
strategies, and explains the top ones in one line each.

```bash
python -m catan_scorer board.json --png spots.png
python -m catan_scorer board.json --taken 8 45   # spots already settled
```

![Board 1 spots](demo/board1-spots.png)

### How a spot is scored

Every score is a plain sum of named parts, with all weights in
[`catan_scorer/weights.yaml`](catan_scorer/weights.yaml) (starting guesses, to
be tuned against Sam's own rankings before the simulator):

- **Income:** pips of each touching hex x the strategy's weight for that
  resource x how scarce the resource is on this board.
- **Wheat** leans a little higher (1.15x) in the overall ranking, and an opening pair
  with no wheat at all takes a penalty (`score_pair`, `top_pairs`).
- **Scarcity:** a resource with fewer total pips on the board is worth more per
  pip: `(average / this resource's pips) ^ 0.3`.
- **Diversity:** a bonus per distinct resource; a small penalty when two hexes
  share a number.
- **Port:** a flat bonus for 3:1; for 2:1, a bonus plus more per pip of that
  resource on the spot.
- **Expansion room:** pips of the best two spots two roads away that are likely
  still open: the scorer assumes the other 7 opening settlements take the best
  spots left (a stand-in until the opponent model).

Strategies change the resource weights (and some bonuses):

| Strategy | Leans on |
|---|---|
| Dev cards / army | ore, wheat, sheep |
| Longest road | wood, brick, expansion room |
| Cities to 10 | ore, wheat |
| Ports / balanced | all resources equal, bigger port and diversity bonuses |

The overall ranking uses equal resource weights. Each spot is labelled with the
strategy whose resource weights lift it most. Spots are named by their hexes
(for example `ore 8 / wheat 5 / wood 10`); `--taken` uses the spot ids the
command prints.

Not here yet: pairs of settlements and opponents' picks (milestone 3).

## Milestone 3: opponent / draft model

Tell it your seat and the settlements already down (in the order they were
placed); it predicts what the other three seats take and ranks your next pick.

```bash
# you are seat 4; seats 1-3 have placed
python -m catan_scorer board.json --seat 4 --placed wheat8+wood4+ore3 wheat8+sheep5+wheat10 ore8+wheat4+brick10 --png draft.png
# before the draft starts
python -m catan_scorer board.json --seat 2
```

A settlement is a spot id or the tiles it touches (`brick5+ore9+brick10`;
add a tile if two spots match). A board JSON can also be hand-written in the
compact form (`{"tiles": [...], "ports": [...]}`, see `demo/live-2026-12-07.json`).

Output: your top 3 placements (both settlements when your picks are back to
back, else your next pick and its likely partner), each with pips,
resources, strategy and a one-line reason; then a read of each other seat:
the picker it plays like, the spots it likely takes, and what it will be
heavy in. The picture marks placed settlements, your top 3 and each rival's
likeliest spots.

How it works (`catan_scorer/draft.py`; knobs under `draft:` in `weights.yaml`):

1. **Pickers.** Each opponent is a mix of simple pickers: most pips, a
   "typical online player" (pips plus a soft spot for 6/8 and wheat), and one
   per strategy. A picker leans hard toward its best spots but not always.
2. **Reading seats.** A seat's placed settlements shift its mix toward the
   pickers that would have chosen them.
3. **Rollouts.** The rest of the draft is played a few hundred times. That
   gives each spot's chance of still being open at your turn and when the
   draft ends. Expansion room now counts the pips 2 roads out times that
   chance (it replaces M2's "7 greedy picks" guess).
4. **Your pick.** Each strong candidate is taken in every rollout, the
   rivals pick, and you take the best partner left; the average pair score
   ranks the candidates.

Runs in about a second.

## Milestone 5: local web UI

The whole loop in one page: paste a screenshot, check the read, mark the
settlements already down, get your top 3 placements and the read on the other
three seats.

```bash
pip install -e ".[dev]"
python -m catan_ui --open      # http://127.0.0.1:8765
```

![The UI on the 2026-12-07 live game](demo/ui-live-2026-12-07.png)

1. **Paste** a board screenshot (Ctrl/Cmd+V; on macOS Cmd+Ctrl+Shift+4 copies a
   crop straight to the clipboard), drop it on the page, or choose a file. A
   board JSON (full or compact) works too.
2. **Check the read.** The page says whether tile, number and port counts add
   up and outlines unsure hexes in red. Click a hex or port to fix it.
3. **Pick your seat** (buttons or keys 1-4) and click the spots already settled,
   in draft order. The page names whose pick is next. Z or Backspace undoes.
   Set each seat's colour to match the game (colonist.io deals colours out per
   game), so the board reads like the one you're looking at.
4. **Read the answer**, which updates on every change (about a second): top 3
   placements with pips, resources, strategy and a one-line reason; each other
   seat's style, likely next spots with chances, and what they'll be heavy in;
   and the resource they'll be short of. Hover a placement to light it up on the
   board; hover any spot for its score and reason.

The page and its small API (`catan_ui/api.py`) only wrap the reader, scorer and
draft model above; nothing new is scored here. The server listens on
127.0.0.1 only and never talks to colonist.io. State is kept in the browser, so
a refresh doesn't lose the board.

The draft picture from the CLI also takes the game's colours now
(`--colours green,blue,orange,red`, seats 1 to 4), and its rival chance labels
no longer overlap.
