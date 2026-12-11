"""Player colours as colonist.io shows them (approximate RGB).

colonist.io deals colours out per game, so seat 1 is not always red: pass the
colours you see (e.g. --colours green,blue,orange,red) to match the game.
"""

COLONIST = {
    "red": (224, 64, 58),
    "blue": (47, 111, 214),
    "orange": (240, 138, 36),
    "green": (69, 184, 74),
    "white": (242, 242, 242),
    "black": (58, 58, 58),
    "purple": (140, 79, 198),
    "pink": (234, 111, 168),
}
DEFAULT_SEATS = ("red", "blue", "orange", "green")


def seat_colours(names=None) -> dict[int, tuple[int, int, int]]:
    """Seat number -> RGB, from up to 4 colour names in seat order."""
    names = list(names or DEFAULT_SEATS)
    if len(names) != 4:
        raise ValueError("give 4 colours, one per seat (e.g. red,blue,orange,green)")
    bad = [n for n in names if n not in COLONIST]
    if bad:
        raise ValueError(f"unknown colour {bad[0]!r}; use {', '.join(COLONIST)}")
    return {i + 1: COLONIST[n] for i, n in enumerate(names)}


def text_on(rgb) -> tuple[int, int, int]:
    """Black or white, whichever reads better on this colour."""
    r, g, b = rgb
    return (20, 20, 20) if 0.299 * r + 0.587 * g + 0.114 * b > 150 else (255, 255, 255)
