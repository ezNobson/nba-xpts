"""Polish number formatting for thesis figures.

Calling use_polish() makes every text drawn by matplotlib (ticks, titles,
legends, annotations) use a decimal comma and a thin space as the thousands
separator. Only the rendered text changes, never the plotted data.
"""
import re

from matplotlib.text import Text

_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_DECIMAL = re.compile(r"(?<=\d)\.(?=\d)")


def polish_number(s: str) -> str:
    """'12,345 (45.6%)' -> '12 345 (45,6%)' (thin space as thousands separator)."""
    s = _THOUSANDS.sub(" ", s)
    return _DECIMAL.sub(",", s)


def use_polish() -> None:
    """Patch Text.draw once so all figure text uses Polish number formatting."""
    if getattr(Text.draw, "_polish", False):
        return
    original = Text.draw

    def draw(self, renderer):
        text = self._text
        self._text = polish_number(text)
        try:
            return original(self, renderer)
        finally:
            self._text = text

    draw._polish = True
    Text.draw = draw


# Polish display names for category values and features shown on figures (data stays unchanged).
LABELS_PL = {
    # action_group
    "dunk": "wsad", "layup": "dwutakt", "jumper": "rzut z wyskoku", "pullup_jumper": "rzut z wyskoku po koźle",
    "stepback_jumper": "rzut po stepbacku", "fadeaway_jumper": "rzut z odchylenia", "floater": "floater",
    "hook": "rzut hakiem", "tip_putback": "dobitka", "other": "inne",
    # prev_event
    "steal": "przechwyt", "def_rebound": "zbiórka w obronie", "off_rebound": "zbiórka w ataku",
    "made_shot": "celny rzut", "dead_turnover": "strata bez przechwytu",
    # features
    "dist_ft": "odległość rzutu", "angle_deg": "kąt rzutu", "LOC_X": "pozycja x", "LOC_Y": "pozycja y",
    "is_three": "rzut za 3", "is_corner3": "rzut za 3 z rogu", "is_heave": "rzut desperacki",
    "is_overtime": "dogrywka", "PERIOD": "kwarta", "secs_left_period": "sekundy do końca kwarty",
    "action_group": "grupa akcji", "is_home": "gospodarz", "prev_event": "poprzednie zdarzenie",
    "secs_since_prev": "sekundy od poprz. zdarzenia", "score_margin": "różnica punktów",
    "close_def_dist": "odległość obrońcy", "shot_clock": "zegar akcji", "shot_clock_off": "brak zegara akcji",
    "touch_time": "czas posiadania piłki", "dribbles": "liczba kozłów", "is_catch_shoot": "catch-and-shoot",
}


def pl_label(name) -> str:
    """Polish display name of a category value or feature; unknown names are returned unchanged."""
    return LABELS_PL.get(str(name), str(name))
