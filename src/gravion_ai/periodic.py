"""The Gravion periodic table of models.

The model catalog (``data/models.json``) arranged the way the periodic
table arranges elements, so the whole family reads at a glance and the
gaps are visible:

- every model is an *element*: a two-letter symbol, an atomic number
  (its position in catalog order), and an atomic mass (its counted
  parameter count, exactly as registered -- never re-estimated here);
- the *group* (column) is the capability family the model belongs to:
  language, code, security & agents, media, knowledge, or omni (a
  model serving many families at once, the noble-gas column);
- the *period* (row) is the size band: period 1 under 100k parameters,
  period 2 under 1M, period 3 under 10M, period 4 at 10M and above;
- empty group/period cells are *predicted slots* -- the places where a
  future model would sit, each with a plain-language suggestion for
  what could fill it, the way the original table predicted elements
  that had not been found yet.

This is a view over the registry, not a second registry: it reads a
:class:`~gravion_ai.catalog.ModelCatalog` and derives everything, so a
deployment's own ``models.json`` gets its own table for free. It makes
no capability claim beyond what the catalog already states.
"""

from __future__ import annotations

import html
from dataclasses import dataclass

from .catalog import ModelCatalog, ModelEntry
from .errors import CatalogError

# Group number -> (key, title, capabilities that place a model here).
# Order matters: the first group whose capabilities intersect the
# model's primary capability wins, except omni, which is checked first
# for models serving many families.
GROUPS: tuple[tuple[int, str, str, frozenset[str]], ...] = (
    (1, "language", "Language", frozenset({"chat", "support", "translation", "summarization"})),
    (2, "code", "Code", frozenset({"coder", "website-builder"})),
    (3, "security-agents", "Security & Agents", frozenset({"cyber", "agentic"})),
    (4, "media", "Media", frozenset({"image", "video", "music"})),
    (5, "knowledge", "Knowledge", frozenset({"retrieval", "data-analysis", "document-qa"})),
    (6, "omni", "Omni", frozenset()),
)

# A model serving at least this many distinct capability families sits
# in the omni column instead of its first family's column.
OMNI_FAMILY_THRESHOLD = 4

# Period -> exclusive upper parameter bound (None = unbounded).
PERIODS: tuple[tuple[int, int | None, str], ...] = (
    (1, 100_000, "under 100k parameters"),
    (2, 1_000_000, "100k to under 1M parameters"),
    (3, 10_000_000, "1M to under 10M parameters"),
    (4, None, "10M parameters and above"),
)

# Unique element-style names for the bundled catalog, from Greek
# mythology and Latin roots -- international, tied to what each
# model does, easy to say and remember at first hearing. Checked
# 19 Dec 2026 against all 118 real element names and symbols: no
# name and no symbol collides with a real element; coined -ium
# forms avoid existing product names. The symbol is derived from
# the element name. Custom catalogs fall back to derivation.
# id -> (element name, symbol, meaning)
ELEMENT_NAMES = {
    "gravion-core": ("Zeusium", "Zy", "Zeus, king of Olympus — the core everything orbits"),
    "gravion-chat": ("Hermium", "Hr", "Hermes, messenger of the gods — dialogue"),
    "gravion-code": ("Hephaestium", "Hp", "Hephaestus, smith of Olympus — forging code"),
    "gravion-builder": ("Daedalium", "Da", "Daedalus, master builder of the labyrinth — building sites"),
    "gravion-vision": ("Oculium", "Oc", "oculus, Latin for eye — sight"),
    "gravion-video": ("Kinemium", "Ki", "kinema, Greek for motion — moving pictures"),
    "gravion-audio": ("Echium", "Ec", "Echo, the nymph whose voice returns — listening"),
    "gravion-shield": ("Aegium", "Ae", "the aegis, shield of Athena — protection"),
    "gravion-agent": ("Ergonium", "Eg", "ergon, Greek for work and action — the agent that acts"),
    "gravion-omni": ("Pantium", "Pn", "pan, Greek for all — everything at once"),
    "gravion-support": ("Auxilium", "Ax", "auxilium, Latin for help — support"),
    "gravion-review": ("Kritium", "Kt", "kritikos, Greek for judging — review"),
    "gravion-translate": ("Linguium", "Ln", "lingua, Latin for tongue and language — translation"),
    "gravion-summary": ("Brevium", "Bv", "brevis, Latin for brief — summary"),
    "gravion-search": ("Quaerium", "Qa", "quaero, Latin for I seek — search"),
    "gravion-analyst": ("Logium", "Lo", "logos, Greek for reason — analysis"),
    "gravion-docqa": ("Biblium", "Bb", "biblion, Greek for book — documents"),
    "gravion-canvas": ("Pictorium", "Pi", "pictor, Latin for painter — picture"),
    "gravion-melody": ("Orphium", "Or", "Orpheus, whose lyre charmed the world — melody"),
}

KNOWN_SYMBOLS = {mid: sym for mid, (_n, sym, _m) in ELEMENT_NAMES.items()}


_GROUP_COLORS = {
    "language": "#7dd3fc",
    "code": "#a5b4fc",
    "security-agents": "#fca5a5",
    "media": "#fcd34d",
    "knowledge": "#6ee7b7",
    "omni": "#e9d5ff",
}

_SLOT_IDEAS = {
    ("language", 1): "a tiny on-device chat/support specialist",
    ("language", 2): "a mid-size support or translation specialist",
    ("language", 3): "a larger chat model with a deeper corpus",
    ("language", 4): "a flagship language model above 10M parameters",
    ("code", 1): "a tiny code-review or lint specialist",
    ("code", 2): "a mid-size coder or website-builder specialist",
    ("code", 3): "a larger coder with a deeper corpus",
    ("code", 4): "a flagship coder above 10M parameters",
    ("security-agents", 1): "a tiny guard or triage specialist",
    ("security-agents", 2): "a mid-size cyber or agent specialist",
    ("security-agents", 3): "a larger shield/agent model with a deeper corpus",
    ("security-agents", 4): "a flagship security/agent model above 10M parameters",
    ("media", 1): "a tiny image, video or music specialist",
    ("media", 2): "a mid-size media generator or planner",
    ("media", 3): "a larger media model with richer generation",
    ("media", 4): "a flagship media model above 10M parameters",
    ("knowledge", 1): "a tiny retrieval, analysis or document specialist",
    ("knowledge", 2): "a mid-size knowledge specialist",
    ("knowledge", 3): "a larger knowledge model with a deeper corpus",
    ("knowledge", 4): "a flagship knowledge model above 10M parameters",
    ("omni", 1): "a tiny all-in-one router",
    ("omni", 2): "a mid-size all-in-one model",
    ("omni", 3): "a larger all-in-one model",
    ("omni", 4): "the next flagship all-in-one model",
}


def _families_of(entry: ModelEntry) -> set[str]:
    caps = set(entry.capabilities)
    return {
        key
        for _num, key, _title, group_caps in GROUPS
        if group_caps and caps & group_caps
    }


def group_of(entry: ModelEntry) -> tuple[int, str, str]:
    """(group number, key, title) for a catalog entry."""
    if len(_families_of(entry)) >= OMNI_FAMILY_THRESHOLD:
        num, key, title, _caps = GROUPS[-1]
        return num, key, title
    primary = entry.capabilities[0] if entry.capabilities else ""
    for num, key, title, group_caps in GROUPS:
        if primary in group_caps:
            return num, key, title
    # Unknown primary capability: fall back to any intersecting group,
    # else the language column, so every entry still has a cell.
    for num, key, title, group_caps in GROUPS:
        if set(entry.capabilities) & group_caps:
            return num, key, title
    num, key, title, _caps = GROUPS[0]
    return num, key, title


def period_of(parameter_count: int | None) -> int:
    """Size-band period for a parameter count (unknown counts sit in
    period 1, the lightest band, rather than being invented)."""
    count = parameter_count or 0
    for period, bound, _label in PERIODS:
        if bound is None or count < bound:
            return period
    return PERIODS[-1][0]


def _derive_symbol(entry: ModelEntry, taken: set[str]) -> str:
    known = KNOWN_SYMBOLS.get(entry.id)
    if known and known not in taken:
        return known
    word = entry.id.removeprefix("gravion-").replace("-", " ").strip()
    if not word:
        word = entry.name.strip() or entry.id
    letters = [c for c in word if c.isalpha()]
    if not letters:
        letters = ["G", "x"]
    first = letters[0].upper()
    candidates = [first + c.lower() for c in letters[1:]]
    candidates += [first + c for c in "abcdefghijklmnopqrstuvwxyz"]
    for cand in candidates:
        if cand not in taken:
            return cand
    raise CatalogError(f"cannot derive a unique symbol for {entry.id!r}")


def _element_name(entry: ModelEntry) -> tuple[str, str]:
    """(element name, meaning); custom models get a derived -ium name."""
    known = ELEMENT_NAMES.get(entry.id)
    if known:
        return known[0], known[2]
    stem = entry.id.removeprefix("gravion-").replace("-", " ").strip()
    stem = stem.split()[0] if stem else "gravion"
    return stem.capitalize() + "ium", "derived element name"


def format_mass(parameter_count: int | None) -> str:
    """Atomic-mass style display of a parameter count."""
    if parameter_count is None:
        return "?"
    if parameter_count >= 1_000_000:
        return f"{parameter_count / 1_000_000:.2f}M"
    if parameter_count >= 1_000:
        return f"{parameter_count / 1_000:.1f}k"
    return str(parameter_count)


@dataclass(frozen=True)
class Element:
    """One model placed in the table."""

    atomic_number: int
    symbol: str
    element_name: str
    meaning: str
    entry: ModelEntry
    group: int
    group_key: str
    group_title: str
    period: int

    @property
    def mass(self) -> int | None:
        return self.entry.parameter_count

    def to_dict(self) -> dict:
        return {
            "atomic_number": self.atomic_number,
            "symbol": self.symbol,
            "element_name": self.element_name,
            "meaning": self.meaning,
            "id": self.entry.id,
            "name": self.entry.name,
            "group": self.group,
            "group_key": self.group_key,
            "group_title": self.group_title,
            "period": self.period,
            "parameter_count": self.entry.parameter_count,
            "mass_display": format_mass(self.entry.parameter_count),
            "capabilities": list(self.entry.capabilities),
            "context_window": self.entry.context_window,
            "tiers": list(self.entry.tiers),
            "status": self.entry.status,
        }


@dataclass(frozen=True)
class Slot:
    """An empty group/period cell: a predicted future model."""

    group: int
    group_key: str
    group_title: str
    period: int
    suggestion: str

    def to_dict(self) -> dict:
        return {
            "group": self.group,
            "group_key": self.group_key,
            "group_title": self.group_title,
            "period": self.period,
            "suggestion": self.suggestion,
        }


class PeriodicTable:
    """The catalog arranged as a periodic table."""

    def __init__(self, elements: list[Element]):
        self._elements = list(elements)

    @classmethod
    def from_catalog(cls, catalog: ModelCatalog) -> "PeriodicTable":
        taken: set[str] = set()
        elements: list[Element] = []
        for index, entry in enumerate(catalog.list(), start=1):
            symbol = _derive_symbol(entry, taken)
            taken.add(symbol)
            element_name, meaning = _element_name(entry)
            group, group_key, group_title = group_of(entry)
            elements.append(
                Element(
                    atomic_number=index,
                    symbol=symbol,
                    element_name=element_name,
                    meaning=meaning,
                    entry=entry,
                    group=group,
                    group_key=group_key,
                    group_title=group_title,
                    period=period_of(entry.parameter_count),
                )
            )
        return cls(elements)

    @classmethod
    def load(cls) -> "PeriodicTable":
        return cls.from_catalog(ModelCatalog.load())

    def elements(self) -> list[Element]:
        return list(self._elements)

    def by_symbol(self, symbol: str) -> Element | None:
        wanted = symbol.strip().lower()
        for element in self._elements:
            if element.symbol.lower() == wanted:
                return element
        return None

    def by_id(self, model_id: str) -> Element | None:
        for element in self._elements:
            if element.entry.id == model_id:
                return element
        return None

    def lookup(self, symbol_or_id: str) -> Element:
        element = self.by_symbol(symbol_or_id) or self.by_id(symbol_or_id)
        if element is None:
            raise CatalogError(
                f"no element {symbol_or_id!r} in the periodic table "
                f"(symbols: {', '.join(e.symbol for e in self._elements)})"
            )
        return element

    def by_group(self, group: int | str) -> list[Element]:
        if isinstance(group, int):
            return [e for e in self._elements if e.group == group]
        wanted = group.strip().lower()
        return [
            e
            for e in self._elements
            if e.group_key == wanted or e.group_title.lower() == wanted
        ]

    def by_period(self, period: int) -> list[Element]:
        return [e for e in self._elements if e.period == period]

    def cell(self, group: int, period: int) -> list[Element]:
        return [
            e for e in self._elements if e.group == group and e.period == period
        ]

    def empty_slots(self) -> list[Slot]:
        slots: list[Slot] = []
        for num, key, title, _caps in GROUPS:
            for period, _bound, _label in PERIODS:
                if not self.cell(num, period):
                    slots.append(
                        Slot(
                            group=num,
                            group_key=key,
                            group_title=title,
                            period=period,
                            suggestion=_SLOT_IDEAS[(key, period)],
                        )
                    )
        return slots

    def suggest(self) -> list[Slot]:
        """Predicted slots, lightest period first -- the cheapest gaps
        to fill are suggested first."""
        return sorted(self.empty_slots(), key=lambda s: (s.period, s.group))

    def compare(self, left: str, right: str) -> dict:
        a, b = self.lookup(left), self.lookup(right)
        mass_a, mass_b = a.mass or 0, b.mass or 0
        return {
            "left": a.to_dict(),
            "right": b.to_dict(),
            "same_group": a.group == b.group,
            "same_period": a.period == b.period,
            "shared_capabilities": sorted(
                set(a.entry.capabilities) & set(b.entry.capabilities)
            ),
            "heavier": (
                a.symbol if mass_a > mass_b else b.symbol if mass_b > mass_a else None
            ),
            "mass_ratio": (
                round(max(mass_a, mass_b) / min(mass_a, mass_b), 2)
                if mass_a and mass_b
                else None
            ),
        }

    def to_dict(self) -> dict:
        return {
            "elements": [e.to_dict() for e in self._elements],
            "groups": [
                {"group": num, "key": key, "title": title}
                for num, key, title, _caps in GROUPS
            ],
            "periods": [
                {"period": period, "label": label}
                for period, _bound, label in PERIODS
            ],
            "empty_slots": [s.to_dict() for s in self.empty_slots()],
        }

    # -- rendering -----------------------------------------------------

    def render_text(self) -> str:
        """Terminal grid: groups across, periods down, predicted
        slots shown as ``··``."""
        cell_width = 14
        lines = ["Gravion periodic table of models", ""]
        header = "P\\G  " + "".join(
            f"{title:>{cell_width}}" for _n, _k, title, _c in GROUPS
        )
        lines.append(header)
        for period, _bound, _label in PERIODS:
            rows: list[list[str]] = []
            height = 1
            for num, _key, _title, _caps in GROUPS:
                members = self.cell(num, period)
                labels = [
                    f"{e.atomic_number}{e.symbol} {format_mass(e.mass)}"
                    for e in members
                ] or ["·· predicted"]
                rows.append(labels)
                height = max(height, len(labels))
            for row_index in range(height):
                prefix = f" {period}   " if row_index == 0 else "     "
                cells = []
                for labels in rows:
                    text = labels[row_index] if row_index < len(labels) else ""
                    cells.append(f"{text:>{cell_width}}")
                lines.append(prefix + "".join(cells))
        lines.append("")
        lines.append("Legend (atomic number, symbol, mass = counted parameters):")
        for e in self._elements:
            lines.append(
                f"  {e.atomic_number:>2} {e.symbol:<3} {e.element_name:<14} {e.entry.name:<18} "
                f"group {e.group} {e.group_title:<18} period {e.period}  "
                f"mass {format_mass(e.mass):>7}  "
                f"caps={','.join(e.entry.capabilities)}"
            )
        slots = self.empty_slots()
        if slots:
            lines.append("")
            lines.append("Predicted slots (empty cells):")
            for slot in slots:
                lines.append(
                    f"  group {slot.group} {slot.group_title}, "
                    f"period {slot.period}: {slot.suggestion}"
                )
        return "\n".join(lines) + "\n"

    def render_html(self) -> str:
        """Standalone HTML page with the grid; no external assets."""
        head_cells = "".join(
            f"<th>{html.escape(title)}<span>group {num}</span></th>"
            for num, _k, title, _c in GROUPS
        )
        body_rows = []
        for period, _bound, label in PERIODS:
            cells = [f"<th class='period'>{period}<span>{html.escape(label)}</span></th>"]
            for num, key, _title, _caps in GROUPS:
                members = self.cell(num, period)
                if not members:
                    idea = html.escape(_SLOT_IDEAS[(key, period)])
                    cells.append(
                        f"<td class='slot'><div class='predicted'>··</div>"
                        f"<div class='idea'>{idea}</div></td>"
                    )
                    continue
                tiles = []
                for e in members:
                    tiles.append(
                        f"<div class='tile' style='border-color:{_GROUP_COLORS[key]}'>"
                        f"<div class='num'>{e.atomic_number}</div>"
                        f"<div class='sym'>{html.escape(e.symbol)}</div>"
                        f"<div class='name'>{html.escape(e.element_name)}</div>"
                        f"<div class='mass'>{html.escape(e.entry.name)}</div>"
                        f"<div class='mass'>{format_mass(e.mass)}</div></div>"
                    )
                cells.append(f"<td>{''.join(tiles)}</td>")
            body_rows.append(f"<tr>{''.join(cells)}</tr>")
        return (
            "<!DOCTYPE html>\n<html lang='en'><head><meta charset='utf-8'>"
            "<title>Gravion periodic table of models</title><style>"
            "body{font-family:system-ui,sans-serif;background:#0b1020;color:#e5e7eb;"
            "margin:24px}h1{font-size:22px;margin:0 0 4px}"
            "p.sub{color:#9ca3af;margin:0 0 16px}"
            "table{border-collapse:separate;border-spacing:6px}"
            "th{font-size:13px;text-align:left;vertical-align:top}"
            "th span{display:block;color:#9ca3af;font-weight:400;font-size:11px}"
            "td{vertical-align:top;min-width:128px}"
            ".tile{border:2px solid;border-radius:10px;padding:8px;margin-bottom:6px;"
            "background:#111827}.num{color:#9ca3af;font-size:11px}"
            ".sym{font-size:26px;font-weight:700;line-height:1.1}"
            ".name{font-size:12px}.mass{color:#9ca3af;font-size:12px}"
            ".slot{border:2px dashed #374151;border-radius:10px;padding:8px;"
            "color:#6b7280}.predicted{font-size:22px}.idea{font-size:11px}"
            "</style></head><body>"
            "<h1>Gravion periodic table of models</h1>"
            "<p class='sub'>Group = capability family &middot; period = size band "
            "&middot; mass = counted parameters &middot; dashed cells are predicted "
            "future models. By Priyanshu Kumar Thakur.</p>"
            f"<table><tr><th></th>{head_cells}</tr>{''.join(body_rows)}</table>"
            "</body></html>\n"
        )

    def render_svg(self, tile: int = 118, gap: int = 8) -> str:
        """Standalone SVG grid, one tile per element."""
        cols = len(GROUPS)
        rows = len(PERIODS)
        # Stacked members grow a cell; size rows by the tallest cell.
        heights = []
        for period, _b, _l in PERIODS:
            tallest = max(
                (len(self.cell(num, period)) for num, _k, _t, _c in GROUPS),
                default=1,
            )
            heights.append(max(1, tallest))
        width = cols * (tile + gap) + gap
        height = sum(h * (tile + gap) for h in heights) + gap + 64
        parts = [
            f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' "
            f"height='{height}' viewBox='0 0 {width} {height}'>",
            f"<rect width='{width}' height='{height}' fill='#0b1020'/>",
            "<text x='16' y='30' fill='#e5e7eb' font-family='sans-serif' "
            "font-size='20' font-weight='700'>Gravion periodic table of models</text>",
            "<text x='16' y='50' fill='#9ca3af' font-family='sans-serif' "
            "font-size='12'>group = capability family · period = size band · "
            "mass = counted parameters · dashed = predicted</text>",
        ]
        y = 64
        for row_index, (period, _bound, _label) in enumerate(PERIODS):
            for col_index, (num, key, _title, _caps) in enumerate(GROUPS):
                x = gap + col_index * (tile + gap)
                members = self.cell(num, period)
                if not members:
                    parts.append(
                        f"<rect x='{x}' y='{y + gap}' width='{tile}' height='{tile}' "
                        "rx='10' fill='none' stroke='#374151' stroke-dasharray='5 4'/>"
                        f"<text x='{x + tile // 2}' y='{y + gap + tile // 2}' "
                        "fill='#6b7280' font-family='sans-serif' font-size='20' "
                        f"text-anchor='middle'>··</text>"
                    )
                    continue
                for stack_index, e in enumerate(members):
                    ty = y + gap + stack_index * (tile + gap)
                    parts.append(
                        f"<rect x='{x}' y='{ty}' width='{tile}' height='{tile}' rx='10' "
                        f"fill='#111827' stroke='{_GROUP_COLORS[key]}' stroke-width='2'/>"
                        f"<text x='{x + 8}' y='{ty + 18}' fill='#9ca3af' "
                        f"font-family='sans-serif' font-size='11'>{e.atomic_number}</text>"
                        f"<text x='{x + tile // 2}' y='{ty + 58}' fill='#e5e7eb' "
                        "font-family='sans-serif' font-size='30' font-weight='700' "
                        f"text-anchor='middle'>{html.escape(e.symbol)}</text>"
                        f"<text x='{x + tile // 2}' y='{ty + 80}' fill='#e5e7eb' "
                        "font-family='sans-serif' font-size='11' "
                        f"text-anchor='middle'>{html.escape(e.element_name)}</text>"
                        f"<text x='{x + tile // 2}' y='{ty + 98}' fill='#9ca3af' "
                        "font-family='sans-serif' font-size='11' "
                        f"text-anchor='middle'>{format_mass(e.mass)}</text>"
                    )
            y += heights[row_index] * (tile + gap)
        parts.append("</svg>\n")
        return "".join(parts)
