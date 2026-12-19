"""Tests for the Gravion periodic table of models."""

import json

import pytest

from gravion_ai.catalog import ModelCatalog
from gravion_ai.errors import CatalogError
from gravion_ai.periodic import (
    GROUPS,
    PERIODS,
    PeriodicTable,
    format_mass,
    group_of,
    period_of,
)


@pytest.fixture(scope="module")
def table():
    return PeriodicTable.load()


def test_every_catalog_model_is_an_element(table):
    catalog = ModelCatalog.load()
    assert len(table.elements()) == len(catalog.list()) == 19
    assert [e.atomic_number for e in table.elements()] == list(range(1, 20))


def test_symbols_are_unique_two_letter(table):
    symbols = [e.symbol for e in table.elements()]
    assert len(set(symbols)) == len(symbols)
    for symbol in symbols:
        assert len(symbol) == 2
        assert symbol[0].isupper() and symbol[1].islower()


def test_known_symbols(table):
    assert table.by_symbol("Sv").entry.id == "gravion-omni"
    assert table.by_symbol("gv").entry.id == "gravion-core"
    assert table.by_symbol("Su").entry.id == "gravion-melody"
    assert table.by_symbol("Xx") is None


def test_mass_is_the_registered_parameter_count(table):
    catalog = {e.id: e for e in ModelCatalog.load().list()}
    for element in table.elements():
        assert element.mass == catalog[element.entry.id].parameter_count


def test_groups_by_capability_family(table):
    assert table.by_symbol("Va").group_key == "language"
    assert table.by_symbol("Le").group_key == "code"
    assert table.by_symbol("Rk").group_key == "security-agents"
    assert table.by_symbol("Ci").group_key == "media"
    assert table.by_symbol("Kh").group_key == "knowledge"
    # Omni serves many families: the noble-gas column.
    assert table.by_symbol("Sv").group_key == "omni"
    assert table.by_symbol("Gv").group_key == "language"


def test_periods_by_size_band(table):
    assert table.by_symbol("Dr").period == 1  # 28,439
    assert table.by_symbol("Le").period == 2  # 598,934
    assert table.by_symbol("Va").period == 3  # 3,336,214
    assert table.by_symbol("Sv").period == 4  # 45,967,737
    assert period_of(None) == 1
    assert period_of(99_999) == 1
    assert period_of(100_000) == 2
    assert period_of(1_000_000) == 3
    assert period_of(10_000_000) == 4


def test_group_and_period_filters(table):
    media = table.by_group("media")
    assert {e.symbol for e in media} == {"Dr", "Ch", "Sh", "Ci", "Su"}
    assert table.by_group(4) == media
    assert {e.symbol for e in table.by_period(4)} == {"Gv", "Sv"}
    assert table.by_group("nope") == []


def test_empty_slots_are_predicted_with_suggestions(table):
    slots = table.empty_slots()
    occupied = {(e.group, e.period) for e in table.elements()}
    for slot in slots:
        assert (slot.group, slot.period) not in occupied
        assert slot.suggestion
    assert len(slots) + len(occupied) == len(GROUPS) * len(PERIODS)
    # Known gaps in the bundled catalog.
    keys = {(s.group_key, s.period) for s in slots}
    assert ("media", 3) in keys
    assert ("omni", 1) in keys
    assert ("code", 4) in keys


def test_suggest_lightest_first(table):
    periods = [s.period for s in table.suggest()]
    assert periods == sorted(periods)


def test_compare(table):
    result = table.compare("Sv", "gravion-core")
    assert result["heavier"] == "Sv"
    assert result["same_period"] is True
    assert result["same_group"] is False
    assert "chat" in result["shared_capabilities"]
    assert result["mass_ratio"] > 4


def test_lookup_unknown_raises(table):
    with pytest.raises(CatalogError):
        table.lookup("Zz")


def test_format_mass():
    assert format_mass(None) == "?"
    assert format_mass(950) == "950"
    assert format_mass(28_439) == "28.4k"
    assert format_mass(45_967_737) == "45.97M"


def test_render_text_grid(table):
    text = table.render_text()
    assert "Gravion periodic table of models" in text
    assert "10Sv" in text
    assert "predicted" in text
    assert "Gravion Omni" in text


def test_render_html_and_svg_are_standalone(table):
    page = table.render_html()
    assert page.startswith("<!DOCTYPE html>")
    assert "Gravion Omni" in page
    assert "http://" not in page and "https://" not in page
    svg = table.render_svg()
    assert svg.startswith("<svg")
    assert ">Sv<" in svg
    assert "predicted" in svg


def test_to_dict_is_json_serializable(table):
    payload = json.loads(json.dumps(table.to_dict()))
    assert len(payload["elements"]) == 19
    assert len(payload["groups"]) == 6
    assert len(payload["periods"]) == 4
    assert payload["empty_slots"]


def test_custom_catalog_gets_derived_symbols():
    catalog = ModelCatalog.from_data(
        {
            "models": [
                {
                    "id": "gravion-zeta",
                    "name": "Gravion Zeta",
                    "capabilities": ["chat"],
                    "tiers": ["tier-1-complete"],
                    "status": "planned",
                    "parameter_count": 5000,
                },
                {
                    "id": "gravion-zoom",
                    "name": "Gravion Zoom",
                    "capabilities": ["image"],
                    "tiers": ["tier-1-complete"],
                    "status": "planned",
                    "parameter_count": 2_000_000,
                },
            ]
        }
    )
    custom = PeriodicTable.from_catalog(catalog)
    symbols = [e.symbol for e in custom.elements()]
    assert len(set(symbols)) == 2
    assert custom.elements()[0].group_key == "language"
    assert custom.elements()[1].period == 3
    assert group_of(catalog.list()[1])[1] == "media"


REAL_ELEMENT_NAMES = {
    "hydrogen", "helium", "lithium", "beryllium", "boron", "carbon",
    "nitrogen", "oxygen", "fluorine", "neon", "sodium", "magnesium",
    "aluminium", "silicon", "phosphorus", "sulfur", "chlorine", "argon",
    "potassium", "calcium", "scandium", "titanium", "vanadium",
    "chromium", "manganese", "iron", "cobalt", "nickel", "copper",
    "zinc", "gallium", "germanium", "arsenic", "selenium", "bromine",
    "krypton", "rubidium", "strontium", "yttrium", "zirconium",
    "niobium", "molybdenum", "technetium", "ruthenium", "rhodium",
    "palladium", "silver", "cadmium", "indium", "tin", "antimony",
    "tellurium", "iodine", "xenon", "caesium", "barium", "lanthanum",
    "cerium", "praseodymium", "neodymium", "promethium", "samarium",
    "europium", "gadolinium", "terbium", "dysprosium", "holmium",
    "erbium", "thulium", "ytterbium", "lutetium", "hafnium", "tantalum",
    "tungsten", "rhenium", "osmium", "iridium", "platinum", "gold",
    "mercury", "thallium", "lead", "bismuth", "polonium", "astatine",
    "radon", "francium", "radium", "actinium", "thorium", "protactinium",
    "uranium", "neptunium", "plutonium", "americium", "curium",
    "berkelium", "californium", "einsteinium", "fermium", "mendelevium",
    "nobelium", "lawrencium", "rutherfordium", "dubnium", "seaborgium",
    "bohrium", "hassium", "meitnerium", "darmstadtium", "roentgenium",
    "copernicium", "nihonium", "flerovium", "moscovium", "livermorium",
    "tennessine", "oganesson",
}
REAL_ELEMENT_SYMBOLS = {
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg",
    "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr",
    "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br",
    "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd",
    "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La",
    "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er",
    "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au",
    "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md",
    "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
}


def test_element_names_unique_and_no_real_element_clash(table):
    names = [e.element_name for e in table.elements()]
    assert len(set(names)) == 19
    for element in table.elements():
        assert element.element_name.lower() not in REAL_ELEMENT_NAMES
        assert element.symbol not in REAL_ELEMENT_SYMBOLS
        assert element.meaning
        # Symbol is derived from the element name.
        assert element.symbol[0] == element.element_name[0]


def test_element_names_tied_to_work(table):
    assert table.by_symbol("Gv").element_name == "Gravium"
    assert table.by_symbol("Sv").element_name == "Sarvium"
    assert table.by_symbol("Rk").element_name == "Rakshium"
    assert table.by_symbol("Su").element_name == "Surium"
