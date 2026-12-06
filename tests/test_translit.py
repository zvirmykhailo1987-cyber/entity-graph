# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
import pytest

from entitygraph.translit import block_keys, detect_script_lang, name_key, skeleton, to_latin


def test_national_standard_word_initial_forms():
    assert to_latin("Юлія Яремчук", "uk") == "Yuliia Yaremchuk"
    assert to_latin("Їжакевич", "uk") == "Yizhakevych"


@pytest.mark.parametrize("variants", [
    ["Київ", "Киев", "Kyiv", "Kiev", "Kijów", "Києві", "Kijowie", "Киеве"],
    ["Харків", "Харьков", "Kharkiv", "Kharkov", "Charków", "Charkowie"],
    ["Ткачук", "Tkachuk", "Tkaczuk"],
    ["Миколаїв", "Mikołajów", "Mykolaiv", "Миколаєві"],
])
def test_spellings_across_schemes_share_a_block(variants):
    keys = [block_keys(v) for v in variants]
    common = set.intersection(*keys)
    assert common, keys


def test_different_names_do_not_share_a_block():
    assert not block_keys("Львів") & block_keys("Харків")
    assert not block_keys("Ткачук") & block_keys("Гнатюк")


def test_script_detection_and_keys():
    assert detect_script_lang("Їжак") == "uk"
    assert detect_script_lang("Объём") == "ru"
    assert name_key("  Gdańsk!! ") == "gdansk"
    assert skeleton("Odessa") == skeleton("Odesa")
