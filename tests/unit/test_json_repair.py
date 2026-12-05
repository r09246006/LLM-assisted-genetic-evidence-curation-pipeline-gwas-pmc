import pytest

json_repair = pytest.importorskip("json_repair")

from gwas_pmc.llm.parsing import parse_json_with_repair


def test_json_repair_is_only_a_syntax_fallback():
    value, method = parse_json_with_repair('{"x": 1,}')
    assert value == {"x": 1}
    assert method == "json_repair"
