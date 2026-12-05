from gwas_pmc.config import WorkflowConfig


def test_approved_defaults_are_explicit():
    cfg = WorkflowConfig.model_validate({
        "version": 1,
        "input": {"gwas_archive": "x.tar.xz", "target_traits": ["glucose"]},
    })
    assert cfg.gwas.min_distinct_studies_per_rsid == 4
    assert cfg.gwas.p_value_max == 5e-8
    assert cfg.ncbi.search_result_limit == 30
    assert cfg.llm.extraction.concurrency == 1


def test_target_traits_are_unique_case_insensitive():
    try:
        WorkflowConfig.model_validate({
            "version": 1,
            "input": {"gwas_archive": "x", "target_traits": ["Glucose", "glucose"]},
        })
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate target traits should be rejected")


def test_secret_values_in_env_fields_are_rejected():
    import pytest
    fake_key = "0123456789abcdef0123456789abcdef0123"  # shape of an NCBI key, not a real one
    for field, value in (("email_env", "someone@example.org"), ("api_key_env", fake_key)):
        with pytest.raises(ValueError, match="environment-variable name"):
            WorkflowConfig.model_validate({"input": {"gwas_archive": "x", "target_traits": ["g"]}, "ncbi": {field: value}})


def test_targets_accept_strings_or_expert_definitions():
    cfg = WorkflowConfig.model_validate({
        "input": {"gwas_archive": "x", "target_traits": [
            "Hyperlipidemia",
            {"name": "Hypertension", "definition": "Blood pressure  levels.", "search_term": "hypertension OR blood pressure"},
        ]},
        "llm": {"extra_request_body": {"reasoning_effort": "high"},
                "classification": {"extra_request_body": {"reasoning_effort": "medium"}}},
    })
    assert cfg.input.target_names == ["Hyperlipidemia", "Hypertension"]
    assert cfg.input.target_traits[1].definition == "Blood pressure levels."
    assert cfg.input.target_traits[0].pmc_term == "Hyperlipidemia"
    assert cfg.llm.request_body_for("classification") == {"reasoning_effort": "medium"}
    assert cfg.llm.request_body_for("extraction") == {"reasoning_effort": "high"}


def test_shipped_configs_validate():
    from pathlib import Path
    from gwas_pmc.config import load_config
    for path in (Path(__file__).parents[2] / "config").glob("*.yaml"):
        load_config(path)
