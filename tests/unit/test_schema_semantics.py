import copy

import pytest
from pydantic import ValidationError

from gwas_pmc.llm.parsing import ModelOutputError, validate_extraction_semantics
from test_filtering import extraction


def test_normalized_list_fields_reject_historical_string_types():
    data = extraction().model_dump(mode="json")
    bad = copy.deepcopy(data)
    bad["quality_and_bias"]["main_limitations_reported"] = "- one limitation"
    with pytest.raises(ValidationError):
        type(extraction()).model_validate(bad)

    bad = copy.deepcopy(data)
    bad["patient_education_suitability"]["risk_communication_examples"] = "example"
    with pytest.raises(ValidationError):
        type(extraction()).model_validate(bad)


def test_quote_is_not_a_retry_condition_but_rsid_and_topic_are():
    item = extraction()
    item.association_assessment.main_result_quote = "This sentence is absent."
    validate_extraction_semantics(item, rsid="rs123", topic="glucose", article_text="Different text.")
    with pytest.raises(ModelOutputError):
        validate_extraction_semantics(item, rsid="rs999", topic="glucose")
    with pytest.raises(ModelOutputError):
        validate_extraction_semantics(item, rsid="rs123", topic="lipids")
