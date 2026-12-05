from gwas_pmc.extraction.filtering import deterministic_keep
from gwas_pmc.schemas.extraction import StudyExtraction


def extraction(status="relevant", variant_type="substitution", alleles=True):
    return StudyExtraction.model_validate({
        "rsid": "rs123",
        "topic": "glucose",
        "study_design": "gwas",
        "primary_objective": "Assess association.",
        "association_assessment": {
            "study_summary": "Summary.", "relevance_to_topic": "Direct test.", "status": status,
            "primary_test_method": "linear regression", "primary_p_value": "1e-9",
            "effect_size_measure": "beta", "effect_size_value": "0.2", "effect_size_ci": "not_reported",
            "direction_of_effect": "risk_increasing", "strength_of_effect": "weak",
            "multiple_testing_correction": "genome_wide_threshold",
            "replication": {"replicated": "no", "replication_description": "No independent replication."},
            "variant_type": variant_type, "reference_allele": "G", "alternative_allele": "A",
            "allele_details": ([{"allele": "A", "role": "alternative", "biological_or_phenotypic_effect": "Higher glucose beta 0.2.", "patient_friendly_explanation": "A was associated with higher glucose."}] if alleles else []),
            "main_result_quote": None,
        },
        "methods_and_population": {
            "total_sample_size": 1000, "num_cases": None, "num_controls": None,
            "population_description": "Adult participants.", "ancestry": ["not_reported"],
            "recruitment_setting": "biobank", "phenotype_definition": "Measured glucose.",
            "covariates_adjusted_for": ["age", "sex"], "gene_environment_factors_mentioned": "no",
            "gene_environment_summary": "None discussed.",
        },
        "clinical_relevance": {
            "clinical_significance": "minimal", "clinical_significance_explanation": "No clinical use claimed.",
            "absolute_risk_information": "not_reported", "guideline_or_clinical_use_mentioned": "no",
            "guideline_details": "not_reported", "impact_on_management": {"described": "no", "description": "no clinical recommendations given"},
        },
        "quality_and_bias": {
            "main_limitations_reported": ["Single cohort."], "limitations_acknowledged": "yes",
            "sample_size_adequacy": "large", "risk_of_bias_overall": "unclear",
            "funding_sources": "not_reported", "conflicts_of_interest_present": "not_reported",
            "conflicts_of_interest_summary": "not_reported",
        },
        "patient_education_suitability": {
            "suitability_rating": "use_with_caution", "suitability_rationale": "Single association study.",
            "risk_communication_quality": "acceptable", "risk_communication_examples": [],
            "recommended_use_in_patient_material": "careful_explanation_needed",
        },
        "notes_for_human_reviewer": None,
    })


def test_filter_is_exact_three_predicates():
    keep, predicates = deterministic_keep(extraction())
    assert keep and all(predicates.values())
    assert deterministic_keep(extraction(status="indirectly_related"))[0] is False
    assert deterministic_keep(extraction(variant_type="deletion"))[0] is False
    assert deterministic_keep(extraction(alleles=False))[0] is False
