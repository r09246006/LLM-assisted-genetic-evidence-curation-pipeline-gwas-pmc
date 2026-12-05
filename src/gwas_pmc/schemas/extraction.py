from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


SCHEMA_VERSION = "study_extraction.v1"

Allele = Literal["A", "T", "C", "G"]


class Replication(StrictModel):
    replicated: Literal["yes", "no", "unclear"]
    replication_description: str = Field(min_length=1)


class AlleleDetail(StrictModel):
    allele: Allele
    role: Literal["reference", "alternative", "unspecified"]
    biological_or_phenotypic_effect: str | None
    patient_friendly_explanation: str | None


class AssociationAssessment(StrictModel):
    study_summary: str = Field(min_length=1)
    relevance_to_topic: str = Field(min_length=1)
    status: Literal["relevant", "indirectly_related", "none"]
    primary_test_method: str = Field(min_length=1)
    primary_p_value: str = Field(min_length=1)
    effect_size_measure: Literal[
        "odds_ratio", "relative_risk", "hazard_ratio", "beta", "mean_difference", "not_reported"
    ]
    effect_size_value: str = Field(min_length=1)
    effect_size_ci: str = Field(min_length=1)
    direction_of_effect: Literal["risk_increasing", "protective", "no_association", "mixed", "unclear"]
    strength_of_effect: Literal["none", "weak", "moderate", "strong"]
    multiple_testing_correction: Literal["bonferroni", "fdr", "genome_wide_threshold", "none", "not_clear"]
    replication: Replication
    variant_type: Literal["substitution", "insertion", "deletion", "complex", "unclear"]
    reference_allele: Allele | Literal["not_reported"]
    alternative_allele: Allele | Literal["not_reported"]
    allele_details: list[AlleleDetail]
    main_result_quote: str | None


class MethodsAndPopulation(StrictModel):
    total_sample_size: int | None = Field(default=None, ge=0)
    num_cases: int | None = Field(default=None, ge=0)
    num_controls: int | None = Field(default=None, ge=0)
    population_description: str = Field(min_length=1)
    ancestry: list[
        Literal["european", "east_asian", "african", "latino", "south_asian", "other", "not_reported"]
    ] = Field(min_length=1)
    recruitment_setting: Literal[
        "community", "primary_care", "hospital_secondary", "tertiary_center", "biobank", "mixed", "not_reported"
    ]
    phenotype_definition: str = Field(min_length=1)
    covariates_adjusted_for: list[str] = Field(min_length=1)
    gene_environment_factors_mentioned: Literal["yes", "no"]
    gene_environment_summary: str = Field(min_length=1)

    @model_validator(mode="after")
    def not_reported_is_exclusive(self) -> "MethodsAndPopulation":
        if "not_reported" in self.ancestry and len(self.ancestry) != 1:
            raise ValueError("ancestry 'not_reported' must be the only value")
        if "not_reported" in self.covariates_adjusted_for and len(self.covariates_adjusted_for) != 1:
            raise ValueError("covariates 'not_reported' must be the only value")
        return self


class ImpactOnManagement(StrictModel):
    described: Literal["yes", "no"]
    description: str = Field(min_length=1)


class ClinicalRelevance(StrictModel):
    clinical_significance: Literal["none", "minimal", "moderate", "high"]
    clinical_significance_explanation: str = Field(min_length=1)
    absolute_risk_information: str = Field(min_length=1)
    guideline_or_clinical_use_mentioned: Literal["yes", "no"]
    guideline_details: str = Field(min_length=1)
    impact_on_management: ImpactOnManagement


class QualityAndBias(StrictModel):
    main_limitations_reported: list[str]
    limitations_acknowledged: Literal["yes", "partially", "no"]
    sample_size_adequacy: Literal["small", "moderate", "large", "unclear"]
    risk_of_bias_overall: Literal["low", "some_concerns", "high", "unclear"]
    funding_sources: str = Field(min_length=1)
    conflicts_of_interest_present: Literal["yes", "no", "not_reported"]
    conflicts_of_interest_summary: str = Field(min_length=1)


class PatientEducationSuitability(StrictModel):
    suitability_rating: Literal[
        "unsuitable", "use_with_caution", "suitable_as_supporting_evidence", "suitable_as_primary_source"
    ]
    suitability_rationale: str = Field(min_length=1)
    risk_communication_quality: Literal["poor", "acceptable", "good"]
    risk_communication_examples: list[str]
    recommended_use_in_patient_material: Literal[
        "ignore", "background_only", "careful_explanation_needed", "can_be_quoted_with_simplification"
    ]


class StudyExtraction(StrictModel):
    rsid: str = Field(pattern=r"^rs[1-9][0-9]*$")
    topic: str = Field(min_length=1)
    study_design: Literal[
        "gwas",
        "candidate_gene_association",
        "cohort",
        "case_control",
        "randomized_trial",
        "meta_analysis",
        "review",
        "functional_study",
        "mendelian_randomization",
        "phewas",
        "exome_wide_association",
        "other",
    ]
    primary_objective: str = Field(min_length=1)
    association_assessment: AssociationAssessment
    methods_and_population: MethodsAndPopulation
    clinical_relevance: ClinicalRelevance
    quality_and_bias: QualityAndBias
    patient_education_suitability: PatientEducationSuitability
    notes_for_human_reviewer: str | None = None
