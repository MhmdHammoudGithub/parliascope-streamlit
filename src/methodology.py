"""Methods and interpretation shared by the dashboard, agent and exports."""

from typing import Any

from .metrics import INTERVAL_NOTE, MIN_SAMPLE

KPI_DEFINITIONS = {
    "Speech count": "Number of speech records passing the current filters, regardless of score availability.",
    "Scored N and missing": "Count with an observed score, and the remaining filtered speech records. Missing "
    "scores are excluded from every score denominator. No neutral value is imputed.",
    "Mean and median": "Arithmetic mean and exact median of scored speeches, expressed in the metric's units.",
    "Standard deviation": "Sample standard deviation across scored speeches, expressed in the metric's units.",
    "High-arousal share": "Number of scored speeches on or above the metric's fixed threshold divided by scored N. "
    "A Wilson interval is shown for eligible samples. This is a descriptive threshold.",
    "Annual trend": "Speech-weighted arithmetic mean within a chamber, calendar year and active filter. "
    f"Comparative analyses require at least {MIN_SAMPLE} scored speeches per cell.",
    "Year-over-year change": "Difference between two means in consecutive eligible calendar years. Volatility "
    "is the sample standard deviation of the available consecutive annual changes, in score units.",
    "International index": "Annual change from each chamber's fixed baseline mean in units of that chamber's "
    "baseline speech-level standard deviation. A value of one is one within-chamber baseline SD above "
    "its own mean. The baseline uses the same topic and political-group filters as the target years.",
    "Topic adjustment": "Within each chamber, hold baseline topic shares fixed. Shares are based on scored "
    "speeches in the baseline and reference topic universe. Compare with the unweighted-by-topic speech mean "
    "of the same reference topics. Each reference topic needs at least 50 scores in the baseline and target "
    "year. Gaps retain missing topic weight rather than reweighting. Active topic filters condition the reference "
    "weights, while active political-group filters affect the annual cells only.",
    "Political-group and topic comparisons": "Report within-chamber score distributions. Exploratory group "
    "differences use mean gaps across common eligible calendar years, with equal weight per year. Group labels "
    "are source-specific and may change with time.",
    "Emotional spikes": "Screen annual means for residuals at least 3 robust SD above or below a Theil–Sen trend, "
    "using median absolute deviation and at least five eligible years. Flagging is exploratory.",
    "Sustained change": "Theil–Sen median of pairwise annual slopes. A sustained topic trend needs at least five "
    "eligible years and an absolute directional concordance of at least 0.70 among pairwise slopes.",
    "Persistence after topic adjustment": "Screen either consecutive annual changes or Theil–Sen trends on "
    "matched years and complete topic support. The adjusted change must have the same sign and retain at least "
    "half the raw magnitude. The multi-year screen also requires directional concordance of at least 0.70.",
    "Explanatory factors": "Within-chamber pairwise Pearson correlation between a score and an observed feature. "
    "Binary cues are point-biserial correlations. Fisher intervals assume independent speeches. Shared surface "
    "features, time, speech length, coverage, and transcript conventions can contribute to the relationship.",
}


def methodology(metadata: dict[str, Any], metric: str | None = None) -> dict[str, Any]:
    """Return documented methods with measurement provenance for a selected data profile."""
    profile = metadata.get("profile", "unknown")
    metrics = metadata.get("metrics", {})
    metrics = {name: {**spec, "units": spec.get("unit")} for name, spec in metrics.items()}
    competition_notes = [
        "NRC valence and arousal are word-lexicon proxies for pleasantness and activation in language. "
        "The supplied 0.5 fallback is excluded where lexical coverage is zero or unavailable.",
        "Task 1 constant-noise GloVe MIMIC scores are exploratory model estimates in training-standardized units. "
        "Only exact ID-aligned predictions are used. They are a separate measurement from NRC proxies.",
        "The competition corpus has no categorical topics or political groups. The supplied topic workbook "
        "contains possible keyword rules. These rules are not validated speech-level annotations.",
    ]
    public_notes = [
        "ParlaSent valence is the supplied expected sentiment-rating proxy. This release has neither "
        "an arousal measure nor Task 1 predictions.",
        "ParlaCAP topic fields are source annotations or classifications. Topic confidence is coverage metadata. "
        "It does not enter score calculations.",
    ]
    return {
        "profile": profile,
        "metrics": {metric: metrics[metric]} if metric is not None else metrics,
        "kpis": KPI_DEFINITIONS,
        "sources": metadata.get("sources", []),
        "attribution": metadata.get("attribution"),
        "citation": metadata.get("citation"),
        "base_years": metadata.get("base_years", []),
        "minimum_sample": MIN_SAMPLE,
        "measurement_notes": competition_notes if profile == "competition" else public_notes,
        "intervals": INTERVAL_NOTE + " Standardized and adjusted intervals also treat baseline estimates as fixed.",
        "robustness": [
            "The international index compares each chamber with itself. Language, coverage, corpus construction "
            "and sitting conventions can still affect standardized trends.",
            "Unequal speech volume appears in denominators. Years with fewer than 50 observed scores do not "
            "contribute to trends, standardized comparisons, or insights.",
            "Most profile metrics encode language or annotation, with no measurement invariance established "
            "between countries. Treat differences as differences in discourse measurements.",
            "All patterns are observational. Emotional divergence alone does not establish ideological polarization "
            "and scores cannot establish how people felt.",
        ],
        "efficiency": [
            "The application serves precomputed speech-level sufficient statistics for frequently used cells. "
            "Only exact medians, coverage, and bounded feature summaries scan selected speech-level columns.",
            "Preparation and analysis run on CPU, with no additional model inference or training in the default pipeline.",
        ],
        "warnings": metadata.get("warnings", []),
        "partial": metadata.get("partial", False),
    }
