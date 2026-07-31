import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _markdown_table(df: pd.DataFrame) -> list[str]:
    """Render a DataFrame as GitHub-flavoured markdown rows.

    Hand-rolled rather than ``DataFrame.to_markdown`` so the report does not
    pull in ``tabulate`` as a runtime dependency.
    """
    def fmt(value: Any) -> str:
        if isinstance(value, float | np.floating):
            return f"{value:,.4f}"
        return str(value)

    header = f"| {' | '.join(str(c) for c in df.columns)} |"
    divider = f"|{'---|' * len(df.columns)}"
    rows = [f"| {' | '.join(fmt(v) for v in row)} |" for row in df.itertuples(index=False)]
    return [header, divider, *rows]


def _strip_leading_heading(content: str) -> str:
    """Drop a section body's own ``## Title`` line.

    Each ``add_*_section`` builder prepends a heading for standalone use, but
    ``write_report`` emits its own numbered heading -- without this the report
    shows every title twice.
    """
    lines = content.split("\n")
    first = next((i for i, ln in enumerate(lines) if ln.strip()), None)
    if first is not None and lines[first].lstrip().startswith("## "):
        lines = lines[first + 1:]
    return "\n".join(lines).lstrip("\n")


class ValidationReport:
    def __init__(self, config: dict):
        self.config = config
        self.sections: list[dict[str, str]] = []
        self.metrics_json: dict[str, Any] = {
            "report_generated": datetime.now().isoformat(),
            "model": {},
            "pd": {},
            "lgd": {},
            "ead": {},
            "ecl": {},
            "macro": {},
            "stability": {},
        }
        self._oot_flags: list[str] = []

    def add_section(self, title: str, content: str) -> None:
        self.sections.append({"title": title, "content": content})
        logger.debug("Added section: %s", title)

    def add_pd_section(
        self,
        metrics: dict[str, Any],
        feature_importance: pd.DataFrame | None = None,
    ) -> None:
        lines = ["## PD Model Performance", ""]

        if "roc_auc" in metrics:
            lines.append(f"- **ROC AUC:** {metrics['roc_auc']:.4f}")
            self.metrics_json["pd"]["roc_auc"] = metrics["roc_auc"]
        if "gini" in metrics:
            lines.append(f"- **Gini Coefficient:** {metrics['gini']:.4f}")
            self.metrics_json["pd"]["gini"] = metrics["gini"]
        if "ks" in metrics:
            lines.append(f"- **KS Statistic:** {metrics['ks']:.4f}")
            self.metrics_json["pd"]["ks"] = metrics["ks"]
        if "brier_score" in metrics:
            lines.append(f"- **Brier Score:** {metrics['brier_score']:.6f}")
            self.metrics_json["pd"]["brier_score"] = metrics["brier_score"]

        if "precision_recall_f1" in metrics:
            prf = metrics["precision_recall_f1"]
            lines.append(f"- **Precision:** {prf.get('precision', 0):.4f}")
            lines.append(f"- **Recall:** {prf.get('recall', 0):.4f}")
            lines.append(f"- **F1 Score:** {prf.get('f1', 0):.4f}")

        if "confusion_matrix" in metrics:
            cm = metrics["confusion_matrix"]
            lines.append("")
            lines.append("### Confusion Matrix")
            lines.append("")
            lines.append("| | Predicted Non-Default | Predicted Default |")
            lines.append("|---|---|---|")
            lines.append(f"| **Actual Non-Default** | {cm.get('tn', 0)} | {cm.get('fp', 0)} |")
            lines.append(f"| **Actual Default** | {cm.get('fn', 0)} | {cm.get('tp', 0)} |")

        if feature_importance is not None and not feature_importance.empty:
            lines.append("")
            lines.append("### Top 10 Feature Importance")
            lines.append("")
            lines.append("| Feature | Importance |")
            lines.append("|---|---|")
            top_feat = feature_importance.head(10)
            for _, row in top_feat.iterrows():
                feat_name = row.get("feature", row.get("name", "unknown"))
                feat_imp = row.get("importance", row.get("value", 0))
                lines.append(f"| {feat_name} | {feat_imp:.4f} |")

        lines.append("")
        self.add_section("PD Model Performance", "\n".join(lines))

    def add_lgd_section(
        self,
        metrics: dict[str, Any],
        distribution_plot: str | None = None,
    ) -> None:
        lines = ["## LGD Model Performance", ""]

        if "mae" in metrics:
            lines.append(f"- **Mean Absolute Error (MAE):** {metrics['mae']:.4f}")
            self.metrics_json["lgd"]["mae"] = metrics["mae"]
        if "r_squared" in metrics:
            lines.append(f"- **R²:** {metrics['r_squared']:.4f}")
            self.metrics_json["lgd"]["r_squared"] = metrics["r_squared"]
        if "rmse" in metrics:
            lines.append(f"- **RMSE:** {metrics['rmse']:.4f}")
            self.metrics_json["lgd"]["rmse"] = metrics["rmse"]

        if distribution_plot:
            lines.append("")
            lines.append(f"![LGD Distribution]({distribution_plot})")

        lines.append("")
        self.add_section("LGD Model Performance", "\n".join(lines))

    def add_ead_section(self, metrics: dict[str, Any]) -> None:
        lines = ["## EAD Model Performance", ""]

        if "mae" in metrics:
            lines.append(f"- **Mean Absolute Error (MAE):** {metrics['mae']:.4f}")
            self.metrics_json["ead"]["mae"] = metrics["mae"]
        if "r_squared" in metrics:
            lines.append(f"- **R²:** {metrics['r_squared']:.4f}")
            self.metrics_json["ead"]["r_squared"] = metrics["r_squared"]
        if "ccf_mean" in metrics:
            lines.append(f"- **Mean CCF:** {metrics['ccf_mean']:.4f}")
            self.metrics_json["ead"]["ccf_mean"] = metrics["ccf_mean"]
        if "ccf_median" in metrics:
            lines.append(f"- **Median CCF:** {metrics['ccf_median']:.4f}")
            self.metrics_json["ead"]["ccf_median"] = metrics["ccf_median"]

        lines.append("")
        self.add_section("EAD Model Performance", "\n".join(lines))

    def add_ecl_section(
        self,
        ecl_results: dict[str, Any],
        staging_summary: pd.DataFrame | None = None,
    ) -> None:
        lines = ["## ECL Results and Staging", ""]

        total_ecl = ecl_results.get("total_ecl", ecl_results.get("total", 0))
        lines.append(f"- **Total ECL:** {total_ecl:,.2f}")
        self.metrics_json["ecl"]["total_ecl"] = total_ecl

        if "stage1_ecl" in ecl_results:
            lines.append(f"- **Stage 1 (12-month) ECL:** {ecl_results['stage1_ecl']:,.2f}")
            self.metrics_json["ecl"]["stage1_ecl"] = ecl_results["stage1_ecl"]
        if "stage2_ecl" in ecl_results:
            lines.append(f"- **Stage 2 (Lifetime) ECL:** {ecl_results['stage2_ecl']:,.2f}")
            self.metrics_json["ecl"]["stage2_ecl"] = ecl_results["stage2_ecl"]
        if "stage3_ecl" in ecl_results:
            lines.append(f"- **Stage 3 (Default) ECL:** {ecl_results['stage3_ecl']:,.2f}")
            self.metrics_json["ecl"]["stage3_ecl"] = ecl_results["stage3_ecl"]

        if staging_summary is not None and not staging_summary.empty:
            lines.append("")
            lines.append("### Staging Summary")
            lines.append("")
            lines.extend(_markdown_table(staging_summary))
            staging_counts = staging_summary.to_dict(orient="records")
            self.metrics_json["ecl"]["staging_summary"] = staging_counts

        lines.append("")
        self.add_section("ECL Results and Staging", "\n".join(lines))

    def add_macro_section(self, scenario_multipliers: dict[str, dict[str, float]]) -> None:
        lines = ["## Macroeconomic Overlay", ""]
        lines.append("### Scenario PD Multipliers")
        lines.append("")
        lines.append("| Segment | Scenario | Multiplier |")
        lines.append("|---|---|---|")
        for segment, multipliers in scenario_multipliers.items():
            first = True
            for scenario, mult in multipliers.items():
                seg_display = segment if first else ""
                lines.append(f"| {seg_display} | {scenario} | {mult:.4f} |")
                first = False

        weights = self.config.get("macro_scenarios", {}).get("weights", {})
        lines.append("")
        lines.append("### Scenario Weights")
        lines.append("")
        for scenario, weight in weights.items():
            lines.append(f"- **{scenario}:** {weight:.0%}")

        self.metrics_json["macro"]["scenario_multipliers"] = scenario_multipliers
        self.metrics_json["macro"]["weights"] = weights

        lines.append("")
        self.add_section("Macroeconomic Overlay", "\n".join(lines))

    def add_limitations_section(self, extra: list[str] | None = None) -> None:
        """Write the standing limitations, plus any raised during this run.

        *extra* carries run-specific caveats (a missing macro series, a synthetic
        LGD target, an unusable OOT split). These belong in the report rather
        than only in the logs, since the report is what a reviewer reads.
        """
        lines = [
            "## Assumptions and Limitations",
            "",
            "1. **Stationarity Assumption**: The PD model assumes that the relationship",
            "   between risk factors and default remains stable over time. Structural",
            "   breaks in the economy or lending practices may reduce predictive accuracy.",
            "",
            "2. **Macro Projection Uncertainty**: Scenario projections rely on",
            "   expert judgment and historical patterns. Actual macroeconomic outcomes",
            "   may diverge significantly from projected paths.",
            "",
            "3. **Data Limitations**: Historical data may not capture tail-risk events",
            "   or unprecedented economic conditions (e.g., black-swan events).",
            "   Model performance during crises may differ from backtested results.",
            "",
            "4. **Concentration Risk**: Portfolio-level ECL aggregates may mask",
            "   concentration risk in specific segments or geographies.",
            "",
            "5. **LGD Model Constraints**: LGD estimates are based on historical",
            "   recovery rates which may not reflect future recovery environments,",
            "   particularly during systemic downturns.",
            "",
            "6. **EAD Model Uncertainty**: CCF estimates assume stable draw-down",
            "   behaviour; facility-level limits and utilisation may change rapidly",
            "   under stress.",
            "",
            "7. **Staging Judgement**: SICR criteria and PD-multiplier thresholds",
            "   involve management judgement and may require recalibration over time.",
            "",
            "8. **Model Risk**: All quantitative models carry inherent model risk.",
            "   Regular monitoring, benchmarking, and independent validation are",
            "   required to ensure ongoing appropriateness.",
            "",
        ]

        if extra:
            lines.append("### Limitations Raised by This Run")
            lines.append("")
            for i, item in enumerate(extra, start=9):
                lines.append(f"{i}. {item}")
                lines.append("")
            self.metrics_json["stability"]["run_limitations"] = list(extra)

        self.add_section("Assumptions and Limitations", "\n".join(lines))

    def add_signoff_section(self) -> None:
        lines = [
            "## Model Sign-off Checklist",
            "",
            "| # | Check Item | Status | Comment |",
            "|---|---|---|---|",
            "| 1 | Model documentation complete and version-controlled | ☐ | |",
            "| 2 | Data quality checks passed | ☐ | |",
            "| 3 | Feature engineering (WoE, ratios) validated | ☐ | |",
            "| 4 | PD model discrimination meets threshold (AUC ≥ 0.70) | ☐ | |",
            "| 5 | PD model calibration acceptable | ☐ | |",
            "| 6 | LGD model performance meets threshold (MAE ≤ 0.15) | ☐ | |",
            "| 7 | EAD model performance meets threshold | ☐ | |",
            "| 8 | Macro scenario projections reviewed and approved | ☐ | |",
            "| 9 | Staging rules align with IFRS 9 requirements | ☐ | |",
            "| 10 | ECL calculations verified end-to-end | ☐ | |",
            "| 11 | OOT stability assessment completed | ☐ | |",
            "| 12 | Limitations documented | ☐ | |",
            "",
            "**Model Owner:** ____________________",
            "",
            f"**Date:** {datetime.now().strftime('%Y-%m-%d')}",
            "",
            "**Approver:** ____________________",
            "",
        ]
        self.add_section("Model Sign-off Checklist", "\n".join(lines))

    def check_oot_stability(
        self,
        test_metrics: dict[str, Any],
        oot_metrics: dict[str, Any],
    ) -> list[str]:
        flags: list[str] = []
        tolerance = self.config.get("evaluation", {}).get("oot_metric_tolerance", 0.05)

        common_keys = set(test_metrics.keys()) & set(oot_metrics.keys())
        for key in common_keys:
            tv = test_metrics[key]
            ov = oot_metrics[key]
            if isinstance(tv, int | float | np.floating) and isinstance(ov, int | float | np.floating):
                if abs(tv - ov) > tolerance:
                    msg = (
                        f"OOT flag: {key} changed from {tv:.4f} (test) "
                        f"to {ov:.4f} (OOT), delta={abs(tv - ov):.4f} > {tolerance}"
                    )
                    flags.append(msg)
                    logger.warning(msg)

        self._oot_flags = flags
        self.metrics_json["stability"]["oot_flags"] = flags
        self.metrics_json["stability"]["test_metrics"] = test_metrics
        self.metrics_json["stability"]["oot_metrics"] = oot_metrics

        if flags:
            lines = ["## Stability Assessment", "", "### OOT Stability Flags", ""]
            for flag in flags:
                lines.append(f"- ⚠ {flag}")
            lines.append("")
            self.add_section("Stability Assessment", "\n".join(lines))

        return flags

    def write_report(self, path: str) -> None:
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)

        lines = [
            "# Model Validation Report",
            "",
            f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "---",
            "",
        ]

        titles = [s["title"].lower() for s in self.sections]
        has_executive = any("executive" in t for t in titles)
        has_overview = any("overview" in t or "methodology" in t for t in titles)
        has_data = any("data" in t for t in titles)

        # Boilerplate for whichever front-matter sections the caller did not
        # supply.  Bodies carry no heading of their own -- numbering is owned by
        # the single counter below, so sections can never collide.
        preamble: list[tuple[str, list[str]]] = []
        if not has_executive:
            preamble.append((
                "Executive Summary",
                [
                    "This report presents the validation results for the IFRS 9 Expected Credit Loss (ECL) model.",
                    "The model computes Probability of Default (PD), Loss Given Default (LGD), and Exposure at Default (EAD)",
                    "to derive 12-month and lifetime expected credit losses under multiple macroeconomic scenarios.",
                    "",
                    "Key findings and metric summaries are included in the sections below.",
                ],
            ))
        if not has_overview:
            preamble.append((
                "Model Overview & Methodology",
                [
                    "The ECL model follows the IFRS 9 three-stage impairment approach:",
                    "",
                    "- **Stage 1:** 12-month expected credit losses for performing accounts",
                    "- **Stage 2:** Lifetime expected credit losses for accounts with significant increase in credit risk (SICR)",
                    "- **Stage 3:** Lifetime expected credit losses for defaulted accounts",
                    "",
                    "PD estimation uses logistic regression and XGBoost with probability calibration.",
                    "LGD is modelled using beta regression and XGBoost. EAD uses Credit Conversion Factors (CCF)",
                    "estimated from historical draw-down behaviour.",
                    "",
                    "A macroeconomic overlay adjusts PD projections under Baseline, Optimistic, and Downturn scenarios",
                    "using logit-link regressions on GDP growth, unemployment rate, and interest rate.",
                ],
            ))
        if not has_data:
            preamble.append((
                "Data and Feature Engineering",
                [
                    "Model development uses consumer loan performance data with origination vintages.",
                    "Features are transformed using Weight of Evidence (WoE) binning, ratio features, and one-hot encoding.",
                    "The dataset is split by vintage into training, test, and out-of-time samples; the WoE bins,",
                    "ratio caps, and one-hot vocabulary are fitted on the training split alone.",
                ],
            ))

        # A caller-supplied executive summary leads the report; the generated
        # front matter follows it, then everything else in the order added.
        summary_sections = [s for s in self.sections if "executive" in s["title"].lower()]
        body_sections = [s for s in self.sections if "executive" not in s["title"].lower()]

        number = 1
        for section in summary_sections:
            lines.append(f"## {number}. {section['title']}")
            lines.append("")
            lines.append(_strip_leading_heading(section["content"]))
            lines.append("")
            lines.append("---")
            lines.append("")
            number += 1

        for title, body in preamble:
            lines.append(f"## {number}. {title}")
            lines.append("")
            lines.extend(body)
            lines.append("")
            lines.append("---")
            lines.append("")
            number += 1

        for section in body_sections:
            lines.append(f"## {number}. {section['title']}")
            lines.append("")
            lines.append(_strip_leading_heading(section["content"]))
            lines.append("")
            lines.append("---")
            lines.append("")
            number += 1

        with open(path_obj, "w") as f:
            f.write("\n".join(lines))
        logger.info("Validation report written to %s", path)

    def write_metrics_json(self, path: str) -> None:
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)

        def convert(obj: Any) -> Any:
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, np.floating | np.integer):
                return obj.item()
            if isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [convert(v) for v in obj]
            return obj

        serializable = convert(self.metrics_json)
        with open(path_obj, "w") as f:
            json.dump(serializable, f, indent=2, default=str)
        logger.info("Metrics JSON written to %s", path)
