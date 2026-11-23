"""Estimate naive and academic-performance-adjusted internship effects."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from DAG import OUTPUT_PATH as DAG_PATH
from DAG import draw_causal_dag

DATA_PATH = Path(__file__).with_name("internship_salary_data.csv")


def load_salaries_by_internship(data_path: Path) -> dict[int, list[float]]:
    """Load starting salaries and group them by internship status."""
    salaries: dict[int, list[float]] = {0: [], 1: []}

    with data_path.open(encoding="utf-8", newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            internship = int(row["internship"])
            starting_salary = float(row["starting_salary"])
            salaries[internship].append(starting_salary)

    return salaries


def sample_mean(values: list[float]) -> float:
    """Return the arithmetic sample mean of a non-empty list."""
    if not values:
        raise ValueError("Cannot compute a sample mean for an empty group.")
    return sum(values) / len(values)


def compute_adjusted_ate(data: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Apply the backdoor adjustment formula using academic performance."""
    z = "academic_performance"
    treatment = "internship"
    outcome = "starting_salary"

    probabilities = data[z].value_counts(normalize=True, sort=False).rename("P(Z=z)")
    conditional_means = data.groupby([z, treatment])[outcome].mean().unstack(treatment)

    if not {0, 1}.issubset(conditional_means.columns):
        raise ValueError("Both internship groups must occur in the dataset.")
    if conditional_means[[0, 1]].isna().any(axis=None):
        raise ValueError(
            "Each academic-performance subgroup must contain students from both "
            "internship groups (positivity assumption)."
        )

    summary = conditional_means[[0, 1]].rename(
        columns={0: "E[Y|T=0,Z=z]", 1: "E[Y|T=1,Z=z]"}
    )
    summary = summary.join(probabilities)
    summary["Subgroup effect"] = (
        summary["E[Y|T=1,Z=z]"] - summary["E[Y|T=0,Z=z]"]
    )
    summary["Weighted effect"] = summary["P(Z=z)"] * summary["Subgroup effect"]

    level_order = [level for level in ["Low", "Medium", "High"] if level in summary.index]
    summary = summary.reindex(level_order)
    adjusted_ate = float(summary["Weighted effect"].sum())
    return summary, adjusted_ate


def main() -> None:
    data = pd.read_csv(DATA_PATH)
    print("First five rows:")
    print(data.head())

    rendered_dag = draw_causal_dag(DAG_PATH)
    print(f"\nCausal DAG saved to: {rendered_dag}")

    salaries = load_salaries_by_internship(DATA_PATH)
    mean_with_internship = sample_mean(salaries[1])
    mean_without_internship = sample_mean(salaries[0])
    naive_ate = mean_with_internship - mean_without_internship

    print(
        f"Students with an internship (n={len(salaries[1])}): ${mean_with_internship:,.2f}"
    )
    print(
        f"Students without an internship (n={len(salaries[0])}): ${mean_without_internship:,.2f}"
    )
    print(f"Naive ATE estimate: ${naive_ate:,.2f}")
    print(
        "Conclusion (if interpreted causally): completing an internship increases "
        f"a student's expected starting salary by ${naive_ate:,.2f}, on average."
    )
    print(
        "Implicit assumption: internship participation is unconfounded (as-if "
        "random), so students with and without internships are comparable and "
        "there are no omitted common causes of internship participation and salary."
    )

    adjustment_summary, adjusted_ate = compute_adjusted_ate(data)
    print("\nBackdoor adjustment using Z = academic performance:")
    print(
        adjustment_summary.to_string(
            formatters={
                "E[Y|T=0,Z=z]": "${:,.2f}".format,
                "E[Y|T=1,Z=z]": "${:,.2f}".format,
                "P(Z=z)": "{:.4f}".format,
                "Subgroup effect": "${:,.2f}".format,
                "Weighted effect": "${:,.2f}".format,
            }
        )
    )
    print(f"\nAdjusted ATE: ${adjusted_ate:,.2f}")

    difference = naive_ate - adjusted_ate
    direction = "higher than" if difference > 0 else "lower than"
    print(
        f"The naive estimate is ${abs(difference):,.2f} {direction} the adjusted ATE."
    )
    print(
        "Interpretation: after adjusting for academic performance, completing an "
        f"internship is estimated to increase starting salary by ${adjusted_ate:,.2f} "
        "on average. This has a causal interpretation if the DAG is correct and "
        "conditional exchangeability, positivity, and consistency hold."
    )


if __name__ == "__main__":
    main()
