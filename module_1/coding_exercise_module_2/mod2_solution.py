"""Questions 1 through 7 of the Module 2 coding exercise.

Run from the project root with:
    uv run python coding_exercise_module_2/mod2_solution.py
"""

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


MODULE_DIR = Path(__file__).resolve().parent
DATA_PATH = MODULE_DIR / "EV_Miles.csv"
PDF_PATH = MODULE_DIR / "module2_solution.pdf"
CONTINUOUS_COLUMNS = (
    "age",
    "last_year_income",
    "gas_price",
    "miles_driven",
    "fixed_expenses",
)
BINARY_COLUMNS = ("gender", "urban_rural", "owns_ev")
EXPECTED_COLUMNS = set(CONTINUOUS_COLUMNS + BINARY_COLUMNS)
Q3_INTERPRETATION = (
    "In this sample, EV owners drove more miles per year on average than non-owners. "
    "This is an observed association, not an estimate of the causal effect of EV ownership."
)
Q3_BIAS = (
    "Income, age, urban or rural residence, and gas prices could affect both "
    "EV ownership and driving. Unmeasured factors such as commuting distance, "
    "prior driving habits, household vehicle access, and charging availability could "
    "also differ between the groups. People who expect to drive more may be more "
    "likely to choose an EV."
)

# Each model keeps all the predictors introduced in earlier rows.
Q4_MODEL_STEPS = (
    (("owns_ev",), "Checks the calculation against Q3. With an intercept, the EV "
     "coefficient equals the raw difference in group means."),
    (("last_year_income",), "Shows how the EV coefficient changes when comparing "
     "people with the same previous-year income."),
    (("age", "gender", "urban_rural"), "Adds demographics and residence, which "
     "could influence both vehicle choice and driving."),
    (("gas_price",), "Examines whether accounting for gasoline prices changes "
     "the estimated mileage difference."),
    (("fixed_expenses",), "Examines current-year expenses separately because EV "
     "ownership itself could affect some expenses, such as insurance."),
)
CANDIDATE_CONTROLS = {
    "age": "age", "gender": "gender", "urban_rural": "residence",
    "last_year_income": "income", "gas_price": "gas price", "fixed_expenses": "expenses",
}


def load_and_check_data() -> pd.DataFrame:
    """Question 1: load the CSV and check its basic structure."""
    data = pd.read_csv(DATA_PATH)
    missing_columns = EXPECTED_COLUMNS.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Missing expected columns: {sorted(missing_columns)}")

    print("QUESTION 1 — LOAD AND CHECK THE DATA")
    print(f"Source: {DATA_PATH}")
    print(f"Rows: {len(data):,}; columns: {len(data.columns)}")
    print("\nColumn types:")
    print(data.dtypes.to_string())
    print("\nMissing values:")
    print(data.isna().sum().to_string())
    print(f"\nIdentical rows: {data.duplicated().sum():,}")

    nonnumeric = [
        column
        for column in EXPECTED_COLUMNS
        if not pd.api.types.is_numeric_dtype(data[column])
    ]
    if nonnumeric:
        raise TypeError(f"Expected numeric columns: {sorted(nonnumeric)}")

    invalid_binary = {
        column: sorted(set(data[column].dropna().unique()) - {0, 1})
        for column in BINARY_COLUMNS
    }
    invalid_binary = {column: values for column, values in invalid_binary.items() if values}
    if invalid_binary:
        raise ValueError(f"Invalid binary values: {invalid_binary}")
    print("Binary columns: only 0 and 1 observed")
    return data


def save_continuous_plots(data: pd.DataFrame) -> Path:
    """Save one histogram for each continuous variable."""
    figure, axes = plt.subplots(3, 2, figsize=(13, 12))
    for axis, column in zip(axes.flat, CONTINUOUS_COLUMNS):
        bin_options = {"discrete": True} if column == "age" else {"bins": 40}
        sns.histplot(data=data, x=column, ax=axis, color="#3972a3", **bin_options)
        axis.set_title(column.replace("_", " ").title())
        axis.set_ylabel("People")
    axes.flat[-1].set_visible(False)
    figure.suptitle("Module 2 — continuous variable distributions", fontsize=16)
    figure.tight_layout()
    output_path = MODULE_DIR / "mod2_eda_continuous.png"
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def save_binary_plots(data: pd.DataFrame) -> Path:
    """Save count plots for the three binary variables."""
    labels = {
        "gender": ("Male", "Female"),
        "urban_rural": ("Urban", "Rural"),
        "owns_ev": ("No EV", "EV"),
    }
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, column in zip(axes, BINARY_COLUMNS):
        sns.countplot(data=data, x=column, order=[0, 1], ax=axis, color="#3972a3")
        axis.set_title("Owns EV" if column == "owns_ev" else column.replace("_", " ").title())
        axis.set_xticks([0, 1], labels[column])
        axis.set_xlabel("")
        axis.set_ylabel("People")
        axis.set_ylim(0, data[column].value_counts().max() * 1.15)
        for bars in axis.containers:
            axis.bar_label(bars, fmt="{:,.0f}", padding=3)
    figure.suptitle("Module 2 — binary variable counts", fontsize=16)
    figure.tight_layout()
    output_path = MODULE_DIR / "mod2_eda_binary.png"
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def mileage_bin_counts(data: pd.DataFrame) -> list[tuple[str, int]]:
    mileage = data["miles_driven"]
    lower, upper = float(mileage.min()), float(mileage.max())
    edges = [lower + (upper - lower) * index / 10 for index in range(11)]
    counts = pd.cut(mileage, bins=edges, include_lowest=True).value_counts(sort=False)
    return [
        (f"{edges[index]:,.1f} to {edges[index + 1]:,.1f}", int(count))
        for index, count in enumerate(counts)
    ]


def explore_data(data: pd.DataFrame) -> tuple[Path, Path]:
    """Question 2: summarize individual variables, without group comparisons."""
    print("\nQUESTION 2 — EXPLORE THE DATA")
    print("\nContinuous-variable summary:")
    print(data[list(CONTINUOUS_COLUMNS)].describe().T.round(2).to_string())

    print("\nBinary-variable counts (coding: gender 0=male, 1=female; "
          "urban_rural 0=urban, 1=rural; owns_ev 0=no, 1=yes):")
    for column in BINARY_COLUMNS:
        print(f"\n{column}:")
        print(data[column].value_counts(dropna=False).sort_index().to_string())

    print("\nMiles-driven distribution (10 equal-width bins):")
    for interval, count in mileage_bin_counts(data):
        print(f"{interval}: {count:,}")

    sns.set_theme(style="whitegrid")
    continuous_plot = save_continuous_plots(data)
    binary_plot = save_binary_plots(data)
    print("\nSeaborn plots saved:")
    print(continuous_plot)
    print(binary_plot)
    return continuous_plot, binary_plot


def answer_question_3(data: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Compare group means without giving the difference a causal interpretation."""
    group_stats = data.groupby("owns_ev")["miles_driven"].agg(["count", "mean"])
    difference = float(group_stats.loc[1, "mean"] - group_stats.loc[0, "mean"])

    print("\nQUESTION 3 — EV OWNERS VERSUS NON-OWNERS")
    print(f"Non-owners (owns_ev=0): n={group_stats.loc[0, 'count']:,}; "
          f"mean={group_stats.loc[0, 'mean']:,.2f} miles/year")
    print(f"EV owners  (owns_ev=1): n={group_stats.loc[1, 'count']:,}; "
          f"mean={group_stats.loc[1, 'mean']:,.2f} miles/year")
    print(f"Difference (owners - non-owners): {difference:+,.2f} miles/year")
    print(Q3_INTERPRETATION)
    print("The average treatment effect cannot be identified from this raw difference: "
          "no random assignment or equivalent identification strategy is described, "
          "and the groups may differ in other ways.")
    print("Plausible sources of bias: " + Q3_BIAS)
    return group_stats, difference


def eda_relationships(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    correlations = data.corr(method="pearson")
    income_by_ev = data.groupby("owns_ev")["last_year_income"].agg(["count", "mean"])
    print("\nPrevious-year income by EV ownership")
    print(income_by_ev.to_string(float_format="{:,.2f}".format))
    return correlations, income_by_ev


def save_correlation_heatmap(correlations: pd.DataFrame) -> Path:
    labels = {
        "age": "Age", "gender": "Gender", "urban_rural": "Rural residence",
        "last_year_income": "Previous-year income", "gas_price": "Gas price",
        "owns_ev": "EV ownership", "miles_driven": "Annual miles",
        "fixed_expenses": "Fixed expenses",
    }
    matrix = correlations.rename(index=labels, columns=labels)
    fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    sns.heatmap(
        matrix, ax=ax, annot=True, fmt="z.2f", annot_kws={"fontsize": 11},
        cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True,
        linewidths=0.5, linecolor="white",
        cbar_kws={"label": "Pearson correlation (r)", "ticks": [-1, -0.5, 0, 0.5, 1],
                  "shrink": 0.8},
    )
    plt.setp(ax.get_xticklabels(), rotation=38, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="both", labelsize=11, length=0)
    output_path = MODULE_DIR / "mod2_eda_correlation_heatmap.png"
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    print(f"Question 2 correlation heatmap saved to {output_path}")
    return output_path


def answer_question_4(data: pd.DataFrame) -> pd.DataFrame:
    """Fit five nested OLS models on the same people and compare the EV coefficients."""
    y = data["miles_driven"]
    X = data.drop(columns="miles_driven").copy()
    continuous_predictors = ["last_year_income", "age", "gas_price", "fixed_expenses"]
    X[continuous_predictors] = StandardScaler().fit_transform(X[continuous_predictors])

    predictors = []
    rows = []
    for model_number, (added, reason) in enumerate(Q4_MODEL_STEPS, start=1):
        predictors.extend(added)
        design = X[predictors]
        model = LinearRegression().fit(design, y)
        ev_index = design.columns.get_loc("owns_ev")
        rows.append({
            "Model": model_number,
            "Predictors added": ", ".join(added),
            "Rationale": reason,
            "EV coefficient": model.coef_[ev_index],
            "R²": model.score(design, y),
        })
    results = pd.DataFrame(rows).set_index("Model")
    results["Change"] = results["EV coefficient"].diff()
    print("\nQUESTION 4 — LINEAR REGRESSIONS OF ANNUAL MILES")
    print(results[["Predictors added", "EV coefficient", "Change", "R²"]].to_string(
        formatters={"EV coefficient": "{:+.2f}".format, "Change": "{:+.2f}".format,
                    "R²": "{:.4f}".format}, na_rep="—",
    ))
    return results


def control_model(controls):
    """Select the specified predictors and learn their scaling during fitting."""
    continuous = [name for name in controls if name in CONTINUOUS_COLUMNS]
    binary = ["owns_ev", *(name for name in controls if name in BINARY_COLUMNS)]
    select_and_scale = ColumnTransformer([
        ("continuous", StandardScaler(), continuous),
        ("binary", "passthrough", binary),
    ], verbose_feature_names_out=False)
    return make_pipeline(select_and_scale, LinearRegression())


def compare_control_sets(data: pd.DataFrame, n_controls: int) -> tuple[pd.DataFrame, float, float]:
    """Compare all subsets of the requested size using the same seeded folds."""
    X = data[["owns_ev", *CANDIDATE_CONTROLS]]
    y = data["miles_driven"]
    folds = list(KFold(n_splits=5, shuffle=True, random_state=3).split(X))
    rows = []
    for controls in combinations(CANDIDATE_CONTROLS, n_controls):
        scores = cross_validate(control_model(controls), X, y, cv=folds,
                                scoring={"mse": "neg_mean_squared_error", "r2": "r2"},
                                error_score="raise")
        # scikit-learn negates losses so that higher scores are better.
        fold_mses = -scores["test_mse"]
        rows.append({
            "controls": controls, "mean_mse": fold_mses.mean(),
            "mean_test_r2": scores["test_r2"].mean(),
            **{f"fold_{i}": mse for i, mse in enumerate(fold_mses, 1)},
        })
    ranking = pd.DataFrame(rows).sort_values("mean_mse", ignore_index=True)
    best = ranking.iloc[0]
    model = control_model(best["controls"]).fit(X, y)
    coefficients = pd.Series(model[-1].coef_, index=model[0].get_feature_names_out())
    ev_coefficient = float(coefficients["owns_ev"])
    full_sample_r2 = model.score(X, y)

    print(f"Models with {n_controls} controls ranked by five-fold test MSE")
    print(ranking.to_string(index=False, float_format="{:,.2f}".format,
                            formatters={"mean_test_r2": "{:.6f}".format}))
    print(f"Best controls: {', '.join(best['controls'])}")
    print(f"Mean test MSE: {best['mean_mse']:,.2f} miles²")
    print(f"Full-sample owns_ev coefficient: {ev_coefficient:+.2f} miles/year")
    print(f"Mean held-out R² (five test folds): {best['mean_test_r2']:.6f}")
    print(f"Full-sample R² (refit): {full_sample_r2:.6f}")
    return ranking, ev_coefficient, full_sample_r2


def answer_question_5(data: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    print("\nQUESTION 5")
    return compare_control_sets(data, n_controls=4)


def answer_question_6(data: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    print("\nQUESTION 6")
    return compare_control_sets(data, n_controls=5)


def selected_model_ols(data: pd.DataFrame, controls: tuple[str, ...]):
    """Refit the winning regression with the same standardized design for inference."""
    transform = control_model(controls)[0].set_output(transform="pandas")
    design = transform.fit_transform(data[["owns_ev", *controls]])
    design = sm.add_constant(design[["owns_ev", *controls]], has_constant="add")
    return sm.OLS(data["miles_driven"], design).fit()


def answer_question_7(raw_gap: float, income_adjusted: float, four_control_ev: float,
                      five_control_ev: float, held_out_r2: float) -> list[str]:
    paragraphs = [
        "No. The direction and size of the average causal effect remain unknown. The causal "
        "question asks how much the same drivers would change their annual mileage if they "
        "drove an EV for the year instead of a gasoline car.",
        f"Q3 found a raw difference of {raw_gap:+.2f} miles per year between EV owners and "
        f"non-owners. In Q4, adjusting for previous-year income changed the EV coefficient to "
        f"{income_adjusted:+.2f}. The models selected in Q5 and Q6 gave EV coefficients of "
        f"{four_control_ev:+.2f} and {five_control_ev:+.2f} miles per year, respectively. "
        "These comparisons show how the observed gap changes with the choice of controls.",
        "For example, someone with a long commute might choose an EV to save on fuel and "
        "would already drive more miles with either vehicle. Commute distance is missing "
        "from the data. People with the same measured characteristics can therefore still "
        "differ in how much they would have driven in a gasoline car.",
        f"Q6 explained {held_out_r2:.2%} of mileage variation on average across the test folds. "
        "Cross-validation evaluated predictions for other drivers under their observed ownership. "
        "To interpret the EV coefficient causally, we would need a design that makes the ownership "
        "groups comparable, such as random assignment, or credible evidence that adjustment for "
        "pre-ownership characteristics accounts for the common causes of vehicle choice and mileage.",
    ]
    print("\nQUESTION 7 — CAN WE DRAW A CAUSAL CONCLUSION?")
    print("\n\n".join(paragraphs))
    return paragraphs


def report_styles():
    styles = getSampleStyleSheet()
    navy = colors.HexColor("#17324d")
    styles.add(ParagraphStyle(
        name="ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=20, leading=24, textColor=navy, spaceAfter=12,
    ))
    styles.add(ParagraphStyle(
        name="ReportHeading", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=15, leading=19, textColor=navy, spaceBefore=8, spaceAfter=9,
    ))
    styles.add(ParagraphStyle(
        name="ReportBody", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=10, leading=15, spaceAfter=9, alignment=TA_JUSTIFY,
    ))
    styles.add(ParagraphStyle(
        name="ReportSmall", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=8.5, leading=12, spaceAfter=7, alignment=TA_JUSTIFY,
    ))
    styles.add(ParagraphStyle(
        name="OLSOutput", fontName="Courier", fontSize=8.7, leading=10.8,
        spaceBefore=3, spaceAfter=10,
    ))
    return styles


def report_table(rows: list[list[str | Paragraph]], widths: list[float], font_size: float = 8.5) -> Table:
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17324d")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#edf3f8")]),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.HexColor("#17324d")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    table.spaceAfter = 12
    return table


def report_image(path: Path, width: float = 500) -> Image:
    image_width, image_height = ImageReader(str(path)).getSize()
    return Image(str(path), width=width, height=width * image_height / image_width)


def report_footer(canvas, document) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#b8c8d7"))
    canvas.line(42, 35, A4[0] - 42, 35)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#536476"))
    canvas.drawString(42, 22, "Module 2 | Questions 1-7 | EV_Miles.csv")
    canvas.drawRightString(A4[0] - 42, 22, f"Page {document.page}")
    canvas.restoreState()


def add_ols_page(story, styles, question, fit, data):
    """Print and display statsmodels' complete summary, followed by its interpretation."""
    summary = fit.summary().as_text()
    print(f"\nQuestion {question} — full-sample OLS refit\n{summary}")
    story.append(PageBreak())
    story.append(Paragraph(f"Question {question} - Full OLS regression results",
                           styles["ReportHeading"]))
    story.append(Paragraph(
        "This is the statsmodels refit of the specification selected by scikit-learn. "
        "The response is annual miles. The fit uses an intercept, standardized continuous "
        "predictors and the original 0/1 indicators.", styles["ReportBody"]))
    story.append(Preformatted(summary, styles["OLSOutput"]))
    story.append(Paragraph("Reading the results", styles["ReportHeading"]))
    story.append(Paragraph(
        "Read each coefficient in miles per year. Dividing the coefficient by its standard "
        "error gives the t statistic. The p-value tests a zero coefficient, and the last two "
        "columns give the bounds of its 95% confidence interval.", styles["ReportSmall"]))

    low, high = fit.conf_int().loc["owns_ev"]
    story.append(Paragraph(
        f"<b>EV ownership.</b> The adjusted difference is {fit.params['owns_ev']:+.2f} "
        f"miles per year (standard error {fit.bse['owns_ev']:.2f}, p = {fit.pvalues['owns_ev']:.3f}). "
        f"The 95% interval runs from {low:+.2f} to {high:+.2f} miles per year. It spans zero, "
        "so both a small decrease and a small increase are compatible with this model. "
        "These conventional OLS intervals assume independent errors with constant variance "
        "and treat the chosen controls as fixed. They omit the uncertainty from model selection.",
        styles["ReportBody"]))

    effects = []
    for col, label, unit in (("age", "age", "years"), ("last_year_income", "previous-year income", "USD"),
                             ("fixed_expenses", "fixed expenses", "USD"), ("gas_price", "gas price", "USD")):
        if col in fit.params:
            sd = data[col].std(ddof=0)
            effects.append(f"{label} ({sd:,.2f} {unit}, {fit.params[col]:+,.0f} miles)")
    story.append(Paragraph(
        "<b>Continuous controls.</b> With the other inputs fixed, each pair shows a "
        "one-standard-deviation increase followed by the change in predicted annual miles. "
        "The estimates are "
        + ", ".join(effects) + ".", styles["ReportBody"]))
    binary_effects = [
        f"{label} ({fit.params[col]:+,.0f} miles)" for col, label in
        (("gender", "female versus male"), ("urban_rural", "rural versus urban")) if col in fit.params
    ]
    story.append(Paragraph(
        "<b>Binary controls.</b> The adjusted comparisons are " + " and ".join(binary_effects)
        + ". The intercept is predicted mileage when the indicators are zero and the continuous "
        "predictors are at their sample means.", styles["ReportBody"]))
    story.append(Paragraph(
        f"<b>Fit and diagnostics.</b> Together the predictors explain {fit.rsquared:.2%} of "
        "mileage variation in the full sample. The overall F-test (p &lt; 0.001) gives evidence "
        "that at least one slope differs from zero. The positive residual skew indicates a longer "
        "upper tail of observed mileage above the predictions.", styles["ReportBody"]))


def build_pdf(
    data: pd.DataFrame,
    continuous_plot: Path,
    binary_plot: Path,
    group_stats: pd.DataFrame,
    difference: float,
    regressions: pd.DataFrame,
    four_control_result: tuple[pd.DataFrame, float, float],
    five_control_result: tuple[pd.DataFrame, float, float],
    causal_conclusion: list[str],
    correlations: pd.DataFrame,
    income_by_ev: pd.DataFrame,
) -> None:
    """Create a self-contained report for Questions 1 through 7."""
    document = SimpleDocTemplate(
        str(PDF_PATH), pagesize=A4, leftMargin=42, rightMargin=42,
        topMargin=42, bottomMargin=48,
        title="Module 2 Solution: Questions 1-7",
        author="Module 2 analysis",
    )
    styles = report_styles()
    paragraph = lambda text: Paragraph(text, styles["ReportBody"])
    small = lambda text: Paragraph(text, styles["ReportSmall"])
    heading = lambda text: Paragraph(text, styles["ReportHeading"])
    story = []

    # Page 1: source, loading, and validation.
    story.append(Paragraph("Module 2 Solution: Questions 1-7", styles["ReportTitle"]))
    story.append(paragraph("Estimating the effect of owning an EV on annual miles driven"))
    story.append(heading("Question 1 - Load and check the data"))
    story.append(paragraph(
        "The simulated dataset <b>EV_Miles.csv</b> was loaded with pandas. "
        f"It contains <b>{len(data):,} annual records</b> and "
        f"<b>{len(data.columns)} columns</b>. All expected columns are present; "
        f"there are <b>{int(data.isna().sum().sum()):,} missing values</b> and "
        f"<b>{int(data.duplicated().sum()):,} identical rows</b>."
    ))
    checks = [["Variable", "Data type", "Missing", "Distinct values"]]
    for column in data.columns:
        checks.append([
            column, str(data[column].dtype), f"{data[column].isna().sum():,}",
            f"{data[column].nunique(dropna=True):,}",
        ])
    story.append(report_table(checks, [190, 100, 100, 110]))
    story.append(small(
        "Binary coding was checked: <b>owns_ev</b> (0 = no EV, 1 = EV), "
        "<b>gender</b> (0 = male, 1 = female), and <b>urban_rural</b> "
        "(0 = urban, 1 = rural) contain only 0 and 1."
    ))
    story.append(small("Reproducible source code: <b>mod2_solution.py</b>."))
    story.append(PageBreak())

    # Page 2: all univariate numerical summaries.
    story.append(heading("Question 2 - Explore the data"))
    story.append(small("Continuous variables: count, mean, standard deviation, "
                       "minimum, quartiles, median, and maximum."))
    summary = data[list(CONTINUOUS_COLUMNS)].describe().T.round(2)
    summary_rows = [["Variable", "N", "Mean", "SD", "Min", "25%", "Median", "75%", "Max"]]
    for column in CONTINUOUS_COLUMNS:
        stats = summary.loc[column]
        summary_rows.append([
            column, f"{int(stats['count']):,}",
            *[f"{stats[key]:,.2f}" for key in ("mean", "std", "min", "25%", "50%", "75%", "max")],
        ])
    story.append(report_table(summary_rows, [103] + [50] * 8, font_size=7.3))

    story.append(small("Binary variables: observed counts for each code."))
    binary_rows = [["Variable", "Code 0", "Count", "Code 1", "Count"]]
    for column, zero_label, one_label in (
        ("gender", "Male", "Female"),
        ("urban_rural", "Urban", "Rural"),
        ("owns_ev", "No EV", "EV"),
    ):
        counts = data[column].value_counts()
        binary_rows.append([
            column, zero_label, f"{counts.get(0, 0):,}",
            one_label, f"{counts.get(1, 0):,}",
        ])
    story.append(report_table(binary_rows, [110, 100, 75, 100, 75]))

    story.append(small("Miles driven: ten equal-width bins across the observed range."))
    bin_rows = [["Annual miles interval", "People"]]
    bin_rows.extend([[interval, f"{count:,}"] for interval, count in mileage_bin_counts(data)])
    story.append(report_table(bin_rows, [220, 85], font_size=8))
    story.append(PageBreak())

    # Page 3: continuous-variable plots.
    story.append(heading("Question 2 - Continuous distributions"))
    story.append(small("Age has one bar per year. The other four histograms use 40 equal-width "
                       "bins. Bar heights give the number of people in each bin."))
    story.append(Spacer(1, 12))
    story.append(report_image(continuous_plot))
    story.append(PageBreak())

    # Page 4: categorical plots and a short reading of the EDA.
    story.append(heading("Question 2 - Binary distributions"))
    story.append(small("Seaborn count plots for gender, urban/rural residence, and EV ownership."))
    story.append(Spacer(1, 12))
    story.append(report_image(binary_plot))
    story.append(Spacer(1, 22))
    story.append(heading("Descriptive observations"))
    story.append(paragraph(
        f"Annual mileage has a median of <b>{data['miles_driven'].median():,.0f}</b> "
        f"and a mean of <b>{data['miles_driven'].mean():,.2f}</b>. "
        "Previous-year income and fixed expenses have longer upper tails than lower tails. "
        "Gas prices are concentrated near $3.00."
    ))
    story.append(paragraph(
        f"The sample is {data['urban_rural'].eq(0).mean():.1%} urban and "
        f"{data['owns_ev'].eq(1).mean():.1%} EV owners. "
        "These summaries describe the dataset; they do not compare mileage by ownership."
    ))
    story.append(PageBreak())

    story.append(heading("Question 2 - Correlations and income by ownership"))
    story.append(paragraph(
        "Each cell is a Pearson correlation across the same drivers. A positive value "
        "means that higher values of the two variables tend to occur together. "
        "Gender, residence and ownership are coded 1 for female, rural and EV owner, "
        "respectively. Values are rounded to two decimals."
    ))
    story.append(report_image(save_correlation_heatmap(correlations), width=490))
    story.append(heading("Why previous-year income matters to the EV comparison"))
    income_rows = [["Ownership", "Drivers", "Mean previous-year income"]]
    for code, label in ((0, "No EV"), (1, "EV owner")):
        income_rows.append([label, f"{income_by_ev.loc[code, 'count']:,}",
                            f"${income_by_ev.loc[code, 'mean']:,.2f}"])
    story.append(report_table(income_rows, [145, 110, 240]))
    gap = income_by_ev.loc[1, "mean"] - income_by_ev.loc[0, "mean"]
    story.append(paragraph(
        f"EV owners earned ${gap:,.2f} more on average in the previous year. Income correlates "
        f"with both ownership (<b>r = {correlations.loc['last_year_income', 'owns_ev']:+.2f}</b>) "
        f"and annual mileage (<b>r = {correlations.loc['last_year_income', 'miles_driven']:+.2f}</b>). "
        f"This helps explain why the raw EV gap of {difference:+.2f} miles per year becomes "
        f"{regressions.loc[2, 'EV coefficient']:+.2f} when Q4 compares drivers at the same income. "
        "These are associations within the sample."
    ))
    story.append(PageBreak())

    story.append(heading("Question 3 - Compare mean miles driven"))
    group_rows = [["Ownership", "People", "Mean annual miles"]]
    for code, label in ((0, "No EV (0)"), (1, "EV owner (1)")):
        group_rows.append([
            label, f"{int(group_stats.loc[code, 'count']):,}",
            f"{group_stats.loc[code, 'mean']:,.2f}",
        ])
    story.append(report_table(group_rows, [180, 120, 200], font_size=10))
    story.append(paragraph(
        "Difference = mean for EV owners - mean for non-owners = "
        f"<b>{group_stats.loc[1, 'mean']:,.2f} - "
        f"{group_stats.loc[0, 'mean']:,.2f} = {difference:+,.2f} miles per year</b>."
    ))
    story.append(heading("Interpretation"))
    story.append(paragraph(Q3_INTERPRETATION))
    story.append(heading("Does this identify the average treatment effect?"))
    story.append(paragraph(
        "<b>No.</b> The average treatment effect asks how much annual mileage would "
        "change if the same people owned an EV rather than did not own one. "
        "We cannot observe both ownership states for each person, and the exercise "
        "does not describe random assignment or an equivalent identification strategy. "
        "The two observed groups may have "
        "different driving patterns even without any EV effect."
    ))
    story.append(heading("Possible sources of bias"))
    story.append(paragraph(Q3_BIAS))
    story.append(paragraph(
        "The raw difference therefore establishes neither the size nor the direction "
        "of the causal effect of EV ownership on miles driven."
    ))

    story.append(PageBreak())
    story.append(heading("Question 4 - How does adjustment change the EV coefficient?"))
    story.append(paragraph(
        f"Each model uses scikit-learn's <b>LinearRegression</b> with an intercept "
        f"to predict <b>miles_driven</b> for the same {len(data):,} people. "
        "The coefficient for <b>owns_ev</b> gives the difference in predicted annual miles "
        "between an EV owner and a non-owner with the same values of the included controls."
    ))

    story.append(heading("Choice of predictors"))
    choices = [["Model", "Predictors", "Why include them?"]]
    for number, row in regressions.iterrows():
        added = row["Predictors added"]
        specification = added if number == 1 else f"Model {number - 1} + {added}"
        choices.append([str(number), small(specification), small(row["Rationale"])])
    story.append(report_table(choices, [40, 186, 270]))
    story.append(paragraph(
        "<b>StandardScaler</b> subtracts the sample mean and divides by the standard "
        "deviation (ddof = 0) for last_year_income, age, gas_price and fixed_expenses. "
        "The outcome stays in miles and owns_ev, gender and urban_rural keep their 0/1 coding."
    ))

    story.append(heading("Scikit-learn results"))
    results_table = [["Model", "Predictors added", "EV coefficient", "Change", "R²"]]
    for number, row in regressions.iterrows():
        change = row["Change"]
        results_table.append([
            str(number), row["Predictors added"], f"{row['EV coefficient']:+.2f}",
            "—" if pd.isna(change) else f"{change:+.2f}", f"{row['R²']:.4f}",
        ])
    story.append(report_table(results_table, [40, 177, 105, 91, 83]))
    story.append(small(
        "EV coefficient and change from the previous model are in miles per year. "
        "R² is the fraction of observed mileage variation explained in the sample used to fit each model."
    ))
    ev = regressions["EV coefficient"]
    story.append(paragraph(
        f"Model 1 reproduces the Q3 gap of {ev.loc[1]:+.2f} miles. At the same "
        f"previous-year income, Model 2 predicts {abs(ev.loc[2]):.2f} fewer miles for "
        f"EV owners. The gap narrows to {abs(ev.loc[3]):.2f} fewer miles after adding "
        f"demographics and residence, then to {abs(ev.loc[4]):.2f} fewer after adding gas price."
    ))
    story.append(paragraph(
        f"With fixed expenses also held constant, Model 5 predicts {ev.loc[5]:.2f} more "
        "miles per year for an EV owner. This near-zero conditional difference leaves the causal "
        "effect open. People can select an EV based on their driving needs, and EV ownership "
        "may itself change some expenses held fixed in this comparison."
    ))
    for question, count, result in ((5, "four", four_control_result), (6, "five", five_control_result)):
        cv_ranking, selected_ev_coefficient, selected_full_sample_r2 = result
        story.append(PageBreak())
        story.append(heading(f"Question {question} - Which {count} controls best predict annual mileage?"))
        story.append(paragraph(
            f"Every candidate includes <b>owns_ev</b> and {count} of the six available controls. "
            "Scikit-learn's <b>KFold</b> creates five shuffled groups (random seed 3). "
            "For each combination, <b>cross_validate</b> trains LinearRegression on four groups "
            "and scores predictions on the fifth, rotating until every person has one held-out "
            "prediction. StandardScaler learns the scale of each continuous predictor from the "
            "training rows in each fold. The binary indicators keep their 0/1 coding."
        ))
        story.append(heading("Prediction errors on held-out drivers"))
        story.append(small(
            "Each entry is a mean squared error (MSE) in miles². The rows are sorted by the "
            "average of the five fold errors, lowest first. Residence means urban/rural residence, "
            "income is previous-year income, and expenses are current-year fixed expenses."
        ))
        ranking_rows = [[f"{count.title()} controls", *[f"Fold {i}" for i in range(1, 6)], "Mean MSE"]]
        for _, candidate in cv_ranking.iterrows():
            names = ", ".join(CANDIDATE_CONTROLS[name] for name in candidate["controls"])
            ranking_rows.append([
                names, *[f"{candidate[f'fold_{i}']:,.2f}" for i in range(1, 6)],
                f"{candidate['mean_mse']:,.2f}",
            ])
        ranking_table = report_table(ranking_rows, [157, 56, 56, 56, 56, 56, 61], font_size=7.2)
        ranking_table.setStyle(TableStyle([("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                                           ("TOPPADDING", (0, 0), (-1, -1), 5),
                                           ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                                           ("ALIGN", (1, 0), (-1, -1), "RIGHT")]))
        story.append(ranking_table)

        best = cv_ranking.iloc[0]
        direction = "more" if selected_ev_coefficient >= 0 else "fewer"
        if question == 6:
            labels = {
                **CANDIDATE_CONTROLS, "urban_rural": "urban/rural residence",
                "last_year_income": "previous-year income", "fixed_expenses": "fixed expenses",
            }
            names = [labels[name] for name in best["controls"]]
            control_list = ", ".join(names[:-1]) + ", and " + names[-1]
            story.append(heading("Answers to Question 6"))
            story.append(paragraph(
                f"<b>1. Best combination.</b> EV ownership plus <b>{control_list}</b>. Among "
                f"the six five-control combinations, this one had the lowest mean held-out MSE "
                f"(<b>{best['mean_mse']:,.2f} miles²</b>) and a mean held-out R² of "
                f"<b>{best['mean_test_r2']:.2%}</b> ({best['mean_test_r2']:.6f})."
            ))
            story.append(paragraph(
                f"<b>2. Coefficient for owns_ev.</b> <b>{selected_ev_coefficient:+.2f} miles per "
                f"year</b>, after refitting the selected model on all {len(data):,} people. "
                f"Its full-sample R² was {selected_full_sample_r2:.2%} ({selected_full_sample_r2:.6f})."
            ))
            story.append(paragraph(
                "<b>3. Interpretation.</b> Give the model the same values for those five controls "
                f"and change owns_ev from 0 to 1. It predicts <b>{abs(selected_ev_coefficient):.2f} "
                f"{direction} miles per year</b> for the EV owner. This comparison describes an "
                "association. How much an individual’s driving would change if they switched to "
                "an EV remains an open question."
            ))
            continue
        story.append(heading("Selected model and EV coefficient"))
        story.append(paragraph(
            f"The lowest mean test MSE is <b>{best['mean_mse']:,.2f} miles²</b>. The selected "
            f"controls are <b>{', '.join(best['controls'])}</b>. Refitting this specification "
            f"on all {len(data):,} records gives an <b>owns_ev coefficient of "
            f"{selected_ev_coefficient:+.2f} miles per year</b>."
        ))
        story.append(paragraph(
            f"The selected model has a <b>mean held-out R² of {best['mean_test_r2']:.6f}</b>. "
            f"Across the five test folds it explains an average of {best['mean_test_r2']:.2%} of "
            f"the variation in annual mileage. Its <b>full-sample R² is {selected_full_sample_r2:.6f}</b> "
            f"({selected_full_sample_r2:.2%}), using the same measure of fit as Q4."
        ))
        story.append(paragraph(
            f"Give the model identical values for those {count} controls and change owns_ev from 0 to 1. "
            f"It predicts <b>{abs(selected_ev_coefficient):.2f} {direction} miles per year</b>. "
            "Cross-validation selected the controls for their mileage predictions. Driving needs "
            "may also influence vehicle choice, so the causal effect remains open."
        ))
        add_ols_page(story, styles, question, selected_model_ols(data, best["controls"]), data)

    q5_best = four_control_result[0].iloc[0]
    q6_best = five_control_result[0].iloc[0]
    mse_change = (q6_best["mean_mse"] / q5_best["mean_mse"] - 1) * 100
    r2_change = (q6_best["mean_test_r2"] - q5_best["mean_test_r2"]) * 100
    story.append(heading("Comparison with Question 5"))
    story.append(paragraph(
        f"Using the same five test folds, mean MSE changes from {q5_best['mean_mse']:,.2f} "
        f"to {q6_best['mean_mse']:,.2f} miles² ({mse_change:+.2f}%). Mean held-out R² "
        f"changes from {q5_best['mean_test_r2']:.2%} to {q6_best['mean_test_r2']:.2%} "
        f"({r2_change:+.2f} percentage points)."
    ))
    add_ols_page(story, styles, 6, selected_model_ols(data, q6_best["controls"]), data)
    story.append(PageBreak())
    story.append(heading("Question 7 - Can we infer the causal effect of EV ownership?"))
    story.extend(paragraph(text) for text in causal_conclusion)
    document.build(story, onFirstPage=report_footer, onLaterPages=report_footer)


if __name__ == "__main__":
    dataset = load_and_check_data()
    continuous_figure, binary_figure = explore_data(dataset)
    correlations, income_by_ev = eda_relationships(dataset)
    means_by_ownership, mean_difference = answer_question_3(dataset)
    regression_results = answer_question_4(dataset)
    four_control_result = answer_question_5(dataset)
    five_control_result = answer_question_6(dataset)
    causal_conclusion = answer_question_7(
        mean_difference, regression_results.loc[2, "EV coefficient"], four_control_result[1],
        five_control_result[1], five_control_result[0].iloc[0]["mean_test_r2"],
    )
    build_pdf(dataset, continuous_figure, binary_figure,
              means_by_ownership, mean_difference, regression_results,
              four_control_result, five_control_result, causal_conclusion, correlations, income_by_ev)
    print(f"\nPDF report saved:\n{PDF_PATH}")
