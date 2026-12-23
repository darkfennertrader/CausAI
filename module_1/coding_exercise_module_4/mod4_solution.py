"""Build: uv run --no-sync --with pandas==2.3.3 --with matplotlib==3.9.4 python coding_exercise_module_4/mod4_solution.py"""

import subprocess
import sys
from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sensemakr as smkr
import statsmodels.formula.api as smf
from bs4 import BeautifulSoup
from matplotlib import get_data_path
from matplotlib.ticker import PercentFormatter
from pydagitty import Node
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, TableStyle
from sklearn.preprocessing import StandardScaler


MODULE_DIR = Path(__file__).resolve().parent
MODULE_3_DIR = MODULE_DIR.parent / "coding_exercise_module_3"
sys.path.insert(0, str(MODULE_3_DIR))
from mod3_solution import DATA_PATH, NAVY, identify_controls, make_drawing, read_course_graph, report_table

STANDARDIZED_CONTROLS = ["age", "gas_price", "last_year_income"]


def adjustment_rows(graph, minimal, cell_style):
    cases = [
        ([], "None (baseline)",
         "The four controls block the backdoor paths and leave both causal paths open."),
        (["gender"], "gender",
         "Gender predicts mileage. Adjusting for it leaves both causal paths open and preserves control of confounding."),
        (["fixed_expenses"], "fixed_expenses",
         "Fixed expenses mediate part of the effect of owning an EV. Conditioning on them blocks that part."),
        (["gender", "fixed_expenses"], "gender and fixed_expenses",
         "The mediated path stays blocked at fixed expenses even after adjusting for gender."),
    ]
    rows = [["Added to the four controls", "Sufficient?", "Reason under the supplied graph"]]
    for extras, label, reason in cases:
        controls = [Node(name) for name in [*minimal, *extras]]
        sufficient = graph.is_adjustment_set(controls, effect="total")
        verdict = "Yes" if sufficient else "No"
        rows.append([Paragraph(label, cell_style), Paragraph(f"<b>{verdict}</b>", cell_style),
                     Paragraph(reason, cell_style)])
    return rows


def fit_models(minimal):
    data = pd.read_csv(DATA_PATH, usecols=["miles_driven", "owns_ev", *minimal, "gender"])
    data[STANDARDIZED_CONTROLS] = StandardScaler().fit_transform(data[STANDARDIZED_CONTROLS])
    formula = "miles_driven ~ owns_ev + " + " + ".join(minimal)
    original = smf.ols(formula, data=data, missing="raise").fit()
    alternative = smf.ols(formula + " + gender", data=data, missing="raise").fit()
    return data, original, alternative


def question_3_page(minimal, original, alternative, width, heading, body, subheading):
    change = alternative.params["owns_ev"] - original.params["owns_ev"]
    tolerance = 1.0
    passed = abs(change) <= tolerance
    rows = [["Adjustment set", "EV coefficient", "95% interval (miles/year)", "R²"]]
    for label, fit in [("Module 3 controls", original), ("Same controls + gender", alternative)]:
        low, high = fit.conf_int().loc["owns_ev"]
        rows.append([label, f"{fit.params['owns_ev']:+.4f}", f"{low:+.2f} to {high:+.2f}", f"{fit.rsquared:.4f}"])
    ols_style = ParagraphStyle("OLSOutput", fontName="Courier", fontSize=8.6, leading=10.4)
    return [
        PageBreak(),
        Paragraph("Question 3 – Does the estimate hold after adding gender?", heading),
        Paragraph(f"I refitted the Module 3 regression on all {int(original.nobs):,} records in EV_Miles.csv, "
                  f"adjusting for {', '.join(minimal)}. The second regression adds only gender and "
                  "uses the same people. Both use an intercept and the same standardized continuous "
                  "controls. EV ownership and gender retain their 0/1 coding.", body),
        report_table(rows, [width - 285, 89, 149, 47]),
        Paragraph(f"<b>The robustness test {'passes' if passed else 'fails'}.</b> Adding gender changes the "
                  f"estimated EV effect by {change:+.4f} miles per year. Its absolute change of "
                  f"{abs(change):.2f} miles falls {'inside' if passed else 'outside'} the exercise’s "
                  "±1-mile margin for statistical noise.", body),
        Paragraph("Both regressions estimate about 24 fewer miles per year for EV owners. This stability "
                  "supports the graph’s prediction that adding gender should make little difference "
                  "to the EV estimate. Confounding shared by both models could still bias both estimates.", body),
        Paragraph("Full OLS results with gender", subheading),
        Preformatted(alternative.summary().as_text(), ols_style),
    ]


def minimal_reporting_section(html_path, toward_zero, width, subheading, body, code):
    html_code = toward_zero.ovb_minimal_reporting(format="html", digits=6, display=False)
    context = ("The table uses reduce=True to test the original EV coefficient against zero. "
               "Estimates and standard errors are in miles per year. The benchmark note gives "
               "the first (1×) income bound. RV is the robustness value.")
    html_path.write_text(
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        '<title>Module 4 Q6 | Sensitivity of annual mileage to omitted confounding</title>\n'
        '<style>body{font:1rem/1.5 system-ui,sans-serif;color:#17324d;max-width:58rem;'
        'margin:3rem auto;padding:0 1.25rem}h1{font-size:1.55rem}section{overflow-x:auto}'
        'table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}'
        'td,th{padding:.5rem;white-space:nowrap}p{max-width:75ch}</style></head>\n'
        '<body><main><h1>Module 4 Q6 · Minimal sensitivity report</h1>\n'
        f'<section aria-label="Sensitivity table">{html_code}</section>\n'
        f'<p>{context}</p></main></body></html>\n', encoding="utf-8")

    # Render the values and benchmark note from the actual package HTML in the PDF.
    table = BeautifulSoup(html_code, "html.parser")
    outcome = table.select_one("thead tr th[colspan]").get_text(strip=True)
    headers = table.select("thead tr:last-child th")
    values = table.select("tbody tr td")
    note = table.select_one("td[colspan]").decode_contents()
    header_style = ParagraphStyle("MinimalHeader", fontName="Helvetica-Bold", fontSize=9,
                                  leading=13, textColor=colors.white)
    number_style = ParagraphStyle("MinimalValue", fontName="Helvetica", fontSize=9, leading=13)
    rows = [[Paragraph(item.decode_contents(), style) for item in items]
            for items, style in ((headers, header_style), (values, number_style))]
    note_style = ParagraphStyle("MinimalNote", parent=body, fontSize=9, leading=13, alignment=TA_LEFT)
    return [
        Paragraph("Minimal sensitivity report", subheading),
        Paragraph(f"<b>{outcome}</b>", body),
        report_table(rows, [60, 70, 57, 58, 68, 66, width - 379]),
        Paragraph(note, note_style),
        Paragraph(context, body),
        Preformatted('html_code = toward_zero.ovb_minimal_reporting(\n'
                     '    format="html", digits=6, display=False\n)', code),
    ]


def sensitivity_pages(data, model, minimal, width, heading, body, subheading, html_path):
    options = dict(model=model, treatment="owns_ev", benchmark_covariates=["last_year_income"],
                   kd=[1, 2], ky=[1, 2], q=1, alpha=0.05)
    toward_zero = smkr.Sensemakr(**options, reduce=True)
    toward_zero.summary(digits=6)
    stats = toward_zero.sensitivity_stats
    columns = ["r2dz_x", "r2yz_dx"]

    # Cross-check the benchmark using nested formula OLS fits with one intercept each.
    others = " + ".join(name for name in minimal if name != "last_year_income")
    treatment_short = smf.ols("owns_ev ~ " + others, data=data).fit()
    treatment_full = smf.ols("owns_ev ~ " + others + " + last_year_income", data=data).fit()
    outcome_short = smf.ols("miles_driven ~ owns_ev + " + others, data=data).fit()
    income_d = 1 - treatment_full.ssr / treatment_short.ssr
    income_y = 1 - model.ssr / outcome_short.ssr
    k = np.array(options["kd"])
    treatment_bounds = k * income_d / (1 - income_d)
    link = k * income_d**2 / ((1 - k * income_d) * (1 - income_d))
    outcome_bounds = (np.sqrt(k) + np.sqrt(link))**2 / (1 - link) * income_y / (1 - income_y)
    # PySensemakr adds a second intercept in the treatment regression. Check the
    # reported percentages to the displayed precision against the single-intercept fits.
    verified = np.column_stack((treatment_bounds, outcome_bounds))
    np.testing.assert_array_equal((100 * toward_zero.bounds[columns]).round(2), (100 * verified).round(2))
    max_gap_pp = 100 * np.abs(toward_zero.bounds[columns].to_numpy() - verified).max()
    t_squared = model.tvalues["owns_ev"]**2
    f_squared = t_squared / model.df_resid
    np.testing.assert_allclose(stats["r2yd_x"], t_squared / (t_squared + model.df_resid))
    np.testing.assert_allclose(stats["rv_q"], (np.sqrt(f_squared**2 + 4*f_squared) - f_squared) / 2)

    benchmark_rows = [["Strength relative to income", "EV ownership", "Annual mileage"]]
    once, twice = toward_zero.bounds.itertuples(index=False)
    for multiple, row in zip(k, (once, twice), strict=True):
        benchmark_rows.append([f"{multiple}× previous-year income", f"{row.r2dz_x:.2%}", f"{row.r2yz_dx:.2%}"])
    point = model.params["owns_ev"]
    rv_share = f"{stats['rv_q']:.3%}"
    extreme_share = f"{stats['r2yd_x']:.5%}"
    cell = ParagraphStyle("RVExplanation", parent=body, fontSize=10, leading=13, spaceBefore=0, spaceAfter=0)
    rv_rows = [
        ["Variable", "What would environmental consciousness have to explain?"],
        ["EV ownership", Paragraph(f"<b>{rv_share}</b> of the variation in who owns an EV that remains after "
                                   "accounting for age, gas price, previous-year income and urban/rural residence.", cell)],
        ["Annual mileage", Paragraph(f"<b>{rv_share}</b> of the variation in miles driven that remains after "
                                     "accounting for those same four controls <b>and EV ownership</b>.", cell)],
    ]
    rv_table = report_table(rv_rows, [99, width - 99])
    rv_table.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 4),
                                  ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    rv_table.spaceAfter = 7
    code = ParagraphStyle("SensitivityCode", fontName="Courier", fontSize=9, leading=13, leftIndent=8)
    pages = [
        PageBreak(),
        Paragraph("Question 5 – Set up the sensitivity analysis", heading),
        Paragraph(f"I used the original Module 3 formula regression on {int(model.nobs):,} records. The "
                  f"owns_ev coefficient is <b>{point:.4f} miles per year</b> after adjustment for age, "
                  "gas price, previous-year income and urban/rural residence. Gender was the extra "
                  "control used for the separate Q3 robustness test.", body),
        Paragraph("Use previous-year income as the benchmark", subheading),
        Paragraph("Imagine an unmeasured trait such as environmental consciousness. If it encourages EV "
                  "ownership and independently discourages driving, it could make EV owners appear to "
                  "drive fewer miles. The analysis asks how strongly such a trait would have to predict "
                  "both ownership and mileage to account for the observed difference.", body),
        Preformatted('toward_zero = smkr.Sensemakr(\n    model=model, treatment="owns_ev",\n'
                     '    benchmark_covariates=["last_year_income"],\n    kd=[1, 2], ky=[1, 2],\n'
                     '    q=1, alpha=0.05, reduce=True,\n)\ntoward_zero.summary(digits=6)', code),
        Paragraph("What the settings mean", subheading),
        Paragraph("The two paired scenarios use a hypothetical confounder one or two times as strong as "
                  "previous-year income on both sides of the model. <b>kd</b> sets its relative strength "
                  "for EV ownership and <b>ky</b> sets it for mileage. <b>q = 1</b> asks about a shift "
                  "equal to 100% of the original coefficient’s magnitude.", body),
        Paragraph(f"<b>Note on the question sheet.</b> The printed <b>reduce=False</b> moves the "
                  f"{point:.2f} estimate farther below zero. The official answer uses <b>reduce=True</b> "
                  "to test whether confounding could erase the apparent drop in driving or reverse its sign.", body),
        PageBreak(),
        Paragraph("Question 6 – How easily could confounding explain the estimate?", heading),
        Paragraph(f"<b>The robustness value RV<sub>1</sub> is {stats['rv_q']:.6f}, or {rv_share}.</b> "
                  f"How strong would an omitted factor have to be to move our EV estimate from {point:.2f} "
                  "miles per year to zero? The subscript 1 means explaining away <b>100% of the estimated "
                  "decrease</b>. Suppose environmental consciousness explains an equal share of the "
                  "remaining variation in ownership and mileage.", body),
        rv_table,
        Paragraph("Suppose environmentally conscious people are more likely to buy an EV and also drive "
                  "less because they cycle or take public transit. The regression could then attribute "
                  f"some of their lower mileage to EV ownership. At the <b>{rv_share} threshold</b> in both "
                  f"rows, those links could account for the full <b>{abs(point):.2f}-mile gap</b>. "
                  "The actual strength of environmental consciousness is unknown.", body),
        Paragraph("Extreme scenario – what if one factor explained all remaining mileage?", subheading),
        Paragraph("<b>Annual mileage (100%).</b> Imagine predicting each person’s annual mileage from EV "
                  "ownership, age, gas price, previous-year income and urban/rural residence. Some people "
                  "drive more than predicted and others less. Now suppose measuring environmental "
                  "consciousness would let us predict <b>every one of those differences exactly</b>. "
                  "That is what 100% of the remaining mileage variation means.", body),
        Paragraph(f"<b>EV ownership ({extreme_share}).</b> Under that assumption, environmental "
                  f"consciousness would need to explain only <b>{extreme_share}</b> of the variation in "
                  "who owns an EV left after accounting for the four measured controls. If more "
                  "environmentally conscious people tend to buy EVs and drive less, adjusting for "
                  f"that trait at this threshold would move the estimate from <b>{point:.2f} miles per "
                  "year to zero</b>.", body),
        Paragraph(f"The {extreme_share} comes from the fitted regression. Adding EV ownership to the "
                  f"four controls explains {extreme_share} of the remaining mileage variation "
                  f"(partial R² = {stats['r2yd_x']:.8f}). In the 100% scenario, that same number is the "
                  "minimum share the omitted factor must explain on the ownership side. If it explains "
                  "less of the remaining mileage, it must explain more of the remaining ownership "
                  f"variation to erase the estimate. RV<sub>1</sub> gives the equal-strength case "
                  f"above, {rv_share} on each side.", body),
        Paragraph(f"At the 5% significance level the corresponding robustness value is "
                  f"<b>{stats['rv_qa']:.3%}</b>. At that equal strength, a 95% interval could include "
                  "zero even while the point estimate is still negative.", body),
        PageBreak(),
        Paragraph("Question 6 – Maximum partial R² of a hypothetical omitted confounder", heading),
        Paragraph("We measured previous-year income, so we can use its relationship with EV ownership "
                  "and annual mileage as a reference. Suppose environmental consciousness were at most "
                  "as strong as income on both measures (1×), or at most twice as strong on both (2×). "
                  "How much of the variation left over in each variable could that trait explain?", body),
        report_table(benchmark_rows, [width-220, 110, 110]),
        Paragraph("<b>Reading the 1× row.</b> After accounting for age, gas price, previous-year income "
                  "and urban/rural residence, some people own an EV and others do not. An omitted trait "
                  f"as strong as income could explain up to <b>{once.r2dz_x:.2%}</b> of that remaining "
                  "variation in ownership. Now use those same four controls <i>and EV ownership</i> to "
                  f"predict annual mileage. The trait could explain up to <b>{once.r2yz_dx:.2%}</b> "
                  "of the mileage variation those predictors leave unexplained.", body),
        Paragraph("<b>Reading the 2× row.</b> Allowing twice income’s strength raises the bounds to "
                  f"<b>{twice.r2dz_x:.2%}</b> for ownership and <b>{twice.r2yz_dx:.2%}</b> for "
                  "mileage. The multiplier applies to the assumed strength relative to income. "
                  "PySensemakr then calculates the two bounds.", body),
        Paragraph(f"<b>Numerical check.</b> Nested statsmodels regressions put income’s own partial R² "
                  f"at {income_d:.3%} for ownership and {income_y:.3%} for mileage. PySensemakr adds a "
                  "second intercept to its internal treatment regression. Using a single intercept changed "
                  f"the bounds by at most {max_gap_pp:.5f} percentage points. All four agree to the "
                  "two decimal places shown.", body),
        Paragraph("Interpretation", subheading),
        Paragraph(f"Even the 1× row allows more than the <b>{rv_share}</b> on each side that would "
                  f"suffice to erase the estimated <b>{abs(point):.2f}-mile annual decrease</b>. If "
                  "environmental consciousness makes people more likely to buy an EV and drive less, "
                  "confounding within those bounds could move the estimate to zero or above. The bounds "
                  "show what is possible. The actual strength of this unmeasured trait is unknown.", body),
        *minimal_reporting_section(html_path, toward_zero, width, subheading, body, code),
    ]
    pages.extend(question_7_pages(toward_zero, width, heading, body, subheading))
    return pages


def plot_image(fig, width):
    buffer = BytesIO()
    try:
        fig.tight_layout(pad=0.65)
        fig.savefig(buffer, format="png", dpi=220)
        buffer.seek(0)
        return Image(buffer, width=width, height=width * fig.get_figheight() / fig.get_figwidth())
    finally:
        plt.close(fig)


def ev_contour(sensitivity, quantity, width, *, estimate_limits=(0.08, 0.99)):
    estimate_plot = quantity == "estimate"
    # Show both benchmarks on the estimate plot and resolve the 5% test near the origin on the t plot.
    xmax, ymax = estimate_limits if estimate_plot else (0.015, 0.015)
    sensitivity.plot(sensitivity_of=quantity, lim=xmax, lim_y=ymax, label_text=False,
                     xlab="Remaining EV ownership variation explained",
                     ylab="Residual mileage explained", col_contour="#46647b",
                     col_thr_line="#b33121", n_levels=7)
    ax = plt.gca()
    fig = ax.figure
    fig.set_size_inches(7.3, 3.65 if estimate_plot else 2.9)
    ax.set_xlim(-0.025*xmax, xmax)
    ax.set_ylim(-0.025*ymax, ymax)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1 if xmax < 0.02 else 0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0 if estimate_plot else 1))
    for label in list(ax.texts):
        if label.get_text().startswith("Unadjusted") or label.get_text() in {"-0", "-1.96"}:
            label.remove()
        elif not estimate_plot and label.get_position()[1] > ymax * 0.90:
            label.remove()
    label_box = dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.3)
    if estimate_plot:
        # PySensemakr suppresses the ordinary contour labels when zero is also a contour.
        contours = ax.collections[0]
        if not contours.labelTexts:
            for level, segments in zip(contours.levels, contours.allsegs, strict=True):
                curve = segments[0]
                if level != 0 and len(curve) > 2:
                    x, y = curve[len(curve) // 2]
                    ax.text(x, y, f"{level:g}", ha="center", va="center", fontsize=9,
                            color="#325268", bbox=label_box)
        for kd, ky, row in zip(sensitivity.kd, sensitivity.ky, sensitivity.bounds.itertuples(index=False), strict=True):
            benchmark = f"{kd}× income" if kd == ky else "Q8 maximum"
            ax.annotate(f"{benchmark}  {row.adjusted_estimate:+.2f}",
                        (row.r2dz_x, row.r2yz_dx), xytext=(-7, 5), textcoords="offset points",
                        ha="right", fontsize=10, weight="bold", bbox=label_box)
    else:
        rv = sensitivity.sensitivity_stats["rv_qa"]
        ax.scatter(rv, rv, c="#007b76", s=35, zorder=5)
        ax.annotate(f"t = −1.96 at {rv:.3%} on each side", (rv, rv), xytext=(8, 10), textcoords="offset points",
                    fontsize=9, color="#005d59", bbox=label_box)
        rv_zero = sensitivity.sensitivity_stats["rv_q"]
        ax.scatter(rv_zero, rv_zero, marker="s", facecolor="white", edgecolor="#21486a", s=35, zorder=5)
        ax.annotate(f"t = 0 at {rv_zero:.3%} on each side", (rv_zero, rv_zero), xytext=(-8, 8),
                    textcoords="offset points", ha="right", fontsize=9, color="#21486a", bbox=label_box)
    return plot_image(fig, width)


def ev_extreme_plot(sensitivity, width):
    sensitivity.plot(plot_type="extreme", xlab="Remaining EV ownership variation explained",
                     ylab="Adjusted EV estimate (miles/year)")
    ax = plt.gca()
    fig = ax.figure
    fig.set_size_inches(7.3, 2.9)
    # The package samples every 0.1 percentage points. Resolve the zero crossing at 0.01066%.
    xmax = 0.0005
    x = np.linspace(0, xmax, 600)
    for line in ax.get_legend_handles_labels()[0]:
        mileage_share = float(line.get_label().removesuffix("%")) / 100
        line.set_data(x, smkr.adjusted_estimate(x, mileage_share, estimate=sensitivity.estimate,
                                               se=sensitivity.se, dof=sensitivity.dof))
    ax.set_xlim(0, xmax)
    ax.set_ylim(sensitivity.estimate - 3, 35)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=2))
    ax.legend(title="Remaining mileage variation explained", ncol=3, loc="upper left",
              frameon=False, fontsize=9, title_fontsize=9)
    threshold = sensitivity.sensitivity_stats["r2yd_x"]
    ax.scatter(threshold, 0, c="#007b76", s=30, zorder=5)
    ax.annotate(f"{threshold:.5%}", (threshold, 0), xytext=(-10, 7), ha="right",
                textcoords="offset points", color="#005d59", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    return plot_image(fig, width)


def question_7_pages(sensitivity, width, heading, body, subheading):
    stats = sensitivity.sensitivity_stats
    point = stats["estimate"]
    rows = [["Income benchmark", "EV ownership", "Annual mileage", "EV estimate (miles/year)"],
            ["No omitted confounding", "0%", "0%", f"{point:.2f}"]]
    once, twice = sensitivity.bounds.itertuples(index=False)
    for multiple, row in zip(sensitivity.kd, (once, twice), strict=True):
        rows.append([f"{multiple}× previous-year income", f"{row.r2dz_x:.2%}", f"{row.r2yz_dx:.2%}",
                     f"{row.adjusted_estimate:+.2f}"])
    benchmark_table = report_table(rows, [width-317, 84, 89, 144])
    benchmark_table.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 5),
                                         ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    # On the zero contour, outcome partial R² = f²(Y,D|X) × (1 - treatment R²) / treatment R².
    ownership_shares = np.array([0.02, once.r2dz_x])
    mileage_at_two_pct, mileage_at_income = stats["f2yd_x"] * (1 - ownership_shares) / ownership_shares
    rv_ci = stats["rv_qa"]
    estimate_at_ci = smkr.adjusted_estimate(rv_ci, rv_ci, estimate=point, se=sensitivity.se,
                                           dof=sensitivity.dof, reduce=sensitivity.reduce)
    with plt.rc_context({"font.size": 10, "axes.labelsize": 10}):
        estimate_plot = ev_contour(sensitivity, "estimate", width)
        t_plot = ev_contour(sensitivity, "t-value", width)
        extreme_plot = ev_extreme_plot(sensitivity, width)
    return [
        PageBreak(),
        Paragraph("Question 7 – Could omitted confounding reverse the EV estimate?", heading),
        Paragraph(f"Q6 gave the strengths of hypothetical confounding. Q7 translates each pair into an "
                  f"adjusted EV ownership coefficient, in miles per year. The triangle shows the original "
                  f"estimate of <b>{point:.2f}</b>. The diamonds show the largest upward adjustments "
                  "allowed by the two income benchmarks.", body),
        estimate_plot,
        benchmark_table,
        Paragraph("How to read the contour", subheading),
        Paragraph("Pick an ownership share on the horizontal axis and a mileage share on the vertical "
                  "axis, using the remaining variation defined in Q6. Each solid curve connects pairs "
                  "with the same adjusted estimate. The dashed red curve marks zero. At a given ownership "
                  "share, points below the red curve give a negative estimate and points above it give "
                  f"a positive one. At 2% on the ownership axis, about <b>{mileage_at_two_pct:.2%}</b> "
                  "on the mileage axis is enough to reach zero.", body),
        Paragraph(f"Suppose environmental consciousness explains <b>{once.r2dz_x:.2%}</b> of the remaining "
                  "variation in EV ownership, the 1× income benchmark. If it makes people more likely to buy "
                  f"an EV and independently drive less, explaining about <b>{mileage_at_income:.2%}</b> of the "
                  f"remaining mileage variation would erase the estimated {abs(point):.2f}-mile annual decrease. "
                  f"The 1× benchmark allows up to <b>{once.r2yz_dx:.2%}</b>, so a much weaker link with "
                  "mileage could already reverse the sign.", body),
        Paragraph("What changes in the causal conclusion?", subheading),
        Paragraph("Both scenarios allow a reversal. The adjusted estimate could reach "
                  f"<b>{once.adjusted_estimate:+.2f}</b> miles per year at 1× income strength or "
                  f"<b>{twice.adjusted_estimate:+.2f}</b> at 2×. Environmental consciousness was unmeasured, "
                  "so the direction of the causal effect remains uncertain. The official maxima "
                  "(+266.648 and +568.072) agree within 0.04 miles per year.", body),
        PageBreak(),
        Paragraph("Question 7 – Two visual checks on the Q6 results", heading),
        Paragraph("When would the 95% interval first include zero?", subheading),
        t_plot,
        Paragraph(f"At the triangle, EV owners are estimated to drive <b>{abs(point):.2f} fewer miles per "
                  f"year</b>. For a test of zero effect, t is the estimate divided by its standard error. "
                  f"Here, t = {stats['t_statistic']:.2f} means the estimate lies {abs(stats['t_statistic']):.2f} "
                  "standard errors below zero. Move diagonally to see what happens if environmental "
                  "consciousness explains equal shares of the remaining variation in ownership and mileage.", body),
        Paragraph(f"<b>When is zero compatible with the data?</b> At the dot, <b>{rv_ci:.3%}</b> on each "
                  f"axis, the estimate is still <b>{abs(estimate_at_ci):.2f} fewer miles per year</b>. "
                  "The dashed red line marks t ≈ −1.96, where the upper end of the 95% confidence interval "
                  "first reaches zero.", body),
        Paragraph(f"<b>When does the estimate itself reach zero?</b> At the square, <b>{stats['rv_q']:.3%}</b> "
                  "on each axis, the estimated difference is <b>0 miles per year</b> and t = 0. Whether a "
                  "mileage difference matters in practice depends on how many miles would change the decision.", body),
        Paragraph("What if the omitted factor explained nearly all remaining mileage?", subheading),
        extreme_plot,
        Paragraph(f"Each curve fixes the share of remaining mileage explained by the omitted factor "
                  f"and varies its link with ownership. The 100% curve crosses zero at just "
                  f"<b>{stats['r2yd_x']:.5%}</b> of remaining ownership variation. The 75% and 50% "
                  "curves cross farther to the right because a weaker mileage link requires a stronger "
                  "ownership link.", body),
        Paragraph('Plot examples adapted to the EV model from the '
                  '<link href="https://pysensemakr.readthedocs.io/en/latest/notebooks/quickstart.html#Going-further" '
                  'color="#205c87"><u>PySensemakr quickstart</u></link>.', body),
    ]


def question_8_appendix(data, model, width, heading, body, subheading, path):
    kd, ky = 0.2802, 0.1070
    sensitivity = smkr.Sensemakr(model=model, treatment="owns_ev", benchmark_covariates=["last_year_income"],
                                 kd=[kd], ky=[ky], q=1, alpha=0.05, reduce=True)
    bound = sensitivity.bounds.iloc[0]

    index = "last_year_env_consciousness_index"
    complete = pd.read_csv(MODULE_DIR / "EV_Miles_complete.csv", usecols=[*data.columns, index])
    continuous = [*STANDARDIZED_CONTROLS, index]
    complete[continuous] = StandardScaler().fit_transform(complete[continuous])
    pd.testing.assert_frame_equal(data, complete[data.columns])
    refit = smf.ols(f"{model.model.formula} + {index}", data=complete, missing="raise").fit()
    original = model.params["owns_ev"]
    measured = refit.params["owns_ev"]
    low, high = refit.conf_int().loc["owns_ev"]
    with plt.rc_context({"font.size": 10, "axes.labelsize": 10}):
        contour = ev_contour(sensitivity, "estimate", width, estimate_limits=(0.018, 0.080))

    rows = [
        ["EV ownership effect on annual mileage", "Miles per year"],
        ["Original OLS estimate (four controls)", f"{original:+.3f}"],
        ["Maximum adjusted estimate at the supplied strengths", f"{bound.adjusted_estimate:+.3f}"],
        ["OLS estimate after adding last year’s environmental consciousness", f"{measured:+.4f}"],
        ["True average treatment effect specified by the simulation", "+25"],
    ]
    return [
        PageBreak(),
        Paragraph("Appendix – Question 8 | The true data-generating process", heading),
        Paragraph(f"The exercise gives last year’s environmental consciousness a strength of "
                  f"<b>{kd:.4f}×</b> previous-year income for predicting EV ownership and "
                  f"<b>{ky:.4f}×</b> income for predicting mileage. Applying these multipliers to the "
                  f"original regression gives a maximum adjusted estimate of <b>{bound.adjusted_estimate:+.3f} "
                  f"miles per year</b>, an upward shift of {bound.adjusted_estimate-original:.2f} miles "
                  f"from the original {original:.3f}.", body),
        contour,
        Paragraph(f"The diamond marks the Q8 bound at <b>{bound.r2dz_x:.2%}</b> of remaining EV ownership "
                  f"variation and <b>{bound.r2yz_dx:.2%}</b> of remaining mileage variation. It lies above "
                  "the dashed zero contour. The official solution reports a maximum of +27.027 miles per year.", body),
        report_table(rows, [width - 100, 100]),
        Paragraph("Why does the estimate change sign?", subheading),
        Paragraph("EV ownership ← last year’s environmental consciousness →<br/>"
                  "this year’s environmental consciousness → annual mileage", path),
        Paragraph(f"People with greater environmental consciousness are more likely to own an EV and tend "
                  "to drive less. Omitting that trait attributes some of their lower mileage to EV ownership. "
                  f"Adding last year’s index blocks this path. On the same {int(refit.nobs):,} records, "
                  f"the estimated effect changes by <b>{measured-original:+.2f} miles per year</b> "
                  f"(from {original:+.2f} to {measured:+.2f}). The refit’s 95% confidence interval is "
                  f"<b>{low:+.2f} to {high:+.2f}</b> miles per year and includes the simulation’s true "
                  "average increase of 25 miles per year.", body),
    ]


def footer(canvas, doc, *, preceding_pages):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#b8c8d7"))
    canvas.line(42, 35, A4[0] - 42, 35)
    canvas.setFillColor(colors.HexColor("#42576a"))
    canvas.setFont("Helvetica", 8)
    sections = {1: "Questions 1–2", 2: "Questions 1–2", 3: "Question 3", 4: "Question 5",
                5: "Question 6", 6: "Question 6", 9: "Appendix – Question 8"}
    section = sections.get(doc.page, "Question 7")
    canvas.drawString(42, 22, f"Module 4  |  {section}  |  EV ownership and annual mileage")
    canvas.drawRightString(A4[0] - 42, 22, f"Page {preceding_pages + doc.page}")
    canvas.restoreState()


def write_module4_section(output, preceding_pages, html_path):
    graph, positions = read_course_graph(MODULE_3_DIR / "DAG.pdf")
    minimal, _, _ = identify_controls(graph)
    drawing = make_drawing(graph, positions)
    drawing.attr(dpi="220")
    figure = Image(BytesIO(drawing.pipe(format="png")))
    doc = SimpleDocTemplate(
        str(output), pagesize=A4, leftMargin=42, rightMargin=42, topMargin=42, bottomMargin=48,
        title="Module 4 Solution | Questions 1–3 and 5–8", author="Module 4 analysis",
    )
    width = doc.width - 12
    figure.drawWidth = width
    figure.drawHeight = width * figure.imageHeight / figure.imageWidth
    styles = getSampleStyleSheet()
    title = ParagraphStyle("ReportTitle", parent=styles["Title"], textColor=NAVY,
                           fontSize=20, leading=24, spaceAfter=12)
    heading = ParagraphStyle("Question", parent=styles["Heading2"], textColor=NAVY,
                             fontSize=15, leading=19, spaceAfter=9)
    subheading = ParagraphStyle("Subheading", parent=heading, fontSize=12, leading=15,
                                spaceBefore=6, spaceAfter=5)
    body = ParagraphStyle("Answer", parent=styles["BodyText"], fontSize=10.5, leading=15.5,
                          alignment=TA_JUSTIFY, spaceAfter=10)
    caption = ParagraphStyle("Caption", parent=body, fontSize=9.5, leading=13.5,
                             spaceBefore=6, textColor=colors.HexColor("#42576a"))
    cell = ParagraphStyle("Cell", fontName="Helvetica", fontSize=9.7, leading=14)
    pdfmetrics.registerFont(TTFont("PathFont", Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"))
    path = ParagraphStyle("Path", fontName="PathFont", textColor=NAVY, fontSize=10,
                          leading=16, leftIndent=12, spaceAfter=6)
    table = report_table(adjustment_rows(graph, minimal, cell), [139, 64, width - 203])

    story = [
        Paragraph("Module 4 Solution | Questions 1–2", title),
        Paragraph("Testing the assumptions behind the estimated effect of EV ownership on annual mileage", body),
        Paragraph("Question 1 – Reproduce the original causal graph", heading),
        Paragraph("I loaded the model from <b>DAG.pdf</b> in Module 3 and rendered it with "
                  "<b>PyDagitty</b>, using the same layout as the Module 3 solution. The exposure is "
                  "<b>owns_ev</b> and the outcome is <b>miles_driven</b>.", body),
        figure,
        Paragraph("The green node marks the exposure and the blue node marks the outcome. The three "
                  "dashed grey nodes are unobserved. The double-headed arrow between the two gas-price "
                  "variables represents a shared unobserved cause.", caption),
        Paragraph("The total effect includes these two paths", subheading),
        Paragraph("owns_ev → miles_driven", path),
        Paragraph("owns_ev → fixed_expenses → miles_driven", path),
        PageBreak(),
        Paragraph("Question 2 – Which additional controls preserve the total effect?", heading),
        Paragraph(f"PyDagitty identifies <b>{{{', '.join(minimal)}}}</b> as the minimal sufficient "
                  "adjustment set for the total effect of EV ownership on annual mileage. The four "
                  "controls stay in every configuration below.", body),
        table,
        Paragraph("Why fixed expenses change the comparison", subheading),
        Paragraph("At the same level of fixed expenses, EV ownership cannot change driving through "
                  "expenses. That removes one of the two causal paths shown in Module 4 Question 1. Conditioning on fixed "
                  "expenses also opens the following noncausal path when gender is left unadjusted.", body),
        Paragraph("owns_ev → fixed_expenses ← gender → miles_driven", path),
        Paragraph("Adjusting for gender as well closes this noncausal path at gender. The causal path "
                  "through expenses remains blocked, so the combination still fails the total-effect check.", body),
        Paragraph("The informative robustness test", subheading),
        Paragraph("Compare the <b>owns_ev coefficient</b> from two regressions of annual mileage fitted "
                  "to the same people. The first uses EV ownership and the four original controls. The "
                  "second adds <b>gender</b> to those same predictors. Under the graph and linear-model "
                  "assumptions, both coefficients estimate the same total effect. Similar estimates would "
                  "be consistent with that prediction. A substantial shift would call those assumptions "
                  "into question.", body),
    ]
    data, original, alternative = fit_models(minimal)
    story.extend(question_3_page(minimal, original, alternative, width, heading, body, subheading))
    story.extend(sensitivity_pages(data, original, minimal, width, heading, body, subheading, html_path))
    story.extend(question_8_appendix(data, original, width, heading, body, subheading, path))
    page_footer = partial(footer, preceding_pages=preceding_pages)
    doc.build(story, onFirstPage=page_footer, onLaterPages=page_footer)


def build_pdf(output=MODULE_DIR / "module4_solution.pdf"):
    original = MODULE_3_DIR / "module3_solution.pdf"
    info = subprocess.check_output(["pdfinfo", original], text=True)
    pages = int(next(line.split()[1] for line in info.splitlines() if line.startswith("Pages:")))
    with TemporaryDirectory(dir=output.parent) as tmp:
        section = Path(tmp) / "module4-section.pdf"
        combined = Path(tmp) / "combined.pdf"
        html = Path(tmp) / "module4_sensitivity_table.html"
        write_module4_section(section, pages, html)
        subprocess.run(["pdfunite", original, section, combined], check=True)
        combined.replace(output)
        html.replace(output.parent / html.name)
    return output


if __name__ == "__main__":
    print(build_pdf())
