"""Run with .venv/bin/python section_1/mod1_solution.py to update Q5 and Q6 in the course report.

The PDF step uses pdftotext and mutool to preserve the other questions on reruns.
"""

import subprocess
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.mathtext import math_to_image
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Table, TableStyle


HERE = Path(__file__).resolve().parent
REPORT = HERE / "module1_solution.pdf"
CONTROLS = ["age", "env_consciousness_index", "gas_price", "last_year_income", "urban_rural"]
NAVY = colors.HexColor("#17324d")
Q5_TITLE = "Question 5 – How does EV ownership affect annual mileage?"
Q6_TITLE = "Question 6 – What does the regression assume about mileage?"


def estimate_ate():
    data = pd.read_csv(HERE / "data_EV_case.csv", usecols=["miles_driven", "owns_ev", *CONTROLS])
    formula = "miles_driven ~ owns_ev + " + " + ".join(CONTROLS)
    model = smf.ols(formula, data=data, missing="raise").fit()

    # Apply Q4 to the same drivers under both ownership scenarios.
    profiles = data[CONTROLS].copy()
    profiles["owns_ev"] = 1
    ev = model.predict(profiles)
    profiles["owns_ev"] = 0
    gasoline = model.predict(profiles)
    differences = ev - gasoline
    np.testing.assert_allclose(differences, model.params["owns_ev"], rtol=1e-10)
    return model, ev.mean(), gasoline.mean(), differences.mean()


def results_table(rows, widths):
    table = Table(rows, colWidths=widths)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf3f8")]),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    table.spaceAfter = 9
    return table


def fitted_cef():
    # Keep the control vector and coefficients in the notation used in Q4.
    buffer = BytesIO()
    math_to_image(
        r"$\widehat{\mathbb{E}}[Y\mid T,X_1]"
        r"=\hat{\beta}_0+\hat{\beta}_1 T+\hat{\gamma}^{\top}X_1$",
        buffer, format="png", dpi=500, color="#17324d",
    )
    buffer.seek(0)
    equation = Image(buffer)
    equation.drawWidth = 218
    equation.drawHeight = equation.drawWidth * equation.imageHeight / equation.imageWidth
    equation.spaceAfter = 10
    return equation


def question_6(model, width, heading, subheading, body):
    # Compare the first illustrative driver in Q4 with an otherwise identical rural driver.
    profiles = pd.DataFrame({
        "age": 35, "env_consciousness_index": 60, "gas_price": 3.20, "last_year_income": 50000,
        "urban_rural": [0, 1, 0, 1], "owns_ev": [0, 0, 1, 1],
    })
    urban_gas, rural_gas, urban_ev, rural_ev = model.predict(profiles)
    gap = model.params["owns_ev"]
    rows = [["Driver profile", "Gasoline miles/year", "EV miles/year", "EV difference"]]
    for name, gas, ev in [("Urban (urban_rural = 0)", urban_gas, urban_ev),
                          ("Rural (urban_rural = 1)", rural_gas, rural_ev)]:
        rows.append([name, f"{gas:,.2f}", f"{ev:,.2f}", f"{ev-gas:+.2f}"])

    return [
        PageBreak(),
        Paragraph(Q6_TITLE, heading),
        Paragraph(f"Q5 predicts <b>{gap:.2f} additional miles per year</b> for every driver profile "
                  "when we switch owns_ev from 0 to 1. The data determine the size of this difference. "
                  "The model forces it to be the same for every profile.", body),
        Paragraph("1. What assumptions did we make?", subheading),
        Paragraph("<b>Linearity.</b> Holding the other variables fixed, each continuous control has a "
                  "constant slope. For example, the fitted age slope is "
                  f"<b>{model.params['age']:+.2f} miles per year of age</b>. The model therefore predicts "
                  f"the same {abs(10 * model.params['age']):.2f}-mile decrease in annual mileage when "
                  "comparing ages 30 and 40 as when comparing ages 60 and 70. It also uses one slope "
                  "each for environmental consciousness, gas price and previous-year income.", body),
        Paragraph("<b>Additivity.</b> Each variable contributes a separate term. There are no interactions, "
                  "so the model allows urban and rural drivers to have different baseline mileages, "
                  "but imposes the same EV difference on both groups.", body),
        Paragraph("2. What does this imply for the driver in Q4?", subheading),
        Paragraph("For the first illustrative driver in Q4, vary only urban_rural and owns_ev. Q5 predicts "
                  "mileage at age 35, an environmental index of 60, a gas price of $3.20 and previous-year "
                  "income of $50,000.", body),
        results_table(rows, [width - 307, 115, 96, 96]),
        Paragraph("3. How realistic are these assumptions?", subheading),
        Paragraph("<b>Nonlinear relationships.</b> A straight line is a useful first approximation, but "
                  "mileage might rise during working life and fall sharply at retirement. An extra $1,000 "
                  "of income might matter less at higher incomes. Drivers might cut back on trips only "
                  "once gas prices cross a threshold.", body),
        Paragraph("<b>Interactions.</b> Higher gas prices might reduce mileage more for gasoline drivers "
                  "than for EV drivers. The EV difference would then depend on gas price. It could also "
                  "vary by age, urban_rural or environmental consciousness.", body),
        Paragraph("4. How could this affect the estimated ATE?", subheading),
        Paragraph("<b>Residual confounding.</b> If EV ownership varies by age and the fitted line misses "
                  "the drop in mileage at retirement, the regression may attribute some age-related "
                  "differences to EV ownership. That remaining bias is called residual confounding.", body),
        Paragraph("<b>Different effects across drivers.</b> If the EV effect varies, OLS can give some "
                  "profiles more weight than their population share. Q4 gives each driver equal weight, "
                  f"but averaging identical fitted differences of <b>{gap:+.2f}</b> cannot undo that "
                  "weighting. The coefficient may then have no clear causal interpretation.", body),
        Paragraph("<b>Identification and estimation.</b> In Q3, the DAG tells us which variables to "
                  "adjust for. Q4 specifies which comparisons to average to identify the ATE. Q5 uses "
                  "regression to estimate those comparisons. Even with the right controls, a poor model "
                  "for expected mileage can make "
                  "the estimated ATE <b>too high or too low</b>. The confidence interval describes "
                  "sampling uncertainty and cannot measure this bias.", body),
    ]


def write_results(path, page_number, model, ev_mean, gas_mean, ate):
    def footer(canvas, doc):
        canvas.setStrokeColor(colors.HexColor("#b8c8d7"))
        canvas.line(48, 50, A4[0] - 48, 50)
        canvas.setFillColor(colors.HexColor("#42576a"))
        canvas.setFont("Helvetica", 9)
        canvas.drawString(48, 35, "Section 1   |   Module 1   |   EV ownership and annual mileage")
        canvas.drawRightString(A4[0] - 48, 35, f"Page {page_number + doc.page - 1}")

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=42, rightMargin=42,
                            topMargin=42, bottomMargin=55)
    heading = ParagraphStyle("Question", fontName="Helvetica-Bold", textColor=NAVY,
                             fontSize=15, leading=19, spaceAfter=10)
    body = ParagraphStyle("Answer", fontName="Helvetica", fontSize=10.5, leading=14.5,
                          alignment=TA_JUSTIFY, spaceAfter=9)
    subheading = ParagraphStyle("Results", parent=heading, fontSize=12, leading=15, spaceAfter=6)
    output = ParagraphStyle("Statsmodels", fontName="Courier", fontSize=8.6, leading=10.4)
    low, high = model.conf_int().loc["owns_ev"]
    table = results_table([
        ["Adjustment set", "EV coefficient", "95% interval (miles/year)", "R²"],
        ["Set 1 from Q4", f"{model.params['owns_ev']:+.4f}", f"{low:+.2f} to {high:+.2f}",
         f"{model.rsquared:.4f}"],
    ], [doc.width - 312, 95, 150, 55])
    story = [
        Paragraph(Q5_TITLE, heading),
        Paragraph(f"I fitted an ordinary least squares (OLS) regression in Python using all {int(model.nobs):,} "
                  "drivers in data_EV_case.csv. The fitted <b>conditional expectation function (CEF)</b> "
                  "predicts mean annual mileage (Y = miles_driven) for a given EV ownership status (T) and driver "
                  "profile (X<sub>1</sub>).", body),
        fitted_cef(),
        Paragraph("Here T is <b>owns_ev</b> (1 for EV, 0 for gasoline). X<sub>1</sub> contains the five "
                  f"controls from Q4 in their original units ({', '.join(CONTROLS)}).", body),
        table,
        Paragraph(f"<b>The estimated average treatment effect is {ate:+.2f} miles per driver per year.</b> "
                  "Under the causal assumptions in Q4 and an adequate additive linear model, owning an EV "
                  f"instead of a gasoline car increases annual driving by about {ate:.0f} miles on average. "
                  f"The 95% confidence interval runs from {low:.2f} to {high:.2f} additional miles per year.", body),
        Paragraph(f"<b>Checking the calculation from Q4.</b> Keeping each driver’s five controls fixed, "
                  f"the model predicts an average of {ev_mean:,.2f} miles with an EV and {gas_mean:,.2f} "
                  f"with a gasoline car. Averaging the paired differences gives {ate:+.4f} miles per year, "
                  "equal to the <b>owns_ev</b> coefficient below.", body),
        Paragraph("Full OLS results with adjustment set 1", subheading),
        Preformatted(model.summary().as_text(), output),
    ]
    story.extend(question_6(model, doc.width - 12, heading, subheading, body))
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def pdf_pages(path):
    text = subprocess.check_output(["pdftotext", "-layout", path, "-"], text=True)
    return text.rstrip("\f").split("\f")


def update_report(model, ev_mean, gas_mean, ate):
    pages = pdf_pages(REPORT)
    index = next((i for i, page in enumerate(pages) if Q5_TITLE in page), len(pages))
    end = index
    for title in (Q5_TITLE, Q6_TITLE):
        if end < len(pages) and title in pages[end]:
            end += 1
    with TemporaryDirectory(dir=HERE) as folder:
        question = Path(folder) / "q5-q6.pdf"
        combined = Path(folder) / "combined.pdf"
        write_results(question, index + 1, model, ev_mean, gas_mean, ate)
        command = ["mutool", "merge", "-o", combined, REPORT, f"1-{index}", question]
        if end < len(pages):
            command.extend([REPORT, f"{end + 1}-{len(pages)}"])
        subprocess.run(command, check=True)
        updated = pdf_pages(combined)
        if Q5_TITLE not in updated[index] or Q6_TITLE not in updated[index + 1]:
            raise ValueError("Expected consecutive pages for Questions 5 and 6.")
        if updated[:index] != pages[:index] or updated[index + 2:] != pages[end:]:
            raise ValueError("Other questions changed during the PDF merge.")
        combined.replace(REPORT)


if __name__ == "__main__":
    model, ev_mean, gas_mean, ate = estimate_ate()
    print(model.summary())
    print(f"Mean predicted miles with an EV = {ev_mean:,.4f}")
    print(f"Mean predicted miles with a gasoline car = {gas_mean:,.4f}")
    print(f"Estimated ATE = {ate:+.4f} miles per driver per year")
    update_report(model, ev_mean, gas_mean, ate)
