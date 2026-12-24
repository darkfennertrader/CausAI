"""Run .venv/bin/python Module_2/section_1/mod1_solution.py to update Q5–Q7.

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
Q7_TITLE = "Question 7 – Introducing treatment effect heterogeneity"
FORMULA = "miles_driven ~ owns_ev + " + " + ".join(CONTROLS)
INTERACTION = "owns_ev:urban_rural"


def paired_predictions(model, data):
    # Apply Q4 to the same drivers under both ownership scenarios.
    profiles = data[CONTROLS].copy()
    profiles["owns_ev"] = 1
    ev = model.predict(profiles)
    profiles["owns_ev"] = 0
    gasoline = model.predict(profiles)
    return ev, gasoline


def estimate_ate(data):
    model = smf.ols(FORMULA, data=data, missing="raise").fit()
    ev, gasoline = paired_predictions(model, data)
    differences = ev - gasoline
    np.testing.assert_allclose(differences, model.params["owns_ev"], rtol=1e-10)
    return model, ev.mean(), gasoline.mean(), differences.mean()


def estimate_cates(data):
    model = smf.ols(f"{FORMULA} + {INTERACTION}", data=data, missing="raise").fit()
    # Estimate the rural sum jointly so its interval includes coefficient covariance.
    contrasts = model.t_test(["owns_ev", f"owns_ev + {INTERACTION}", INTERACTION])
    urban, rural, difference = contrasts.effect
    np.testing.assert_allclose(rural - urban, difference)
    ev, gasoline = paired_predictions(model, data)
    np.testing.assert_allclose(ev - gasoline, urban + difference * data["urban_rural"], rtol=1e-10)
    return contrasts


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


def formula_image(expression, width):
    buffer = BytesIO()
    math_to_image(expression, buffer, format="png", dpi=500, color="#17324d")
    buffer.seek(0)
    equation = Image(buffer)
    equation.drawWidth = width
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


def question_7(model, contrasts, width, heading, subheading, body):
    urban, rural, difference = contrasts.effect
    labels = ["Urban (x = 0)", "Rural (x = 1)", "Rural minus urban"]
    sign = "−" if difference < 0 else "+"
    calculations = [f"{urban:.2f} {sign} {abs(difference):.2f} × {x}" for x in (0, 1)]
    calculations.append("Interaction coefficient")
    rows = [["Comparison", "Calculation", "Miles/year", "95% confidence interval"]]
    for label, calculation, estimate, (low, high) in zip(
        labels, calculations, contrasts.effect, contrasts.conf_int()
    ):
        rows.append([label, calculation, f"{estimate:+.2f}", f"{low:+.2f} to {high:+.2f}"])

    return [
        PageBreak(),
        Paragraph(Q7_TITLE, heading),
        Paragraph("<b>Is the Q5 regression appropriate for estimating a conditional average treatment "
                  "effect (CATE)?</b> Only if we can assume the same average EV effect across the "
                  "subgroups of interest. With no treatment interactions, Q5 allows different baseline "
                  "mileage but forces every CATE to equal the ATE. It therefore predicts "
                  f"<b>{model.params['owns_ev']:+.2f} miles per year</b> for both groups and cannot "
                  "tell us whether the EV effect differs between urban and rural drivers.", body),
        Paragraph("1. Allow the EV effect to differ between urban and rural drivers", subheading),
        Paragraph("In the lecture’s notation, <b>Z</b> is the full adjustment set from Q3 "
                  "(X<sub>1</sub> in Q4). Choose <b>X = urban_rural</b> to define the subgroup. "
                  "The remaining controls are age, env_consciousness_index, gas_price and "
                  "last_year_income. We keep all five controls and add one interaction, "
                  "<b>owns_ev × urban_rural</b>.", body),
        formula_image(r"$m(t,x,z_{-X})=\beta_0+\beta_1t+\gamma^\top z_{-X}"
                      r"+\beta_6x+\beta_7(t\,x)$", 322),
        Paragraph("Here t is EV ownership, x is 0 for urban drivers or 1 for rural drivers, and "
                  "Z<sub>−X</sub> contains the other four controls. The term β<sub>6</sub>x allows "
                  "different baseline mileage. The interaction β<sub>7</sub>tx allows different EV "
                  "effects. Switching t from 0 to 1 at a fixed profile gives", body),
        formula_image(r"$m(1,x,z_{-X})-m(0,x,z_{-X})=\beta_1+\beta_7x.$", 275),
        Paragraph("2. Why does the outer average drop out?", subheading),
        Paragraph("The other four controls affect predicted mileage equally under both ownership "
                  "scenarios, so their terms cancel. Once we fix x, every driver in that subgroup "
                  "has the same fitted difference. Averaging it over the remaining profiles within "
                  "that subgroup gives the same number.", body),
        formula_image(r"$\mathrm{CATE}(x)=\mathbb{E}_{Z_{-X}\mid X=x}"
                      r"[\beta_1+\beta_7x]=\beta_1+\beta_7x.$", 300),
        Paragraph("3. Example using the exercise data", subheading),
        Paragraph(f"Refitting OLS on the same {int(model.nobs):,} drivers gives an <b>owns_ev</b> "
                  f"coefficient of <b>{urban:+.2f}</b> for urban drivers. The interaction coefficient "
                  f"of <b>{difference:+.2f}</b> measures the rural EV effect minus the urban EV effect.", body),
        formula_image(rf"$\widehat{{\mathrm{{CATE}}}}(x)={urban:.2f}{difference:+.2f}x.$", 205),
        results_table(rows, [width - 362, 118, 95, 149]),
        Paragraph("<b>Interpretation.</b> Under Q4’s causal assumptions and this model, EV ownership "
                  f"increases urban driving by an estimated {urban:.2f} miles per year. The rural "
                  f"estimate is {rural:+.2f} miles, but its interval includes zero. The data support "
                  "a difference between the two effects while leaving the direction of the rural effect "
                  "uncertain.", body),
        Paragraph("<b>For the population ATE</b>, we would still average the two subgroup effects "
                  "using the urban and rural shares of the target population.", body),
    ]


def write_results(path, page_number, model, ev_mean, gas_mean, ate, contrasts):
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
        formula_image(r"$\widehat{\mathbb{E}}[Y\mid T,X_1]"
                      r"=\hat{\beta}_0+\hat{\beta}_1 T+\hat{\gamma}^{\top}X_1$", 218),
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
    story.extend(question_7(model, contrasts, doc.width - 12, heading, subheading, body))
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def pdf_pages(path):
    text = subprocess.check_output(["pdftotext", "-layout", path, "-"], text=True)
    return text.rstrip("\f").split("\f")


def update_report(model, ev_mean, gas_mean, ate, contrasts):
    pages = pdf_pages(REPORT)
    index = next((i for i, page in enumerate(pages) if Q5_TITLE in page), len(pages))
    end = index
    titles = (Q5_TITLE, Q6_TITLE, Q7_TITLE)
    for title in titles:
        if end < len(pages) and title in pages[end]:
            end += 1
    with TemporaryDirectory(dir=HERE) as folder:
        question = Path(folder) / "q5-q7.pdf"
        combined = Path(folder) / "combined.pdf"
        write_results(question, index + 1, model, ev_mean, gas_mean, ate, contrasts)
        command = ["mutool", "merge", "-o", combined, REPORT, f"1-{index}", question]
        if end < len(pages):
            command.extend([REPORT, f"{end + 1}-{len(pages)}"])
        subprocess.run(command, check=True)
        updated = pdf_pages(combined)
        if any(title not in updated[index + i] for i, title in enumerate(titles)):
            raise ValueError("Expected consecutive pages for Questions 5, 6 and 7.")
        if updated[:index] != pages[:index] or updated[index + len(titles):] != pages[end:]:
            raise ValueError("Other questions changed during the PDF merge.")
        combined.replace(REPORT)


if __name__ == "__main__":
    data = pd.read_csv(HERE / "data_EV_case.csv", usecols=["miles_driven", "owns_ev", *CONTROLS])
    model, ev_mean, gas_mean, ate = estimate_ate(data)
    contrasts = estimate_cates(data)
    print(model.summary())
    print(f"Mean predicted miles with an EV = {ev_mean:,.4f}")
    print(f"Mean predicted miles with a gasoline car = {gas_mean:,.4f}")
    print(f"Estimated ATE = {ate:+.4f} miles per driver per year")
    print("Q7 contrasts in order: urban, rural, rural minus urban")
    print(contrasts)
    update_report(model, ev_mean, gas_mean, ate, contrasts)
