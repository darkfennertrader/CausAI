"""Build the Q1–Q4 report with uv run python coding_exercise_module_3/mod3_solution.py."""

import re
import subprocess
from io import BytesIO
from itertools import combinations
from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from matplotlib import get_data_path
from pydagitty import DAG, Node
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Table, TableStyle
from sklearn.preprocessing import StandardScaler

MODULE_DIR = Path(__file__).resolve().parent
NAVY = colors.HexColor("#17324d")
PDF_PATH = MODULE_DIR / "module3_solution.pdf"
DATA_PATH = MODULE_DIR.parent / "coding_exercise_module_2" / "EV_Miles.csv"
# Each example stays open if this control alone is removed from the reported set.
PATH_EXAMPLES = {
    "age": (
        "owns_ev ← last_year_age → age → miles_driven",
        "Last year’s age influences EV ownership. Current age carries that association through to mileage.",
    ),
    "gas_price": (
        "owns_ev ← last_year_gas_price ↔ gas_price → miles_driven",
        "Earlier gas prices influence vehicle choice. A shared cause links them to current gas prices, which affect driving.",
    ),
    "last_year_income": (
        "owns_ev ← last_year_income → income → miles_driven",
        "Earlier income affects EV ownership and also affects driving through current income.",
    ),
    "urban_rural": (
        "owns_ev ← urban_rural → miles_driven",
        "Where someone lives affects both the likelihood of owning an EV and how far they drive.",
    ),
}


def read_course_graph(path: Path):
    """Read the node, role, position and edge declarations used in DAG.pdf."""
    source = subprocess.check_output(["pdftotext", "-layout", str(path), "-"], text=True)
    graph = DAG()
    positions = {}
    for raw_line in source.splitlines():
        line = raw_line.strip()
        if not line or line in {"dag {", "}"} or line.startswith("bb="):
            continue
        node = re.fullmatch(r'(\w+) \[(?:(latent|exposure|outcome),)?pos="([\d.]+),([\d.]+)"\]', line)
        if node:
            name, role, x, y = node.groups()
            variable = Node(name)
            graph.add_node(variable)
            positions[variable] = (float(x), float(y))
            if role == "latent":
                graph.latents = [*graph.latents, variable]
            elif role == "exposure":
                graph.exposures = variable
            elif role == "outcome":
                graph.outcomes = variable
            continue
        edge = re.fullmatch(r'(\w+) (->|<->) (\w+)(?: \[pos="[^"]+"\])?', line)
        if edge:
            left, arrow, right = edge.groups()
            a, b = Node(left), Node(right)
            graph.append_path(a >> b if arrow == "->" else a @ b)
            continue
        raise ValueError(f"Unrecognized line in {path.name}: {line!r}")
    graph.validate()
    return graph, positions


def make_drawing(graph, positions):
    drawing = graph.to_graphviz(
        engine="neato",
        graph_attr={"bgcolor": "white", "pad": "0.22", "splines": "true",
                    "label": "EV ownership and annual miles driven", "labelloc": "t",
                    "fontname": "Helvetica-Bold", "fontsize": "20", "fontcolor": "#203147"},
        node_attr={"fillcolor": "#f3f7fa", "color": "#42576a", "fontname": "Helvetica",
                   "fontsize": "17", "margin": "0.16,0.09"},
        edge_attr={"color": "#506579", "penwidth": "1.25", "arrowsize": "0.85"},
    )
    # PyDagitty numbers its Graphviz nodes in graph.nodes order. Keep its edges
    # and endpoint marks, and apply the coordinates from the course diagram.
    for index, variable in enumerate(graph.nodes):
        x, y = positions[variable]
        label = variable.identifier
        attrs = {"pos": f"{21*x:.3f},{-12*y:.3f}!"}
        if variable in graph.latents:
            label += "\n(latent)"
            attrs.update(fillcolor="#e3e5e8", style="filled,dashed")
        elif variable in graph.exposures:
            label += "\n(exposure)"
            attrs.update(fillcolor="#c0e9cc", penwidth="2")
        elif variable in graph.outcomes:
            label += "\n(outcome)"
            attrs.update(fillcolor="#b9ddf4", penwidth="2")
        drawing.node(f"n{index}", label=label, **attrs)
    return drawing


def identify_controls(graph):
    result = graph.adjustment_sets(effect="total", mode="minimal")
    if result.truncated or len(result.items) != 1:
        raise ValueError(f"Expected one minimal set for the course graph, got {result}")
    selected = frozenset(result.items[0])
    candidates = set(graph.nodes).difference(graph.exposures, graph.outcomes, graph.latents)
    valid = []
    tested = 0
    for size in range(len(candidates) + 1):
        for subset in combinations(candidates, size):
            tested += 1
            if graph.is_adjustment_set(subset, effect="total"):
                valid.append(frozenset(subset))
    if selected not in valid or any(not selected <= subset for subset in valid):
        raise ValueError("Exhaustive adjustment check disagrees with the minimal-set result")
    return sorted(node.identifier for node in selected), tested, len(valid)


def fit_mileage_model(controls):
    """Fit the Q3 model and retain the fitted scaler's units for Q4."""
    predictors = ["owns_ev", *controls]
    data = pd.read_csv(DATA_PATH, usecols=["miles_driven", *predictors])
    design = data[predictors].copy()
    continuous = [name for name in controls if name in {"age", "gas_price", "last_year_income"}]
    scaler = StandardScaler()
    design[continuous] = scaler.fit_transform(design[continuous])
    fit = sm.OLS(data["miles_driven"], sm.add_constant(design), missing="raise").fit()
    return fit, pd.Series(scaler.scale_, index=continuous)


def question_3_page(fit, heading, body):
    summary = fit.summary().as_text()
    print(f"Question 3 — full-sample OLS regression\n{summary}")

    estimate = fit.params["owns_ev"]
    low, high = fit.conf_int().loc["owns_ev"]
    ols_output = ParagraphStyle("OLSOutput", fontName="Courier", fontSize=8.7, leading=10.8,
                                spaceBefore=3, spaceAfter=10)
    return [
        PageBreak(),
        Paragraph("Question 3 – Full OLS regression results", heading),
        Paragraph(f"I fitted a linear regression of annual miles driven on EV ownership and the "
                  f"four controls identified in Question 2, using all {int(fit.nobs):,} records "
                  "from EV_Miles.csv. As in Module 2, I included an intercept and used "
                  "StandardScaler for age, gas price and previous-year income. EV ownership and "
                  "urban/rural residence retain their 0/1 coding.", body),
        Preformatted(summary, ols_output),
        Paragraph("Reading the results", heading),
        Paragraph(f"<b>EV ownership.</b> The owns_ev coefficient is <b>{estimate:.2f} miles "
                  "per year</b>. For people of the same age, facing the same gas price, with "
                  "the same previous-year income and the same urban/rural status, the model "
                  f"predicts <b>{abs(estimate):.2f} fewer miles per year</b> for an EV owner "
                  "than for a non-owner.", body),
        Paragraph(f"<b>Uncertainty and model fit.</b> The 95% confidence interval runs from "
                  f"{low:.2f} to {high:.2f} miles per year (standard error {fit.bse['owns_ev']:.2f}, "
                  f"two-sided p = {fit.pvalues['owns_ev']:.4f}). The interval lies entirely below "
                  f"zero. The model explains {fit.rsquared:.2%} of the variation in annual "
                  "mileage across the sample.", body),
        Paragraph("<b>Does EV ownership increase driving?</b> The estimate points to a small "
                  "average decrease. If the graph captures the relevant confounding, comparable EV "
                  "owners and non-owners exist across the adjustment variables, and the additive "
                  "linear model is correctly specified, the coefficient estimates the average "
                  "total effect of owning an EV. That includes any change in driving through "
                  "fixed expenses.", body),
    ]


def coefficient_effect(graph, exposure, adjustment):
    checks = tuple(
        graph.is_adjustment_set(adjustment, exposure=exposure, outcome=Node("miles_driven"), effect=effect)
        for effect in ("total", "direct")
    )
    return {
        (True, False): "Total causal effect",
        (True, True): "Both direct and total causal effect",
        (False, True): "Direct causal effect",
        (False, False): "Adjusted association only",
    }[checks]


def question_4_page(graph, controls, fit, scales, width, heading, body, cell):
    contrasts = {
        "age": (1, "One additional year of age reduces estimated annual driving by "
                "<b>{miles} miles</b> on average. The controls block the backdoor paths "
                "through last year’s age, satisfying the <b>backdoor criterion</b>. "
                "Age can still affect mileage through current income and fixed expenses. "
                "Those open paths prevent the single-door criterion from isolating the direct effect."),
        "gas_price": (0.10, "A $0.10 increase in gas price reduces estimated annual driving "
                      "by <b>{miles} miles</b> on average. The controls block the backdoor paths, "
                      "including the route through last year’s gas price and EV ownership. "
                      "The direct arrow is the only causal path left, so <b>both criteria</b> "
                      "hold and the direct and total effects coincide."),
        "urban_rural": (1, "With EV ownership held fixed, rural residence increases estimated "
                        "annual driving by <b>{miles} miles</b> on average relative to urban "
                        "residence. Every indirect route goes through EV ownership. Holding it "
                        "fixed blocks those routes, ruling out the total effect. With the other "
                        "controls in place, only the direct arrow remains open, satisfying the "
                        "<b>single-door criterion</b>."),
        "last_year_income": (1000, "Among people with the same age, gas price, EV ownership "
                             "and residence type, <b>$1,000 more</b> in previous-year income "
                             "predicts <b>{miles} more miles</b> annually. <b>Neither criterion "
                             "holds.</b> Holding EV ownership fixed blocks part of income’s total "
                             "effect. Paths through current income and fixed expenses remain open, "
                             "and the graph has no direct arrow from previous-year income to mileage."),
    }
    predictors = ["owns_ev", *controls]
    rows = [["Coefficient", "What it estimates", "Interpretation"]]
    label_style = ParagraphStyle("EffectLabel", fontName="Helvetica-Bold", fontSize=9.5, leading=14)
    for name, (increment, interpretation) in contrasts.items():
        adjustment = [Node(other) for other in predictors if other != name]
        difference = fit.params[name] * increment / scales.get(name, 1.0)
        rows.append([
            name,
            Paragraph(coefficient_effect(graph, Node(name), adjustment), label_style),
            Paragraph(interpretation.format(miles=f"{abs(difference):,.2f}"), cell),
        ])
    table = report_table(rows, [86, 112, width - 198])
    return [
        PageBreak(),
        Paragraph("Question 4 – Which other coefficients have a causal interpretation?", heading),
        Paragraph("For each row, PyDagitty treats that predictor as the exposure and uses the "
                  "remaining Q3 predictors, including EV ownership, as controls. The "
                  "<b>backdoor criterion</b> checks whether adjustment blocks confounding "
                  "paths while leaving all causal paths open. This identifies the total effect. "
                  "The <b>single-door criterion</b> asks whether removing the direct arrow "
                  "would leave any open path between the exposure and mileage. If every such "
                  "path is blocked, the coefficient isolates the direct effect in the assumed "
                  "linear model. Both interpretations rely on the supplied graph.", body),
        table,
        Paragraph("The mileage changes come from the Q3 fit. For the continuous predictors, "
                  "I divided each standardized coefficient by the standard deviation used by "
                  "StandardScaler and multiplied by the change shown.", body),
        Paragraph(f"The intercept, {fit.params['const']:,.2f} miles per year, is the predicted "
                  "mileage for an urban non-owner at the sample means of the three continuous "
                  "predictors. It describes a baseline prediction.", body),
    ]


def path_appendix(graph, controls, fit, scales, width, heading, body, path_style):
    notes = {
        "owns_ev": ("EV ownership", 1, "The four Q2 controls block confounding, including the "
                    "backdoor path through urban_rural. Fixed expenses can still change with "
                    "ownership. Across both open routes, the model estimates <b>{miles} fewer "
                    "miles per year</b> for an EV owner."),
        "age": ("Age", 1, "Q3 holds previous-year income fixed. Current income (the node named "
                "income) and fixed expenses can both change with age. With the backdoor paths "
                "blocked, the three open routes together give <b>{miles} fewer miles per "
                "year</b> for one additional year of age."),
        "gas_price": ("Current gas price", 0.10, "The link between this year’s and last year’s "
                      "gas prices is a backdoor route through a shared cause. Q3 blocks that "
                      "route to mileage through EV ownership. The only causal route is direct, "
                      "so <b>{miles} fewer miles per year</b> for a $0.10 price increase is "
                      "both the direct and the total effect."),
        "urban_rural": ("Urban or rural residence", 1, "Every indirect route from residence "
                        "to driving passes through EV ownership. Comparing rural and urban "
                        "residents at the same ownership status blocks both indirect routes. "
                        "On the noncausal path shown, two arrows meet at owns_ev. Holding it "
                        "fixed opens that part of the path, but adjusting for last_year_income "
                        "blocks the path farther along. The direct effect is <b>{miles} "
                        "more miles per year</b> for rural residence."),
        "last_year_income": ("Previous-year income", 1000, "Holding EV ownership fixed blocks "
                             "two of the four routes, so the coefficient misses part of the "
                             "total effect. The two open routes are indirect, and the graph "
                             "has no direct arrow from earlier income to mileage. For people "
                             "of the same age, gas price, residence type and EV status, $1,000 "
                             "higher previous-year income <b>predicts {miles} more miles per "
                             "year</b>. This is an adjusted association."),
    }
    pages = (
        ("Appendix – Paths from EV ownership, age and gas price", ("owns_ev", "age", "gas_price")),
        ("Appendix – Paths from residence and previous-year income", ("urban_rural", "last_year_income")),
    )
    # One noncausal example per predictor, shown separately from the directed routes.
    other_paths = {
        "owns_ev": (PATH_EXAMPLES["urban_rural"][0], "Blocked at urban_rural"),
        "age": ("age ← last_year_age → owns_ev → miles_driven", "Blocked at owns_ev"),
        "gas_price": ("gas_price ↔ last_year_gas_price → owns_ev → miles_driven", "Blocked at owns_ev"),
        "urban_rural": ("urban_rural → owns_ev ← last_year_income → income → miles_driven",
                        "Blocked at last_year_income"),
        "last_year_income": ("last_year_income ← last_year_age → age → miles_driven", "Blocked at age"),
    }
    subheading = ParagraphStyle("PathHeading", parent=heading, fontSize=12, leading=15)
    predictors = {Node(name) for name in ["owns_ev", *controls]}
    outcome = Node("miles_driven")
    story = []
    for title, names in pages:
        story.extend([PageBreak(), Paragraph(title, heading)])
        if names[0] == "owns_ev":
            story.append(Paragraph(
                "Read each line from left to right. It follows one causal route in the course "
                "graph from the predictor to annual mileage. An open route can carry an effect "
                "under Q3 adjustment. A blocked route passes through a variable held fixed. "
                "Q2 and Q4 also check confounding paths. The regression gives one coefficient "
                "per predictor, combining the routes when the graph identifies a causal effect.", body))
        for name in names:
            exposure = Node(name)
            adjustment = predictors - {exposure}
            label, increment, note = notes[name]
            effect = coefficient_effect(graph, exposure, adjustment)
            story.append(Paragraph(f"{label} – {effect}", subheading))
            paths = graph.paths(exposure, outcome, directed=True, max_results=None).items
            rows = [["Directed path in the course graph", "After Q3 adjustment"]]
            for path in sorted(paths, key=lambda path: len(path.nodes)):
                # A directed path has no collider; conditioning on an interior node blocks it.
                blockers = [node.identifier for node in path.nodes[1:-1] if node in adjustment]
                status = "Blocked at " + ", ".join(blockers) if blockers else "Open"
                route = " → ".join(node.identifier for node in path.nodes)
                rows.append([Paragraph(route, path_style), status])
            example, status = other_paths[name]
            rows.append(["Example noncausal path", "After Q3 adjustment"])
            rows.append([Paragraph(example, path_style), status])
            table = report_table(rows, [width - 130, 130])
            table.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 4),
                                       ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                                       ("BACKGROUND", (0, -2), (-1, -2), colors.HexColor("#dbe5ee")),
                                       ("FONTNAME", (0, -2), (-1, -2), "Helvetica-Bold")]))
            table.spaceAfter = 6
            miles = fit.params[name] * increment / scales.get(name, 1.0)
            story.extend([table, Paragraph(note.format(miles=f"{abs(miles):,.2f}"), body)])
    return story


def report_table(rows, widths):
    table = Table(rows, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf3f8")]),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    table.spaceAfter = 14
    return table


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#b8c8d7"))
    canvas.line(42, 35, A4[0] - 42, 35)
    canvas.setFillColor(colors.HexColor("#42576a"))
    canvas.setFont("Helvetica", 8)
    canvas.drawString(42, 22, "Module 3  |  Questions 1–4  |  EV ownership and annual mileage")
    canvas.drawRightString(A4[0] - 42, 22, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf():
    graph, positions = read_course_graph(MODULE_DIR / "DAG.pdf")
    controls, tested, valid_count = identify_controls(graph)
    drawing = make_drawing(graph, positions)
    drawing.attr(dpi="190")
    figure = Image(BytesIO(drawing.pipe(format="png")))
    doc = SimpleDocTemplate(
        str(PDF_PATH), pagesize=A4, leftMargin=42, rightMargin=42, topMargin=42, bottomMargin=48,
        title="Module 3 Solution | Questions 1–4", author="Module 3 analysis",
    )
    width = doc.width - 12  # SimpleDocTemplate's frame has 6 pt of padding on each side.
    figure.drawWidth, figure.drawHeight = width, width * figure.imageHeight / figure.imageWidth

    styles = getSampleStyleSheet()
    title = ParagraphStyle("ReportTitle", parent=styles["Title"], textColor=NAVY,
                           fontSize=20, leading=24, spaceAfter=12)
    heading = ParagraphStyle("Question", parent=styles["Heading2"], textColor=NAVY,
                             fontSize=15, leading=19, spaceBefore=8, spaceAfter=9)
    body = ParagraphStyle("Answer", parent=styles["BodyText"], fontSize=10.5, leading=15.5,
                          alignment=TA_JUSTIFY, spaceAfter=10)
    caption = ParagraphStyle("Caption", parent=body, textColor=colors.HexColor("#42576a"),
                             fontSize=9, leading=13, spaceBefore=5)
    cell = ParagraphStyle("Cell", parent=body, fontSize=9.5, leading=14, spaceAfter=0)
    pdfmetrics.registerFont(TTFont("PathFont", Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"))
    path_style = ParagraphStyle("Path", parent=cell, fontName="PathFont", fontSize=9,
                                textColor=NAVY, spaceAfter=4)
    rows = [["Control", "An example path it blocks"]]
    for name in controls:
        path, explanation = PATH_EXAMPLES[name]
        rows.append([name, [Paragraph(path, path_style), Paragraph(explanation, cell)]])
    table = report_table(rows, [96, width - 96])
    story = [
        Paragraph("Module 3 Solution | Questions 1–4", title),
        Paragraph("Estimating the effect of owning an EV on annual miles driven", body),
        Paragraph("Question 1 – Reproduce the causal graph", heading),
        Paragraph("I loaded the Dagitty model from <b>DAG.pdf</b> into PyDagitty. "
                  "The green node, <b>owns_ev</b>, is the exposure. The blue node, "
                  "<b>miles_driven</b>, is the outcome. The arrows represent the causal "
                  "assumptions supplied in the exercise.", body),
        figure,
        Paragraph("The three dashed grey nodes represent unobserved variables. "
                  "The double-headed arrow between last year’s and this year’s gas prices "
                  "represents an unobserved cause they share.", caption),
        Paragraph("Two causal paths connect EV ownership to mileage. One goes directly "
                  "to annual miles driven. The other goes through fixed expenses, which "
                  "can change when a person switches vehicles. Both paths contribute to "
                  "the total effect considered in Question 2.", body),
        PageBreak(),
        Paragraph("Question 2 – Identify the minimal sufficient adjustment set", heading),
        Paragraph("Yes. Under the assumptions in the supplied graph, the unique minimal "
                  "sufficient adjustment set for the total effect of <b>owns_ev</b> on "
                  f"<b>miles_driven</b> is <b>{{{', '.join(controls)}}}</b>.", body),
        Paragraph("Together these controls block all backdoor paths between EV ownership "
                  "and annual mileage. Removing any one control leaves at least one such "
                  "path open. Each row shows a path that would reopen.", body),
        table,
        Paragraph("The total effect includes changes in driving that occur through "
                  "<b>fixed_expenses</b>. Adjusting for fixed expenses would block that "
                  "part of the effect. The graph shows that <b>gender</b> affects mileage, "
                  "but the four selected controls already block every backdoor path.", body),
        Paragraph("I used PyDagitty’s adjustment_sets method with effect='total' and "
                  f"mode='minimal'. Checking all {tested} candidate sets with "
                  f"is_adjustment_set found {valid_count} sufficient sets. Adding gender "
                  "to the four controls above gives the only other sufficient set.", caption),
    ]
    fit, scales = fit_mileage_model(controls)
    story.extend(question_3_page(fit, heading, body))
    story.extend(question_4_page(graph, controls, fit, scales, width, heading, body, cell))
    story.extend(path_appendix(graph, controls, fit, scales, width, heading, body, path_style))
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"{PDF_PATH}\nMinimal sufficient set: {', '.join(controls)}")


if __name__ == "__main__":
    build_pdf()
