"""Run python3 Module_2/section_3/mod3_solution.py to reproduce the PDF.
Uses pdflatex with TikZ and pdftotext. All examples are illustrative.
"""

from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

OUTPUT = Path(__file__).resolve().with_name("module3_solution.pdf")

PREAMBLE = r"""
\documentclass[11pt,a4paper]{article}
\usepackage[left=48bp,right=48bp,top=46bp,bottom=65bp,footskip=31bp]{geometry}
\usepackage[T1]{fontenc}
\usepackage{helvet,courier,amsmath,amssymb}
\usepackage[table]{xcolor}
\usepackage{array,tabularx,ragged2e,fancyhdr,tikz}
\usetikzlibrary{arrows.meta}
\usepackage[hidelinks,pdftitle={Module 3 Solution},pdfsubject={Theoretical exercises}]{hyperref}
\renewcommand{\familydefault}{\sfdefault}
\definecolor{navy}{HTML}{17324D}
\definecolor{stripe}{HTML}{EDF3F8}
\definecolor{ruleblue}{HTML}{8AAEC6}
\definecolor{teal}{HTML}{126962}
\definecolor{mint}{HTML}{E7F3F1}
\definecolor{amber}{HTML}{934A11}
\definecolor{sand}{HTML}{FFF1DD}
\pagestyle{fancy}\fancyhf{}
\renewcommand{\headrulewidth}{0pt}
\renewcommand{\footrulewidth}{0.5pt}
\renewcommand{\footrule}{\color{ruleblue}\hrule width\headwidth height0.5pt\vskip 6pt}
\fancyfoot[L]{\color{navy}\fontsize{9}{11}\selectfont Section 3\enspace $|$\enspace Module 3\enspace $|$\enspace Theoretical exercises}
\fancyfoot[R]{\color{navy}\fontsize{9}{11}\selectfont Page \thepage}
\setlength{\parindent}{0pt}
\setlength{\parskip}{7pt}
\setlength{\tabcolsep}{7pt}
\setlength{\emergencystretch}{1em}
\newcommand{\titleline}{\noindent\makebox[\linewidth][c]{\color{navy}\fontsize{17}{20}\selectfont\bfseries Module 3 Solution}\par\vspace{11pt}}
\newcommand{\question}[2]{\pdfbookmark[1]{Question #1}{question#1}%
{\color{navy}\fontsize{13}{16}\selectfont\bfseries Question #1 -- #2\par}}
\newcommand{\continued}[2]{{\color{navy}\fontsize{13}{16}\selectfont\bfseries Question #1 continued -- #2\par}}
\newcommand{\sub}[1]{\par\vspace{4pt}{\color{navy}\fontsize{11.6}{14}\selectfont\bfseries #1\par}\vspace{-2pt}}
\newcommand{\eq}[1]{\par\noindent\makebox[\linewidth][c]{\color{navy}\large$\displaystyle #1$}\par}
\newcommand{\hd}[1]{\textcolor{white}{\textbf{#1}}}
\newcommand{\tabfont}{\hyphenpenalty=10000 \fontsize{10.1}{13.4}\selectfont\renewcommand{\arraystretch}{1.44}}
\newcolumntype{L}[1]{>{\RaggedRight\arraybackslash}p{#1}}
\newcolumntype{R}{>{\RaggedRight\arraybackslash}X}
\newcolumntype{M}[1]{>{\centering\arraybackslash}p{#1}}
\newcommand{\E}{\mathbb{E}}
\tikzset{
  every node/.style={font=\fontsize{10}{12}\selectfont,align=center},
  box/.style={rounded corners=3pt,draw=navy,fill=stripe,text=navy,minimum height=27pt,inner xsep=7pt},
  treat/.style={box,draw=teal,fill=mint,text=teal},
  latent/.style={box,draw=amber,fill=sand,text=amber,dashed},
  edge/.style={-{Stealth[length=5.8pt,width=4.7pt]},line width=1pt,draw=navy},
  sharedcause/.style={{Stealth[length=6pt,width=5pt]}-{Stealth[length=6pt,width=5pt]},
    draw=amber,line width=1.5pt,line cap=round,dash pattern=on 0pt off 3.8pt},
  cluster/.style={rounded corners=5pt,draw=ruleblue,fill=stripe,line width=.8pt},
  labeltext/.style={font=\fontsize{9.5}{11}\selectfont\bfseries,text=navy}}
\newenvironment{diagram}{\par\vspace{4pt}\noindent\begin{minipage}{\linewidth}\centering
\begin{tikzpicture}[x=1bp,y=1bp]}{\end{tikzpicture}\end{minipage}\par\vspace{5pt}}
\begin{document}
\fontsize{10.8}{14.8}\selectfont
"""


def table(headers, columns, rows):
    lines = [r"\par\begingroup\tabfont\rowcolors{2}{white}{stripe}",
             r"\begin{tabularx}{\linewidth}{" + columns + "}",
             r"\rowcolor{navy}" + " & ".join(r"\hd{" + h + "}" for h in headers) + r" \\[2pt]"]
    for row in rows:
        if len(row) != len(headers):
            raise ValueError(f"Wrong number of table cells: {row}")
        lines.append(" & ".join(row) + r" \\[4pt]")
    lines.append(r"\end{tabularx}\endgroup\par")
    return "\n".join(lines)


def diagram(nodes, edges):
    """Use named nodes and explicit positions to keep the arrows readable."""
    lines = [r"\begin{diagram}"]
    for name, style, x, y, label in nodes:
        lines.append(rf"\node[{style}] ({name}) at ({x},{y}) {{{label}}};")
    for start, end, bend in edges:
        lines.append(rf"\draw[edge] ({start}) to[{bend}] ({end});")
    return "\n".join(lines + [r"\end{diagram}"])


Q1 = r"""
\question{1}{What do consistency and no interference require?}
Let $T_i=1$ if driver $i$ receives an EV and $T_i=0$ if the driver receives a gasoline car. Let $Y_i$ be the miles driven over the following year. The two assumptions address different questions about the potential outcome $Y_i(t)$.

\sub{1. Consistency connects the observed outcome to the treatment received}
\eq{T_i=t\quad\Longrightarrow\quad Y_i=Y_i(t),\qquad t\in\{0,1\}.}
If Mario receives the EV specified in the study, his recorded mileage is his potential mileage under that EV strategy. We still do not observe how far he would have driven with the gasoline car.

For a binary treatment, the same statement can be written as
\eq{Y_i=T_iY_i(1)+(1-T_i)Y_i(0).}
\textbf{What can go wrong?} Suppose the label EV covers both a short-range car with restricted charging access and a long-range car with home charging. If Mario would drive different distances under those versions, the label alone leaves $Y_i(1)$ ambiguous. The estimate may depend on the mix of vehicles in the data and need not answer a question about a particular EV programme.

\textbf{How to address it.} Specify which vehicle and charging arrangements the intervention provides, or define the distribution of versions that the policy would offer.

\sub{2. No interference concerns other drivers' assignments}
Write $\mathbf{t}=(t_1,\ldots,t_n)$ for everyone's treatment assignments. For any two assignments that leave driver $i$'s own treatment unchanged, no interference requires
\eq{t_i=t'_i\quad\Longrightarrow\quad Y_i(\mathbf{t})=Y_i(\mathbf{t}').}
We can then write $Y_i(t_1,\ldots,t_n)=Y_i(t_i)$. Holding Mario's car fixed, changing the cars assigned to other drivers would leave his mileage unchanged.

\textbf{What can go wrong?} If many neighbours switch to EVs, queues at shared chargers could cause Mario to skip trips. Even for exactly the same EV, his mileage could depend on how many neighbours receive one.

\textbf{Consequence.} A single $Y_i(1)$ no longer describes every scenario. We could define $Y_i(t,s)$, where $s$ is the share of neighbours assigned EVs, and compare treatments at a fixed $s$. A policy that changes everyone's vehicle could have a different effect.

\sub{A quick way to distinguish the assumptions}
""" + table(["What changes while Mario's EV label stays fixed?", "Assumption at risk"],
            "R L{149pt}", [
                ("The version of the EV or the charging package he receives.", "Consistency"),
                ("His neighbours' assignments, which affect his access to chargers.", "No interference"),
            ])


Q2 = r"""
\question{2}{How does target trial emulation improve an observational study?}
\textbf{Target trial emulation} starts by writing the protocol for the randomized trial we would ideally run. We then describe how the available observational records can reproduce each part of that trial and where they fall short. This makes the causal question precise before we choose a regression.

\sub{An example protocol for the EV question}
Suppose we want to estimate how the choice of a car today affects the distance a driver travels over the next year. The following protocol illustrates the design decisions.
""" + table(["Component", "What it specifies", "Example for annual mileage"],
            "L{105pt} L{128pt} R", [
    ("Target population", "Who the answer should apply to.", "Drivers replacing their primary car in a region where both options are available."),
    ("Eligibility criteria", "Who can enter at baseline.", "Licensed drivers due to replace a car, with prior mileage recorded and access to both vehicle types."),
    ("Treatment strategies", "Which interventions we compare.", "Start with a specified EV or a comparable gasoline car under defined access and cost conditions."),
    ("Assignment", "How each driver enters a treatment group.", "The trial assigns cars at random. In the records, drivers choose. We adjust for baseline common causes of choice and mileage."),
    ("Time zero", "When eligibility, assignment and follow-up align.", "At handover, confirm eligibility, assign the vehicle and start follow-up together for both groups."),
    ("Follow-up", "How long we observe drivers and how we handle losses.", "Follow both groups for 12 months from handover. Record losses to follow-up and their reasons."),
    ("Outcome", "What we measure and in which units.", "Total miles driven by each driver over those 12 months, using the same measurement method in both groups."),
    ("Causal contrast", "Which effect we want.", "Mean difference in miles if all eligible drivers started with an EV versus gasoline, regardless of later switches."),
    ("Analysis plan", "How we will estimate that contrast.", "Predict mileage under each initial choice, average the paired differences and assess uncertainty and missing outcomes."),
]) + r"""
\sub{Why align eligibility, assignment and follow-up?}
\textbf{Practical value.} Classifying anyone who buys an EV by December as an EV driver from January would count pre-purchase mileage as exposed. The common time zero prevents that mismatch. Emulating the protocol still leaves us responsible for explaining why confounding is adequately controlled.
"""


Q2_ASSUMPTIONS = r"""
\continued{2}{Which assumptions make the comparison credible?}
The protocol defines the effect we want. To estimate it from observational records, we must also explain why comparing drivers who chose different cars can tell us what would have happened under each strategy.

\sub{Four assumptions to assess before fitting the regression}
""" + table(["Assumption", "How it could fail in the EV study", "How to respond"],
            "L{109pt} L{157pt} R", [
    (r"\textbf{Consistency}",
     "The records group EVs with different ranges and charging arrangements under one label. These versions could change how far the same driver travels.",
     "Check which vehicle and charging details the records contain. Specify the version of each strategy or define the mix of versions the intervention would provide."),
    (r"\textbf{No interference}",
     "Neighbours adopting EVs could increase queues at shared chargers and reduce a driver's mileage even when the driver's own car stays the same.",
     "Identify drivers who share charging facilities. If spillovers are plausible, define an effect at a given level of local EV adoption and model that exposure explicitly."),
    (r"\textbf{Positivity}",
     "For some combinations of income and location, drivers may have no realistic opportunity to choose an EV.",
     "Check whether both choices are available and represented across profiles. If necessary, restrict the target to drivers with both options and report who was excluded."),
    (r"\textbf{Conditional exchangeability}",
     "Drivers with long commutes may prefer EVs and would drive more with either car. The records may omit commuting requirements.",
     "Use the graph to identify missing common causes. Seek baseline commuting data and assess how sensitive the estimate is to any remaining confounding."),
]) + r"""
\sub{Why does overlap alone leave room for confounding?}
Let $L$ contain the baseline controls. Positivity means drivers with each target profile $L=\ell$ have a chance of receiving either car.
\eq{0<\Pr(T=1\mid L=\ell)<1.}
Conditional exchangeability, also called conditional ignorability, means that among drivers with the same $L$, vehicle choice is independent of their potential mileage under either strategy.
\eq{\big(Y(1),Y(0)\big)\perp\!\!\!\perp T\mid L.}
For example, two drivers may have the same measured income and location but very different commuting needs. We can observe both car choices in that group and still have confounding. Comparing treatment counts can flag limited overlap. The counts alone cannot establish exchangeability.
"""


Q3 = r"""
\question{3}{How do we distinguish a causal driver from a proxy?}
A variable is a \textbf{causal driver} if intervening on it can change the outcome or its distribution. A \textbf{proxy} provides indirect information about that variable. Predicting the outcome well does not by itself show that changing the measurement would change the outcome.

\sub{How commuting needs could affect EV ownership}
Suppose drivers who must commute farther are more likely to choose an EV to save on running costs. They also tend to drive farther whatever car they choose. We lack the true required commuting distance $D$, but have an estimate $P$ based on the centres of their home and work postcodes.
""" + diagram([
    ("D", "latent", 0, 65, r"Required commute $D$\\(unobserved)"),
    ("P", "box", 178, 65, r"Postcode estimate $P$\\(observed proxy)"),
    ("T", "treat", -95, 0, r"EV ownership $T$"),
    ("Y", "box", 95, 0, r"Annual mileage $Y$"),
], [("D", "P", ""), ("D", "T", ""), ("D", "Y", ""), ("T", "Y", "")]) + r"""
The dashed box marks the unobserved commute. The arrow $D\to P$ represents a noisy measurement. Editing the stored estimate alone would leave the actual commute and mileage unchanged.

\sub{1. Which causal relationships belong in the graph?}
Include the underlying cause even when the dataset lacks it. Draw the proxy separately and show how it relates to that cause. Give a proxy its own outgoing causal arrows only if there is a reason for those effects. For example, a recorded distance could itself affect behaviour if it determines a travel subsidy.

\sub{2. What can we adjust for during estimation?}
The dotted curve with two arrowheads summarizes the same backdoor path when we omit $D$.
\begin{diagram}
\node[labeltext] at (0,22) {Common cause shown explicitly};
\node at (0,0) {\large $T\leftarrow D\rightarrow Y$};
\node[labeltext] at (220,22) {Common cause omitted from the drawing};
\node at (180,0) (t) {\large $T$};
\node at (260,0) (y) {\large $Y$};
\draw[sharedcause] (t) to[bend left=24] (y);
\end{diagram}
""" + table(["Adjustment choice", "What happens to this path?"],
            "L{142pt} R", [
    ("No adjustment", "EV and gasoline drivers may differ in their underlying need to drive. Their observed mileage difference mixes that need with the EV effect."),
    (r"Adjust for $D$ if measured", r"Comparing drivers with the same required commute blocks the path at its common cause $D$."),
    (r"Adjust only for $P$", r"Two drivers with the same postcode estimate can still have different commutes. Conditioning on $P$ leaves the path through $D$ open."),
]) + r"""
\textbf{Why bias can remain.} Two drivers with $P=20$ miles may actually commute 12 and 28 miles. If the second is more likely to choose an EV, commuting needs can still differ between groups at the same $P$.

\textbf{Practical implication.} Select controls from the graph. Adjusting for a useful proxy may reduce bias, but even a strong correlation with $D$ does not establish conditional ignorability given $P$. Describe the measurement error, seek validation data or assess sensitivity to residual confounding.
"""


Q4 = r"""
\question{4}{How does timing help us draw a better causal graph?}
A cause must precede its effect. Timing can therefore rule out an arrow, although observing one event before another does not establish a causal relationship. Label the period each variable describes, even when every value appears in a single annual survey.

\sub{Two reasons why we might draw an acyclic graph}
""" + table(["Question", "Time acyclicity", "Effect acyclicity"],
            "L{118pt} R R", [
    ("Can the timing accommodate feedback?",
     "No. One variable's entire time window ends before the other begins.",
     "Yes. The time windows allow the variables to influence each other."),
    ("What rules out a cycle?",
     "Time order rules out the reverse arrow. It would require changing the past.",
     "We assume that at least one effect needed to complete the cycle is absent."),
    ("What justifies that conclusion?",
     "The dates alone suffice. No further assumption about the reverse effect is needed.",
     "We need a substantive causal argument based on how the process works."),
    ("What would this mean for driving?",
     "Last year's mileage may affect today's car choice. Today's choice cannot change last year's mileage.",
     r"Drawing only $\text{budget}\to\text{driving}$ within a year assumes drivers never revise that budget in response to their trips."),
]) + r"""
\sub{Unpack an apparent loop by separating decisions in time}
A driver sets a budget, drives and then revises the next budget in light of those trips. If we record just one budget and one mileage total, we may see reasons to draw arrows in both directions. Recording each decision separately gives a clearer account.
""" + diagram([
    ("a", "box", 0, 0, r"January budget\\set 1 January"),
    ("b", "treat", 116, 0, r"January miles\\2--31 January"),
    ("c", "box", 232, 0, r"February budget\\set 1 February"),
    ("d", "treat", 348, 0, r"February miles\\2--28 February"),
], [("a", "b", ""), ("b", "c", ""), ("c", "d", "")]) + r"""
The January trips can change the February budget without changing the January budget that was already set. Each node describes a different event. The chain includes a response to past driving while keeping every arrow forward in time.

\sub{Why the timing of an adjustment variable matters}
Suppose the outcome is mileage in the year after a driver chooses a car. The same label, driving costs, could refer to two different quantities.
""" + table(["Measurement window", "Possible role when estimating the total effect of EV ownership"],
        "L{145pt} R", [
    ("Costs before vehicle choice", "A baseline cost burden could affect both vehicle choice and future mileage. Check the graph to see whether it is a confounder."),
    ("Cost per mile after vehicle choice", r"On the path $T\to\text{cost per mile}\to Y$, the cost is a mediator. Controlling for it would remove part of the total effect."),
]) + r"""
\textbf{Practical rule.} Mark time zero, date the nodes, split repeated processes where possible, and justify any missing feedback arrows that timing alone cannot exclude. Then recheck the adjustment set for the intended effect.
"""


def edge_key():
    panels = [
        (0, "Directed edge", [r"\draw[edge] (a)--(b);"], "Possible direct effect"),
        (164, "Bidirected edge", [
            r"\draw[sharedcause] (a) to[bend left=35] (b);"
        ], "Unobserved common cause"),
        (328, "Two directed edges", [
            r"\draw[edge] (a) to[bend left=32] (b);",
            r"\draw[edge] (b) to[bend left=32] (a);"
        ], "Directed cycle"),
    ]
    lines = [r"\begin{diagram}"]
    for pos, title, arrows, caption in panels:
        lines.extend([
            rf"\begin{{scope}}[xshift={pos}bp]",
            rf"\node[labeltext] at (0,32) {{{title}}};",
            r"\node[box,minimum width=28pt] (a) at (-40,0) {$A$};",
            r"\node[box,minimum width=28pt] (b) at (40,0) {$B$};",
            *arrows,
            rf"\node at (0,-30) {{{caption}}};",
            r"\end{scope}",
        ])
    return "\n".join(lines + [r"\end{diagram}"])


Q5 = r"""
\question{5}{What distinguishes the six types of causal graph?}
Ask three questions. Does a node represent a single variable or a cluster? Can the graph express an unobserved common cause with a bidirected edge? Can directed arrows lead back to their starting node?

\sub{How to read the edges}
""" + edge_key() + r"""
The \textbf{dotted curve with two arrowheads} represents a possible unobserved common cause of $A$ and $B$. This is one bidirected edge. The two solid arrows on the right represent feedback, with $A$ influencing $B$ and $B$ influencing $A$.

\sub{Which features does each class permit?}
""" + table(["Class", "Full name", "Node", "Allowed edges", "Directed cycles"],
            "L{50pt} L{138pt} L{52pt} L{99pt} R", [
    (r"\textbf{DAG}", "Directed Acyclic Graph", "Variable", "Directed only", "No"),
    (r"\textbf{ADMG}", "Acyclic Directed Mixed Graph", "Variable", r"Directed and \mbox{bidirected}", "No"),
    (r"\textbf{DMG}", "Directed Mixed Graph", "Variable", r"Directed and \mbox{bidirected}", "Allowed"),
    (r"\textbf{cDAG}", "Cluster Directed Acyclic Graph", "Cluster", "Directed only", "No between clusters"),
    (r"\textbf{cADMG}", "Cluster Acyclic Directed Mixed Graph", "Cluster", r"Directed and \mbox{bidirected}", "No between clusters"),
    (r"\textbf{cDMG}", "Cluster Directed Mixed Graph", "Cluster", r"Directed and \mbox{bidirected}", "Allowed between clusters"),
]) + r"""
A mixed graph permits both edge types. It need not contain both. Likewise, a DMG permits feedback without requiring any particular pair of variables to influence one another.

\sub{How clustering changes the interpretation}
For clusters $C_1$ and $C_2$, the arrow $C_1\to C_2$ says that at least one member of $C_1$ may directly affect at least one member of $C_2$. It leaves the specific pair open. A dotted bidirected curve between clusters allows an unobserved common cause of a member of each cluster.

\textbf{Why state the graph class?} The same two labels can represent individual measurements or entire groups. The arrows can stand for direct effects, shared causes or feedback. Those distinctions determine which methods we can use to identify an effect.
"""


Q5_IDENTIFICATION = r"""
\continued{5}{How does the graph change the adjustment decision?}
\textbf{Identification} asks whether the observed data and causal assumptions determine the effect. Adjustment seeks to block confounding paths while preserving the effect of interest.

\sub{What each graph allows us to conclude}
""" + table(["Class", "How to approach identification", "What to check in practice"],
            "L{54pt} R R", [
    (r"\textbf{DAG}",
     "Use d-separation to check which paths are open. The backdoor criterion gives a sufficient test for adjustment.",
     "For the total effect, a backdoor set excludes treatment descendants and blocks every path entering the treatment."),
    (r"\textbf{ADMG}",
     "Use a criterion that accounts for bidirected edges. The corresponding path test is called m-separation.",
     "Trace paths through unobserved common causes as well as directed edges. A measured adjustment set may not exist."),
    (r"\textbf{DMG}",
     "Feedback allows a directed sequence to return to a variable. Use identification results that cover the assumed cyclic model.",
     "Check how the model defines an intervention within the feedback loop before relying on an adjustment rule."),
    (r"\textbf{cDAG}",
     "Apply the cluster backdoor criterion to the acyclic graph of groups.",
     "Check that all variables in every selected cluster can be measured and included in the adjustment."),
    (r"\textbf{cADMG}",
     "Account for bidirected links between groups when checking paths and adjust for whole clusters.",
     "The graph may leave the specific pair of variables sharing a cause unknown. Avoid assuming that only one member matters."),
    (r"\textbf{cDMG}",
     "This class allows clusters, hidden common causes and directed feedback. The course notes that identification tools are limited.",
     "Verify that the method supports both clusters and cycles. If the graph leaves too much uncertain, seek more detail about timing or cluster members."),
]) + r"""
\sub{Why the same EV question can require a different answer}
In Question 3, measuring the true commute $D$ lets us block $T\leftarrow D\rightarrow Y$ by adjusting for $D$. If we observe only $T$ and $Y$, the mixed graph shows two distinct relationships.
\begin{diagram}
\node[treat] (t) at (0,0) {EV ownership $T$};
\node[box] (y) at (195,0) {Annual mileage $Y$};
\draw[edge] (t) -- (y);
\draw[sharedcause] (t.north) to[bend left=30] (y.north);
\end{diagram}
The solid arrow shows the possible EV effect. The dotted curve shows that the unobserved commute affects both vehicle choice and mileage. No measured variable lies on that backdoor path.

\sub{Why does feedback require a different check?}
In a DAG we can order nodes so every arrow points forward. If $A$ and $B$ affect each other, neither order works. Methods that rely on this ordering need separate justification for cyclic graphs.

\textbf{Tool choice matters.} Removing a feedback arrow to fit a DAG-only tool changes the causal assumptions and can change the adjustment set.
"""


def cycle_diagram(feedback):
    """Both examples have the same two cluster arrows but different member-level edges."""
    lines = [r"\begin{diagram}"]
    for x, cluster, letter in [(0, 1, "A"), (142, 2, "B")]:
        lines.extend([
            rf"\draw[cluster] ({x-37},-39) rectangle ({x+37},60);",
            rf"\node[labeltext] at ({x},46) {{Cluster $C_{cluster}$}};",
        ])
        for i, y in [(1, 17), (2, -19)]:
            label = f"{letter}_{i}"
            lines.append(rf"\node[box,fill=white,minimum height=21pt] ({letter}{i}) "
                         rf"at ({x},{y}) {{\( {label} \)}};")
    if feedback:
        lines.extend([r"\draw[edge] (A1) to[bend left=18] (B1);",
                      r"\draw[edge] (B1) to[bend left=18] (A1);"])
    else:
        lines.extend([r"\draw[edge] (A1) -- (B1);", r"\draw[edge] (B2) -- (A2);"])
    lines.extend([
        r"\node[labeltext] at (310,46) {After grouping};",
        r"\node[treat] (c1) at (262,4) {$C_1$};",
        r"\node[treat] (c2) at (358,4) {$C_2$};",
        r"\draw[edge] (c1) to[bend left=30] (c2);",
        r"\draw[edge] (c2) to[bend left=30] (c1);",
        r"\end{diagram}",
    ])
    return "\n".join(lines)


Q6 = r"""
\question{6}{Which two kinds of cycles can appear in a cluster graph?}
A cycle between clusters can arise from \textbf{grouping different variables} or from \textbf{genuine feedback} in the underlying system. The two examples below use the same clusters, $C_1=\{A_1,A_2\}$ and $C_2=\{B_1,B_2\}$. In both, the cluster graph has arrows in both directions.

\sub{1. A cycle created by grouping}
""" + cycle_diagram(False) + r"""
At the variable level, $A_1\to B_1$ gives the arrow $C_1\to C_2$. A different pair, $B_2\to A_2$, gives the return arrow $C_2\to C_1$. The two paths are disconnected. If we start at $A_1$, we reach $B_1$ and stop. There is no directed way back to $A_1$.

For example, put budgets in $C_1$ and mileage in $C_2$. January's budget ($A_1$) affects January mileage ($B_1$). Last December's mileage ($B_2$) influences February's budget ($A_2$). Grouping by topic hides which months the arrows actually connect.

\sub{2. A cycle that represents genuine feedback}
""" + cycle_diagram(True) + r"""
Here $A_1$ influences $B_1$ and $B_1$ in turn influences $A_1$. The directed cycle survives when we inspect the individual variables. The other members, $A_2$ and $B_2$, play no role in that feedback.

For example, consider traffic volume and travel time during a peak period. More traffic increases travel time. Longer travel times can cause drivers to divert, changing traffic volume during that period. A model of the two interacting quantities can represent both responses.

\sub{How can we tell which case we have?}
Trace the arrows using the names and time windows of the individual variables. Can we follow a directed sequence back to the \emph{same} variable? In the first example we cannot. In the second we can. The cluster arrows alone cannot settle the question.
"""


Q78 = r"""
\question{7}{What does adjusting for a cluster mean?}
\textbf{Adjusting for a cluster means conditioning on every variable it contains.} We can express this directly in the conditional mean for a cluster $C=\{X_1,\ldots,X_k\}$.
\eq{\boxed{\E[Y\mid T,C]=\E[Y\mid T,X_1,\ldots,X_k]}.}
If an adjustment set contains several clusters, take the union of all their members. For example, suppose the graph selects the following baseline cluster.
\eq{C=\{\text{age},\,\text{last\_year\_income},\,\text{urban\_rural}\}.}
""" + table(["Proposed regression controls", "Does this implement adjustment for the cluster?"],
            "L{169pt} R", [
    ("Age, prior income and urban/rural status", "Yes. The model includes all three variables. It must still describe their relationships with the outcome adequately."),
    ("Previous income only", "No. The cluster graph has not established that age and the urban/rural indicator can be omitted."),
    ("One score combining the three", "A score can give identical values to drivers with different profiles. The graph alone does not justify using it in place of all three controls."),
]) + r"""
\textbf{When could a score suffice?} We would need a separate argument that the score preserves sufficient adjustment, for example by balancing the full set of controls across treatment groups. If a member is unavailable, we need another sufficient set or more detail about the individual causal relationships.

\sub{Why this matters when choosing cluster boundaries}
Merging clusters can increase the number of variables we need to measure and adjust for.

\vspace{7pt}
\question{8}{How can we handle cycles by merging clusters?}
\textbf{Merge the clusters on the directed cycle.} For example, if $A$ and $B$ point to one another, replace them with $C=A\cup B$. Keep their connections to outside nodes. The arrows that crossed between $A$ and $B$ now lie inside $C$ and can be represented by a self-loop.
""" + diagram([
    ("before", "labeltext", 77, 43, "Before merging"),
    ("t1", "treat", 0, 0, "$T$"), ("a", "box", 58, 0, "$A$"),
    ("b", "box", 111, 0, "$B$"), ("y1", "box", 169, 0, "$Y$"),
    ("after", "labeltext", 342, 43, "After merging"),
    ("t2", "treat", 258, 0, "$T$"), ("c", "box", 342, 0, r"$C=A\cup B$"),
    ("y2", "box", 426, 0, "$Y$"),
], [("a", "t1", ""), ("a", "b", "bend left=38"), ("b", "a", "bend left=38"),
    ("b", "y1", ""), ("c", "t2", ""), ("c", "y2", ""), ("c", "c", "loop below")]) + r"""
\textbf{Why it helps.} In the course framework, a self-loop does not change sufficient adjustment sets for a fixed cluster graph. We can ignore that loop during the search. If no cycles between distinct clusters remain, we can apply a method for the corresponding acyclic cluster graph.

\textbf{What we lose.} Merging hides which members cause which other variables. More underlying graphs now fit the same picture. A small sufficient set in the detailed graph may be impossible to establish at this level. In the diagram, choosing $C$ requires every member of both $A$ and $B$. If a member of $B$ is unobserved, the merged graph may leave us with no usable adjustment set, even when the detailed graph would have allowed adjustment for $A$ alone.
"""


def build():
    pages = [Q1, Q2, Q2_ASSUMPTIONS, Q3, Q4, Q5, Q5_IDENTIFICATION, Q6, Q78]
    source = PREAMBLE + "\n\\newpage\n".join(
        "\\titleline\n" + page for page in pages
    ) + "\n\\end{document}\n"
    with TemporaryDirectory(dir=OUTPUT.parent) as folder:
        src = Path(folder) / "report.tex"
        src.write_text(source, encoding="utf-8")
        for _ in range(2):
            result = run(["pdflatex", "-no-shell-escape", "-interaction=nonstopmode",
                          "-halt-on-error", src.name], cwd=folder, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stdout[-1500:])
        pdf = src.with_suffix(".pdf")
        extracted = run(["pdftotext", "-layout", pdf, "-"], check=True,
                        capture_output=True, text=True).stdout.rstrip("\f").split("\f")
        if len(extracted) != len(pages) or "Overfull" in result.stdout:
            raise ValueError(f"Check page layout ({len(extracted)} pages). " +
                             str([s for s in result.stdout.splitlines() if "Overfull" in s]))
        for q, n in enumerate((1, 2, 4, 5, 6, 8, 9, 9), start=1):
            if f"Question {q} " not in extracted[n - 1]:
                raise ValueError(f"Missing question {q} on page {n}")
        for q, n in ((2, 3), (5, 7)):
            if f"Question {q} continued" not in extracted[n - 1]:
                raise ValueError(f"Missing continuation of question {q} on page {n}")
        pdf.replace(OUTPUT)
    print(f"Generated {OUTPUT}")


if __name__ == "__main__":
    build()
