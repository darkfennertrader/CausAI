"""Reproduce Module 2 calculations and charts.

Run .venv/bin/python Module_2/section_2/mod2_solution.py from the project root.
Reads ../section_1/data_EV_case.csv relative to this file. The regression results
go to stdout. Two PNG plots are written in the current working directory.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf

CSV = Path(__file__).resolve().parents[1] / "section_1" / "data_EV_case.csv"
CONTROLS = ["age", "env_consciousness_index", "gas_price", "last_year_income"]
AGES = [25, 45, 65]


def specifications():
    linear = " + ".join(CONTROLS + ["urban_rural"])
    age_terms = "age + I(age ** 2)"
    other_terms = " + ".join(f"{x} + I({x} ** 2)" for x in CONTROLS[1:])
    residence = "urban_rural + owns_ev:urban_rural"
    age_interactions = "owns_ev:age + owns_ev:I(age ** 2)"
    return {
        "Module 1": linear,
        "Extra": linear + " + I(env_consciousness_index ** 2)",
        "Q2": f"{age_terms} + {other_terms} + urban_rural",
        "Q3": f"{residence} + {age_terms} + {other_terms}",
        "Q4": f"{residence} + {age_terms} + {age_interactions} + {other_terms}",
    }


def fit(data, terms):
    return smf.ols(
        "miles_driven ~ owns_ev + " + terms, data=data, missing="raise"
    ).fit()


def paired_predictions(model, data):
    profiles = data[CONTROLS + ["urban_rural"]].copy()
    profiles["owns_ev"] = 1
    ev = model.predict(profiles)
    profiles["owns_ev"] = 0
    return ev, model.predict(profiles)


def age_effect(b, u, age):
    return (
        b["owns_ev"]
        + b["owns_ev:urban_rural"] * u
        + b["owns_ev:age"] * age
        + b["owns_ev:I(age ** 2)"] * age**2
    )


def fit_models(data):
    models, ates = {}, {}
    for name, terms in specifications().items():
        model = models[name] = fit(data, terms)
        print(name, model.summary())
        ev, no_ev = paired_predictions(model, data)
        diff = ev - no_ev
        ates[name] = diff.mean()
        print(
            f"{name}: with EV {ev.mean():.6f}, without EV {no_ev.mean():.6f}, "
            f"ATE {diff.mean():+.6f} miles/year"
        )
        b = model.params
        if name == "Q4":
            expected = age_effect(b, data["urban_rural"], data["age"])
        elif name == "Q3":
            expected = b["owns_ev"] + b["owns_ev:urban_rural"] * data["urban_rural"]
        else:
            expected = b["owns_ev"]
            print("EV coefficient 95% CI", model.conf_int().loc["owns_ev"])
        np.testing.assert_allclose(diff, expected, atol=1e-8)
    return models, ates


def control_examples(data):
    # Q1. Verify the binary identities and illustrate the transformations.
    for name in ["owns_ev", "urban_rural"]:
        np.testing.assert_allclose(data[name] ** 2, data[name])
    for age in [*AGES, 70]:
        print(
            f"Age {age}: square {age**2}, spline term {max(0, age-65)}, "
            f"bin indicators {(int(35 <= age < 55), int(age >= 55))}"
        )
    print("Log income change for a 10% increase", np.log(1.1))


def worked_example(data, models):
    # Q2. The illustrative 35-year-old urban driver from Module 1.
    driver = pd.DataFrame(
        {
            "age": [35],
            "env_consciousness_index": [60],
            "gas_price": [3.2],
            "last_year_income": [50000],
            "urban_rural": [0],
        }
    )
    means = []
    for name in ["Module 1", "Q2"]:
        ev, gas = paired_predictions(models[name], driver)
        means.append([ev[0], gas[0], ev[0] - gas[0]])
        print(
            f"{name} example: EV {ev[0]:.4f}, no EV {gas[0]:.4f}, difference {means[-1][2]:+.4f}"
        )
    print("Change after refitting", np.diff(means, axis=0)[0])
    b = models["Q2"].params
    score = driver["env_consciousness_index"][0]
    linear = b["env_consciousness_index"] * score
    squared = b["I(env_consciousness_index ** 2)"] * score**2
    print(
        "Score, score squared, other baseline terms",
        linear,
        squared,
        means[-1][1] - linear - squared,
    )
    for t in [0, 1]:
        print(
            "Mean environmental score for owns_ev =",
            t,
            data["env_consciousness_index"][data["owns_ev"] == t].mean(),
        )


def residence_results(data, model, ate):
    # Q3. Compute both effects and their difference from the joint covariance.
    u = data["urban_rural"]
    groups = model.t_test(
        ["owns_ev", "owns_ev + owns_ev:urban_rural", "owns_ev:urban_rural"]
    )
    print("Q3 urban, rural, rural minus urban", groups)
    urban, rural, gap = groups.effect
    print("Urban and rural counts", len(u) - u.sum(), u.sum(), "rural share", u.mean())
    print("Urban minus rural", -gap, "95% CI", -groups.conf_int()[2][::-1])
    np.testing.assert_allclose(ate, (1 - u.mean()) * urban + u.mean() * rural)
    return groups


def cate_contrast(group, years):
    return (
        f"owns_ev + {group} * owns_ev:urban_rural"
        f" + {years} * owns_ev:age"
        f" + {years ** 2} * owns_ev:I(age ** 2)"
    )


def age_results(data, q4, ate):
    # Q4. Use contrasts for the pointwise intervals, including covariance.
    age, u = data["age"], data["urban_rural"]
    profiles = [(a, g) for a in AGES for g in (0, 1)]
    terms = [cate_contrast(g, a) for a, g in profiles]
    cates = q4.t_test(terms)
    ev, gas = paired_predictions(q4, data)
    for (a, g), value, ci in zip(profiles, cates.effect, cates.conf_int()):
        print(f"Age {a}, U={g}, CATE={value:.4f}, 95% CI={ci}")
        np.testing.assert_allclose((ev - gas)[(age == a) & (u == g)], value)
    b = q4.params
    print(
        "Observed ages",
        age.min(),
        age.max(),
        "peak age",
        -b["owns_ev:age"] / (2 * b["owns_ev:I(age ** 2)"]),
    )
    print(
        "Mean age, mean squared age, square of mean age",
        age.mean(),
        (age**2).mean(),
        age.mean() ** 2,
    )
    parts = [
        b["owns_ev"],
        b["owns_ev:urban_rural"] * u.mean(),
        b["owns_ev:age"] * age.mean(),
        b["owns_ev:I(age ** 2)"] * (age**2).mean(),
    ]
    print("ATE contributions (EV term, residence, age, age squared)", *parts)
    np.testing.assert_allclose(sum(parts), ate)
    scaled = data.copy()
    scaled["last_year_income"] /= 10000
    check = fit(scaled, specifications()["Q4"])
    np.testing.assert_allclose(check.t_test(terms).effect, cates.effect, atol=0.0001)
    alt_ev, alt_gas = paired_predictions(check, scaled)
    np.testing.assert_allclose((alt_ev - alt_gas).mean(), ate, atol=0.0001)
    print(
        "Rescaled income check", check.t_test(terms).effect, (alt_ev - alt_gas).mean()
    )
    return cates


def age_tests(q4, cates):
    # Each row tests a linear combination of the fitted coefficients.
    tests = q4.t_test(
        [
            "20 * owns_ev:age + 1400 * owns_ev:I(age ** 2)",
            "20 * owns_ev:age + 2200 * owns_ev:I(age ** 2)",
            "800 * owns_ev:I(age ** 2)",
        ]
    )
    labels = ["25 to 45", "45 to 65", "Second change minus first"]
    for i, label in enumerate(labels):
        lo, hi = tests.conf_int()[i]
        print(
            f"{label}: change {tests.effect[i]:+.4f}, SE {tests.sd[i]:.4f}, "
            f"t {tests.tvalue[i]:.4f}, p {tests.pvalue[i]:.7f}, "
            f"95% CI [{lo:.4f}, {hi:.4f}]"
        )

    for group in (0, 1):
        changes = np.diff(cates.effect[group::2])
        np.testing.assert_allclose(tests.effect[:2], changes)
        np.testing.assert_allclose(tests.effect[2], changes[1] - changes[0])


navy = "#17324d"
palette = ["#215b95", "#00796f"]


def plot_residence(groups, overall):
    urban, rural, _ = groups.effect
    intervals = groups.conf_int()
    with sns.axes_style("whitegrid"):
        fig, ax = plt.subplots(figsize=(7.05, 5.35))
        fig.subplots_adjust(left=0.14, right=0.98, top=0.95, bottom=0.17)
        ax.set(xlim=(-0.56, 1.65), ylim=(-8, 255))
        ax.set_xticks(
            [0, 1], ["0  ·  Urban", "1  ·  Rural"], fontweight="bold", fontsize=12
        )
        ax.set_yticks(range(0, 251, 50))
        ax.tick_params(colors=navy)
        ax.xaxis.grid(False)
        ax.yaxis.grid(True, color="#d9e4ed", linewidth=0.85)
        ax.axhline(0, color="#708499", linewidth=1.2)
        ax.axhline(overall, color="#6d7e93", linestyle=(0, (5, 4)), linewidth=1.35)
        ax.text(
            1.62,
            overall + 5,
            f"Overall ATE  +{overall:.2f}",
            color="#42576a",
            fontsize=10,
            ha="right",
        )
        for j, v in enumerate([urban, rural]):
            lo, hi = intervals[j]
            ax.errorbar(
                [j],
                [v],
                yerr=[[v - lo], [hi - v]],
                fmt="none",
                color=palette[j],
                capsize=8,
                elinewidth=2.4,
                capthick=2,
                zorder=3,
            )
            sns.scatterplot(
                x=[j],
                y=[v],
                s=175,
                ax=ax,
                color=palette[j],
                edgecolor="white",
                linewidth=1.6,
                zorder=4,
            )
            ax.text(
                j + 0.095,
                v + 4,
                f"+{v:.2f}",
                fontweight="bold",
                fontsize=14,
                color=palette[j],
                va="center",
            )
            ax.text(
                j + 0.095,
                v - 9,
                f"{lo:.2f} to {hi:.2f}",
                fontsize=9.5,
                color=navy,
                va="center",
            )
        ax.set_ylabel(
            "CATE (additional miles per driver per year)",
            color=navy,
            fontsize=11,
            labelpad=10,
        )
        ax.set_xlabel("Residence (urban_rural)", color=navy, fontsize=11, labelpad=11)
        sns.despine(ax=ax, left=True, bottom=True)
        fig.savefig("module2_q3_cate.png", dpi=320)
        plt.close(fig)


def plot_age(q4, cates, age):
    interval4 = cates.conf_int()
    with sns.axes_style("whitegrid"):
        fig, ax = plt.subplots(figsize=(7.05, 3.95))
        fig.subplots_adjust(left=0.135, right=0.965, top=0.86, bottom=0.16)
        grid = np.linspace(age.min(), age.max(), 231)
        ax.axhline(0, color="#596e7f", linewidth=1.1)
        ax.set_xlim(23, 71)
        ax.set_ylim(-200, 420)
        ax.set_xticks([25, 35, 45, 55, 65, 70])
        ax.set_yticks([-200, -100, 0, 100, 200, 300, 400])
        ax.xaxis.grid(False)
        ax.yaxis.grid(True, color="#dae3ec")
        for j, label in enumerate(["Urban (U = 0)", "Rural (U = 1)"]):
            y = age_effect(q4.params, j, grid)
            band = q4.t_test([cate_contrast(j, x) for x in grid])
            bounds = band.conf_int()
            np.testing.assert_allclose(band.effect, y)
            np.testing.assert_allclose(
                bounds[[np.argmin(abs(grid - x)) for x in AGES]], interval4[j:6:2]
            )

            ax.fill_between(
                grid,
                bounds[:, 0],
                bounds[:, 1],
                color=palette[j],
                alpha=0.19,
                linewidth=0,
            )
            ax.plot(
                grid,
                y,
                color=palette[j],
                linewidth=2.35,
                label=label,
                linestyle=["-", "--"][j],
            )
            vals = cates.effect[j:6:2]
            sns.scatterplot(
                x=AGES,
                y=vals,
                ax=ax,
                s=72,
                color=palette[j],
                edgecolor="white",
                linewidth=1.1,
                zorder=4,
            )
            for x, val in zip(AGES, vals):
                ax.text(
                    x,
                    val + (45 if x == 25 and j == 0 else (22 if j == 0 else -22)),
                    f"{val:+.2f}",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.89, pad=0.6),
                    color=palette[j],
                    fontsize=10,
                    weight="bold",
                    ha="center",
                    va="bottom" if j == 0 else "top",
                )
        ax.set_xlabel("Age (years)", color=navy, fontsize=11)
        ax.set_ylabel("CATE (miles per year)", color=navy, fontsize=11)
        ax.tick_params(colors=navy)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.005),
            frameon=False,
            ncol=2,
            fontsize=10,
        )
        sns.despine(ax=ax, left=True, bottom=True)
        fig.savefig("module2_q4_cate.png", dpi=300)
        plt.close(fig)


def main():
    data = pd.read_csv(CSV)
    control_examples(data)
    models, ates = fit_models(data)
    worked_example(data, models)
    groups = residence_results(data, models["Q3"], ates["Q3"])
    cates = age_results(data, models["Q4"], ates["Q4"])
    age_tests(models["Q4"], cates)
    for first, second in [("Module 1", "Q2"), ("Q2", "Q3"), ("Q3", "Q4"), ("Q2", "Q4")]:
        print(f"ATE change from {first} to {second}: {ates[second]-ates[first]:+.4f}")
    plot_residence(groups, ates["Q3"])
    plot_age(models["Q4"], cates, data["age"])


if __name__ == "__main__":
    main()
