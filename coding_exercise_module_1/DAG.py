"""Render the causal DAG for the internship and starting-salary exercise."""

from pathlib import Path

from graphviz import Digraph


OUTPUT_PATH = Path(__file__).with_name("internship_salary_dag.png")


def draw_causal_dag(output_path: Path = OUTPUT_PATH) -> Path:
    """Draw the assumed causal structure and save it as a PNG."""
    dag = Digraph("internship_salary_dag", format="png")
    dag.attr(rankdir="LR", bgcolor="white", label="Internship and Starting Salary DAG")
    dag.attr("node", shape="box", style="rounded,filled", fontname="Helvetica")

    dag.node("academic", "Academic Performance", fillcolor="#FFF2CC")
    dag.node("internship", "Internship", fillcolor="#D9EAF7")
    dag.node("salary", "Starting Salary", fillcolor="#D5E8D4")

    dag.edge("academic", "internship")
    dag.edge("academic", "salary")
    dag.edge("internship", "salary")

    rendered_path = dag.render(
        filename=output_path.stem,
        directory=output_path.parent,
        cleanup=True,
    )
    return Path(rendered_path)


if __name__ == "__main__":
    print(f"Causal DAG saved to: {draw_causal_dag()}")
