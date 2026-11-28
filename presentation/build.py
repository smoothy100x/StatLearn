"""Generate TeX tables and compile the widescreen slide PDF."""
import argparse
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"


def load(name):
    return json.loads((HERE / "data" / f"{name}.json").read_text())


def generate_tables():
    results = load("facts")["results"]
    labels = [
        "PCA + LDA", "Regularized LDA", "PCA + QDA", "PCA + reg. QDA",
        r"$k$NN", "PCA + kernel density", "Classification tree", "Bagged trees",
        "Random forest", "Majority baseline",
    ]
    lines = []
    for label, r in zip(labels, results, strict=True):
        cells = [label, str(r["correct"]), rf'{r["test_accuracy"]:.2%}'.replace("%", r"\%"), f'{r["test_macro_f1"]:.4f}']
        if label == "Regularized LDA":
            cells = [rf"\scorecell{{{cell}}}" for cell in cells]
        if label == "Majority baseline":
            lines.append(r"\midrule")
        lines.append(" & ".join(cells) + r"\\")
    (HERE / "result_rows.tex").write_text("\n".join([*lines, r"\bottomrule"]) + "\n")

    data = load("figure_data")
    forest = next(r["matrix"] for r in data["confusion_matrices"] if r["model"] == "Random forest")
    lines = []
    for i, (code, row) in enumerate(zip(load("facts")["class_order"], forest, strict=True)):
        cells = [str(val) if i == j or val == 0 else rf"\scorecell{{{val}}}" for j, val in enumerate(row)]
        lines.append(" & ".join([code, *cells]) + r"\\")
    (HERE / "forest_rows.tex").write_text("\n".join([*lines, r"\bottomrule"]) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--texmf", type=Path, default=BUILD / "texmf",
                        help="Optional local TeX tree for minimal TeX installations.")
    args = parser.parse_args()
    BUILD.mkdir(exist_ok=True)
    generate_tables()
    env = os.environ.copy()
    if args.texmf.exists():
        env["TEXMFHOME"] = str(args.texmf.resolve())
    for run in (1, 2):
        log = BUILD / f"pdflatex-{run}.txt"
        with log.open("w") as stream:
            proc = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                 "-file-line-error", "-output-directory=build", "main.tex"],
                cwd=HERE, env=env, stdout=stream, stderr=subprocess.STDOUT,
            )
        if proc.returncode:
            print(log.read_text(errors="replace")[-4300:])
            raise SystemExit(proc.returncode)
    print(BUILD / "main.pdf")


if __name__ == "__main__":
    main()
