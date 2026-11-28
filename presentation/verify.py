"""Measure slide count, pace, empirical claims, and clean package compilation."""
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import fitz

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
PDF = PROJECT / "output/pdf/rna_seq_presentation.pdf"
ZIP = PROJECT / "output/rna_seq_presentation_latex.zip"
NAMES = ["Aayush Jha", "Sujit Kumar Nayak", "Raj Lohar", "Priyam Priyadarshi", "Mohammad Ali Momtaz"]
FAMILIES = ["PCA + LDA", "Regularized LDA", "PCA + QDA", "PCA + reg. QDA",
            "kNN", "PCA + kernel density", "Classification tree", "Bagged trees",
            "Random forest", "Majority baseline"]


def load(file):
    return json.loads((PROJECT / file).read_text())


def normalize(text):
    return " ".join(text.split())


def structure():
    with fitz.open(PDF) as pdf:
        assert len(pdf) == 32
        assert all(abs(p.rect.width / p.rect.height - 16 / 9) < .0001 for p in pdf)
        assert "Classifying Five" in pdf[0].get_text()
        assert "Thank you" in pdf[-1].get_text()
        for i, page in enumerate(pdf):
            for x0, y0, x1, y1, *_ in page.get_text("words"):
                assert 0 <= x0 < x1 <= page.rect.width, (i, x0, x1)
                assert 0 <= y0 < y1 <= page.rect.height, (i, y0, y1)
        for name in NAMES:
            assert name in pdf[0].get_text()
        for j, page in enumerate(list(pdf)[1:-1], 1):
            body = normalize(page.get_text())
            section = (j - 1) // 6
            assert f"{j} / 30" in body, body
            assert f"Part {section + 1} / 5" in body, body
            assert NAMES[section] in body, body
    rendered = (HERE / "build/main.log").read_text(errors="replace")
    assert not re.search(r"(Overfull \\[hv]box|Missing character|LaTeX Warning|Font Warning)", rendered)
    text = (HERE / "SPEAKER_GUIDE.md").read_text()
    headings = re.findall(r"^## (\d\d:\d\d–\d\d:\d\d) · (.*)$", text, re.M)
    assert headings == [
        (f"{i*5:02d}:00–{(i+1)*5:02d}:00", name) for i, name in enumerate(NAMES)
    ], headings
    speaker_sections = re.split(r"^## ", text, flags=re.M)[1:6]
    durations = []
    for i, section in enumerate(speaker_sections):
        cues = re.findall(r"^- \*\*(\d\d|Cover|Closing) \((\d):(\d\d)\)\.\*\*", section, re.M)
        numbered = [int(n) for n, *_ in cues if n.isdigit()]
        assert numbered == list(range(i*6+1, i*6+7)), cues
        durations.append(sum(int(m)*60+int(s) for _, m, s in cues))
    assert durations == [300] * 5, durations
    assert sum(durations) == 1500
    print("PRESENTATION_STRUCTURE_VERIFIED 32 slides, five speakers, 25:00")


def evidence():
    facts = load("presentation/data/facts.json")
    figs = load("presentation/data/figure_data.json")
    saved = load("analysis/course_comparison/results.json")
    plan = load("analysis/course_comparison/plan.json")
    controls = load("analysis/robustness/controls.json")
    assert facts == load("report/evidence/facts.json")
    assert figs == load("report/evidence/figure_data.json")
    with (PROJECT / "TCGA-PANCAN-HiSeq/data.csv").open(newline="") as file:
        header = next(csv.reader(file))[1:]
    assert header == [f"gene_{i}" for i in range(facts["n_features"])]
    with (PROJECT / "TCGA-PANCAN-HiSeq/labels.csv").open(newline="") as file:
        labels = {r[0]: r[1] for r in list(csv.reader(file))[1:]}
    count = Counter(labels.values())
    assert len(labels) == facts["n_samples"] == 801
    assert dict(count) == facts["class_counts"]
    assert len(plan["candidates"]) == 82
    assert len(plan["folds"]) == 5
    assert all(len(f["fit_ids"]) == 512 and len(f["validation_ids"]) == 128 for f in plan["folds"])
    assert saved["test_previously_exposed"] and not saved["test_used_for_selection"]
    train, test = plan["train_ids"], plan["test_ids"]
    assert len(train) == 640 and len(test) == 161 and not set(train) & set(test)
    assert dict(Counter(labels[id_] for id_ in test)) == facts["test_counts"]
    assert set(labels) == set(train) | set(test)
    with fitz.open(PDF) as pdf:
        assert "801" in pdf[1].get_text() and "20,531" in pdf[1].get_text()
        assert "20,254" in pdf[8].get_text()
        assert "82" in pdf[10].get_text()
        table = normalize(pdf[27].get_text())
        for display, model, fact in zip(FAMILIES, saved["results"], facts["results"], strict=True):
            assert model["spec"] == fact["spec"]
            preds = model["predictions"]
            assert {p["sample_id"] for p in preds} == set(test)
            assert len(preds) == len(test)
            assert all(p["actual"] == labels[p["sample_id"]] for p in preds)
            pairs = Counter((p["actual"], p["predicted"]) for p in preds)
            classes = facts["class_order"]
            matrix = [[pairs[a, b] for b in classes] for a in classes]
            assert matrix == model["confusion_matrix"]
            correct = sum(pairs[c, c] for c in classes)
            f1 = mean(2*pairs[c, c] / sum(pairs[c, a]+pairs[a, c] for a in classes) for c in classes)
            assert abs(model["macro_f1"] - f1) < 1e-12
            assert correct == model["correct"] == fact["correct"]
            row = f"{display} {correct} {correct/len(test):.2%} {f1:.4f}"
            assert row in table, (row, table)
        assert "161/161" in pdf[26].get_text()
        assert "sample_129" in pdf[28].get_text()
        assert "37.27%" in pdf[11].get_text()
        assert "99.92%" in pdf[30].get_text() and "99.61%" in pdf[30].get_text()
        permutation = normalize(pdf[29].get_text())
        for key, expected_mean, expected_repeat in [
            ("regularized_lda_all_lambda0.1", "30.31%", "99.92%"),
            ("random_forest_leaf1", "35.78%", "99.61%"),
        ]:
            seq = [r["accuracy"] for r in controls["shuffled_training_label_controls"] if r["name"] == key]
            rep = [r["accuracy"] for r in controls["course_model_repeated_validation"] if r["name"] == key]
            assert len(seq) == 5 and len(rep) == 10
            assert f"{mean(seq):.2%}" == expected_mean and expected_mean in permutation
            assert f"{mean(rep):.2%}" == expected_repeat
        true_rda, true_rf = [
            next(x["accuracy"] for x in controls["true_label_control"] if x["name"] == k)
            for k in ("regularized_lda_all_lambda0.1", "random_forest_leaf1")
        ]
        assert f"{true_rda:.2%} true" in permutation
        assert f"{true_rf:.2%} true" in permutation
    print("PRESENTATION_EVIDENCE_VERIFIED dataset, course settings, test predictions, and controls")


def package():
    with TemporaryDirectory(prefix="rna-presentation-") as temp:
        dest = Path(temp)
        with ZipFile(ZIP) as archive:
            assert archive.testzip() is None
            members = set(archive.namelist())
            expected = {"main.tex", "slide_style.tex", "team.tex", "SPEAKER_GUIDE.md",
                        "README.md", "result_rows.tex", "forest_rows.tex", "build.py",
                        "make_figures.py", "data/facts.json", "data/figure_data.json"}
            assert expected <= members
            assert len([p for p in members if p.startswith("figures/")]) >= 12
            assert not any(Path(p).is_absolute() or ".." in Path(p).parts for p in members)
            archive.extractall(dest)
        subprocess.run([sys.executable, "build.py", "--texmf", str(HERE / "build/texmf")],
                       cwd=dest, check=True, capture_output=True, text=True)
        with fitz.open(PDF) as published, fitz.open(dest / "build/main.pdf") as rebuilt:
            assert len(published) == len(rebuilt) == 32
            scale = fitz.Matrix(.65, .65)
            for expected_page, candidate in zip(published, rebuilt, strict=True):
                assert expected_page.get_text() == candidate.get_text()
                assert (sha256(expected_page.get_pixmap(matrix=scale).samples).digest() ==
                        sha256(candidate.get_pixmap(matrix=scale).samples).digest())
    print("PRESENTATION_PACKAGE_VERIFIED clean build matches all 32 rendered pages")


if __name__ == "__main__":
    {"structure": structure, "evidence": evidence, "package": package}[sys.argv[1]]()
