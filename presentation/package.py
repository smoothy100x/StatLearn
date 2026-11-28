"""Collect the editable deck, its figure sources, and the speaker guide."""
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
TARGET = HERE.parent / "output"


def main():
    target_pdf = TARGET / "pdf/rna_seq_presentation.pdf"
    target_pdf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HERE / "build/main.pdf", target_pdf)
    files = sorted(HERE.glob("*.tex")) + [
        HERE / name for name in ("README.md", "SPEAKER_GUIDE.md", "build.py", "make_figures.py")
    ]
    files += sorted((HERE / "data").glob("*.json"))
    files += sorted((HERE / "figures").glob("*.pdf"))
    files.append(HERE / "figures/rna_concept.png")
    with ZipFile(TARGET / "rna_seq_presentation_latex.zip", "w", compression=ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(HERE))
    print(target_pdf)
    print(TARGET / "rna_seq_presentation_latex.zip")


if __name__ == "__main__":
    main()
