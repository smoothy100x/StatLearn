# Classifying Five Tumor Types from RNA-Seq

A 16:9 LaTeX slide deck with 30 numbered content slides, an unnumbered cover, and an unnumbered closing slide. The five presenters each have a six-slide section and a five-minute speaking budget. See **SPEAKER_GUIDE.md** for the slide-level cues, handoffs and discussion notes.

## Edit and compile

- Edit `team.tex` for presenter names, `main.tex` for the opening and closing, or `01-data.tex` through `05-results.tex` for the sections.
- Run `python3 build.py` in this folder. The deck is written to `build/main.pdf`. The build uses Python 3.10+ and pdfLaTeX. It regenerates the two data tables and compiles the TeX twice.
- For Overleaf, upload the ZIP contents and set `main.tex` as the main document with pdfLaTeX. The generated table files and vector figures are included, so the TeX can compile without running Python. A standard full TeX distribution provides all required packages. For a minimal TeX installation with dependencies in a separate tree, pass that tree to `build.py --texmf PATH`.
- To update the charts, edit `make_figures.py` and run `python3 make_figures.py` with Matplotlib and NumPy installed. The script reads the project report's archived figure data and fact table, included under `data/`. The toy LDA/QDA and nearest-neighbor plots are labeled illustrative on the slides. The cover uses the report's generated concept illustration.
- The talk PDF is the slide deck. The cue sheet is separate so the audience sees only the slides.

## Sources

The dataset is *Gene Expression Cancer RNA-Seq* from the UCI Machine Learning Repository, DOI 10.24432/C5R88H. Course coverage follows notes W01 L02 and W05–W10. The test and training diagnostics are from the archived course model comparison and the associated project report. The presentation uses the final nine course models and majority baseline.
