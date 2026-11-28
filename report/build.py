"""Build the PDF using bundled IEEE resources and project-local font files."""
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    env = os.environ.copy()
    env['TEXMFHOME'] = str(HERE / 'texmf')
    env['TEXMFVAR'] = str(HERE / '.tex-cache')
    env['TEXMFCONFIG'] = str(HERE / '.tex-config')
    (HERE / '.tex-cache').mkdir(exist_ok=True)
    commands = [(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'main.tex'], 'latex-pass1.txt'),
                (['bibtex', 'main'], 'bibtex-pass.txt'),
                (['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'main.tex'], 'latex-pass2.txt'),
                (['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'main.tex'], 'latex-pass3.txt')]
    for command, logfile in commands:
        with (HERE / logfile).open('w') as stream:
            result = subprocess.run(command, cwd=HERE, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            print((HERE / logfile).read_text()[-5000:])
            raise SystemExit(result.returncode)
    output = ROOT / 'output/pdf/statistical_learning_report.pdf'
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(HERE / 'main.pdf', output)
    print('PAPER_BUILD_COMPLETE', output)


if __name__ == '__main__':
    main()
