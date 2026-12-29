# Paper 1 rebuild

This folder contains the IEEE Transactions on Power Systems source for Paper 1 on the certified NE39 model.
The public project repository is [certified-neural-lyapunov](https://github.com/sehajr-singhs/certified-neural-lyapunov).

From the repository root, rebuild the paper with:

```powershell
cd paper_ne39_ieee
python make_numbers.py
python make_figs.py
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

`make_numbers.py` reads committed JSON result files and writes `numbers.tex` and `numbers_sources.txt`.
`make_figs.py` reads the same result files and regenerates the figure PDF and PNG files.
The final PDF is `main.pdf`. Use `pdfinfo main.pdf` for the page count and inspect rendered pages with Poppler when checking layout.
