# Foresight poster (A0 portrait)

![poster preview](preview.png)

**PDF:** [`foresight_poster_A0.pdf`](foresight_poster_A0.pdf) · also on the [project page](https://thenaivekid.github.io/foresight/static/pdf/foresight_poster_A0.pdf)

841 × 1189 mm, one page, fonts embedded. Charts and most figures are vector; the
"one stream" figure is a ~350 dpi raster.

## Rebuild

```bash
pip install -r requirements.txt      # matplotlib, numpy, pillow, segno
npm install                          # puppeteer-core (uses your local Chrome)
python make_teaser_poster.py         # fig/teaser_poster.{svg,png}
python vivid_archi.py                # stronger colours for the architecture figure
python make_charts.py                # fig/chart_*.svg (all numbers from the paper)
python tune_heights.py               # match the three Results charts' heights
python build.py && node render.js    # poster.html -> foresight_poster_A0.pdf + preview.png
```

Set `CHROME=/path/to/chrome` if Chrome is not at `/usr/bin/google-chrome`.

| File | What it does |
|---|---|
| `poster.template.html` | Styles, header (title, authors, logos) and the shared text blocks |
| `variants.py` | Page layouts built from those blocks; `build.py` picks the final one (`F`) |
| `cards/` | Graphics for the Introduction basics cards (asynchronous, proactive, real time) |
| `vivid_archi.py` | Recolours the paper's architecture figure (`fig/foresight_archi_orig.svg`) for the poster |
| `tune_heights.py` | Sizes the StreamingBench / OVO-Bench charts to OmniPro's height |
| `make_charts.py` | Vector charts: OmniPro per task, StreamingBench, OVO-Bench, ablation |
| `make_teaser_poster.py` | Teaser with green real-time / red slower-than-video regions |
| `render.js` / `vrender.js` | Headless-Chrome render of the poster / of all layout variants |
| `fig/` | Charts and paper figures (architecture and teaser as SVG); `fig/frames/` are the football frames from the one-stream figure |
| `logos/` | NAAMII, INSAIT, UCL, University of Aberdeen, Foresight telescope |
| `fonts/` | Inter (SIL Open Font License, see `fonts/OFL.txt`) |

Organisation logos belong to their respective institutions.
