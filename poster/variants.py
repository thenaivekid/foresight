"""Compose alternative poster layouts from shared blocks -> variants/<name>.html"""
import re, os, sys
H = os.path.dirname(os.path.abspath(__file__))
T = open(os.path.join(H, "poster.template.html")).read()
HEAD = T[:T.index("<!-- ================= Introduction")]
EXTRA_CSS = """
.cols{display:flex;gap:10mm;flex:1;min-height:0;align-items:stretch}
.colL,.colR{display:flex;flex-direction:column;gap:8mm;min-width:0}
.pair{display:flex;gap:6mm}.pair>div{flex:1;min-width:0}
.concl.stack{grid-template-columns:1fr}
.qrinline{display:flex;align-items:center;gap:7mm}
.qrinline img{width:80mm;height:80mm}
.qrinline .qrt{margin-top:0;text-align:left}.qrinline .qrl{text-align:left}
.fill{flex:1}
"""
HEAD = HEAD.replace("</style>", EXTRA_CSS + "</style>")

def svg(name):
    s = open(os.path.join(H, "fig", name + ".svg")).read()
    s = s[s.index("<svg"):]
    return re.sub(r'<svg([^>]*?) width="[^"]*" height="[^"]*"', r'<svg\1', s, count=1)

INTRO = T[T.index("<!-- ================= Introduction"):T.index("<!-- ================= Foresight")]
INTRO_TEXT = INTRO[INTRO.index('<h2>Introduction</h2>'):INTRO.index('<div class="col" style="flex:1;justify-content:flex-end">')]
INTRO_TEXT = INTRO_TEXT[:INTRO_TEXT.rindex('</div>')]  # drop col close
TEASER = '<img class="fig" src="fig/teaser_poster.svg" alt="teaser">'
ARCH = '<img class="fig" src="fig/foresight_archi.svg" alt="Foresight architecture">'
STREAM = '<img class="fig" src="fig/state_update_tokens.png" alt="Foresight on one stream">'
CONCL_BOXES = T[T.index('<div class="concl">'):T.index('</section>', T.index('<div class="concl">'))]
QR = '''<div class="qrinline"><img src="fig/qr_foresight.svg" alt="QR"><div><div class="qrt">Scan for project page</div><div class="qrl">thenaivekid.github.io/foresight</div></div></div>'''
QRCOL = '''<div class="col qrcol"><img src="fig/qr_foresight.svg" alt="QR"><div class="qrt">Scan for project page</div><div class="qrl">thenaivekid.github.io/foresight</div></div>'''
CAP_ABL = '<div class="cap">Model-chosen check time + FPS vs. a fixed 1&thinsp;s / 1&thinsp;FPS schedule</div>'

def sec(title, inner, style=""):
    return f'<section style="{style}"><h2>{title}</h2>{inner}</section>'
def fig(name, sub=None):
    h = f"<h3>{sub}</h3>" if sub else ""
    return f'<div>{h}<div class="fig">{svg(name)}</div></div>'

def page(body):
    return HEAD + body + "\n</div>\n</body>\n</html>\n"

V = {}
OMNI_T = "OmniPro Online (Joint F1 of time and content)"

# A: intro row; left = Foresight + Ablation(pair); right = Results (tall); bottom = Conclusion + QR
V["A"] = page(INTRO + f'''
<div class="cols">
  <div class="colL" style="flex:0 0 500mm">
    {sec("Foresight", ARCH + '<div style="height:4mm"></div>' + STREAM)}
    {sec("Ablation", '<div class="pair">' + fig("chart_abl_compute") + fig("chart_abl_f1") + '</div>' + CAP_ABL)}
  </div>
  <div class="colR" style="flex:1">
    {sec("Results", fig("chart_omnipro_h", OMNI_T) + fig("chart_sb_mid", "StreamingBench") + fig("chart_ovo_mid", "OVO-Bench"))}
  </div>
</div>
<div class="row">{sec("Conclusion", CONCL_BOXES, "flex:1")}{QRCOL}</div>''')

# B: intro row; left = Foresight + Conclusion(+QR); right = Results + Ablation(pair)
V["B"] = page(INTRO + f'''
<div class="cols">
  <div class="colL" style="flex:0 0 500mm">
    {sec("Foresight", ARCH + '<div style="height:4mm"></div>' + STREAM)}
    {sec("Conclusion", CONCL_BOXES)}
    {QR}
  </div>
  <div class="colR" style="flex:1">
    {sec("Results", fig("chart_omnipro_h", OMNI_T) + fig("chart_sb_mid", "StreamingBench") + fig("chart_ovo_mid", "OVO-Bench"))}
    {sec("Ablation", '<div class="pair">' + fig("chart_abl_compute") + fig("chart_abl_f1") + '</div>')}
  </div>
</div>''')

# C: intro row; left = Foresight + Ablation compute + Conclusion; right = Results + Ablation F1 (ablation split)
V["C"] = page(INTRO + f'''
<div class="cols">
  <div class="colL" style="flex:0 0 520mm">
    {sec("Foresight", ARCH + '<div style="height:4mm"></div>' + STREAM)}
    <div class="row" style="gap:9mm">
      {sec("Ablation", fig("chart_abl_compute"), "flex:0 0 200mm")}
      {sec("Conclusion", CONCL_BOXES.replace('class="concl"', 'class="concl stack"'), "flex:1")}
    </div>
  </div>
  <div class="colR" style="flex:1">
    {sec("Results", fig("chart_omnipro_h", OMNI_T) + fig("chart_sb_mid", "StreamingBench") + fig("chart_ovo_mid", "OVO-Bench"))}
    {QR}
  </div>
</div>''')

# D: no intro row; left = Intro text + teaser + Foresight; right = Results + Ablation + Conclusion + QR
V["D"] = page(f'''
<div class="cols">
  <div class="colL" style="flex:0 0 505mm">
    <section>{INTRO_TEXT}</section>
    <div>{TEASER}</div>
    {sec("Foresight", ARCH + '<div style="height:4mm"></div>' + STREAM)}
  </div>
  <div class="colR" style="flex:1">
    {sec("Results", fig("chart_omnipro_h", OMNI_T) + '<div class="pair">' + fig("chart_sb_mid", "StreamingBench") + fig("chart_ovo_mid", "OVO-Bench") + '</div>')}
    {sec("Ablation", '<div class="pair">' + fig("chart_abl_compute") + fig("chart_abl_f1") + '</div>')}
    {sec("Conclusion", CONCL_BOXES.replace('class="concl"', 'class="concl stack"'))}
    {QR}
  </div>
</div>''')


# D2: like D, but Conclusion moves to the left; right = Results (stacked) + Ablation + QR
V["D2"] = page(f'''
<div class="cols">
  <div class="colL" style="flex:0 0 505mm">
    <section>{INTRO_TEXT}</section>
    <div>{TEASER}</div>
    {sec("Foresight", ARCH + '<div style="height:4mm"></div>' + STREAM)}
    {sec("Conclusion", CONCL_BOXES)}
  </div>
  <div class="colR" style="flex:1">
    {sec("Results", fig("chart_omnipro_h2", OMNI_T) + fig("chart_sb_short", "StreamingBench") + fig("chart_ovo_short", "OVO-Bench"))}
    {sec("Ablation", '<div class="pair">' + fig("chart_abl_compute") + fig("chart_abl_f1") + '</div>')}
    {QR}
  </div>
</div>''')

# D3: like D2 but the right column is wider (results get more room), left a bit narrower
V["D3"] = V["D2"].replace('flex:0 0 505mm', 'flex:0 0 470mm')

if len(sys.argv) == 3 and sys.argv[1] == "--final":
    open(os.path.join(H, "poster.html"), "w").write(V[sys.argv[2]])
    print("poster.html <-", sys.argv[2]); sys.exit()
names = sys.argv[1:] or list(V)
for k in names:
    open(os.path.join(H, "variants", f"{k}.html"), "w").write(V[k].replace('src="fig/', 'src="../fig/').replace('src="logos/', 'src="../logos/').replace("url(fonts/", "url(../fonts/"))
print("wrote", names)
