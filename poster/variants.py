"""Compose alternative poster layouts from shared blocks -> variants/<name>.html"""
import re, os, sys
H = os.path.dirname(os.path.abspath(__file__))
T = open(os.path.join(H, "poster.template.html")).read()
HEAD = T[:T.index("<!-- ================= Introduction")]
EXTRA_CSS = """
.cols{display:flex;gap:10mm;flex:1;min-height:0;align-items:stretch}
.colL,.colR{display:flex;flex-direction:column;gap:5mm;min-width:0}
.pair{display:flex;gap:6mm}.pair>div{flex:1;min-width:0}
.concl.stack{grid-template-columns:1fr}
.qrinline{display:flex;align-items:center;gap:7mm}
.qrinline img{width:96mm;height:96mm}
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

# ---------------- E: basics cards + full-width results ----------------
CARD_CSS = """
.cards{display:grid;grid-template-columns:1fr 1fr;gap:5mm}
.c4{background:#f7f8f8;border-radius:5mm;padding:4mm 5mm 4mm;display:flex;flex-direction:column;gap:2.5mm}
.c4 .ct{font-size:9.6mm;font-weight:800;line-height:1}
.c4 .cd{font-size:6.9mm;line-height:1.24;color:#333;min-height:17mm}
.c4 .strip{margin-top:auto}
.c4 .axis{font-size:5.6mm;margin-top:1.4mm}
.c4 .now span{font-size:5.6mm;bottom:-8.6mm}
.cg{width:100%;height:auto;display:block;font-family:Inter,sans-serif;margin-top:auto}
.cg .lb{font-size:14px;font-weight:800;fill:#1d1d1f}
.cg .sm{font-size:12px;fill:#5f6368}
.cg .smg{font-size:12px;fill:#1e7a3c;font-weight:700}
.cg .w{fill:#1f9d55}.cg .th{fill:#d1d5db}.cg .tt{font-size:11px;fill:#374151;font-weight:600}
.cg .tk{fill:#2563eb}.cg .bt{font-size:11.5px;fill:#fff;font-weight:700}.cg .goal{fill:#e53935}.cg .gl{font-size:11px;fill:#fff;font-weight:800}
.cg .bad{font-size:13px;fill:#c62828;font-weight:800}.cg .good{font-size:13px;fill:#1e7a3c;font-weight:800}
.cg .sep{stroke:#e5e7eb;stroke-width:1}.cg .gline{stroke:#e53935;stroke-width:1.5;stroke-dasharray:3 3}
.cg .ub{fill:#e5e7eb}.cg .ut{font-size:12.5px;fill:#1d1d1f;font-weight:600}
.cg .mb{fill:#1f9d55}.cg .mt{font-size:12.5px;fill:#fff;font-weight:700}
.cg .fb{fill:none;stroke:#1d1d1f;stroke-width:1}.cg .win{fill:rgba(31,157,85,.25)}
.cg .ax{stroke:#1d1d1f;stroke-width:1.5}.cg .axh{fill:#1d1d1f}.cg .ud{fill:#6b7280}.cg .md{fill:#1f9d55}
.cg .bgr{fill:none}.cg .slow{stroke:#e53935;stroke-width:3;fill:none}.cg .fast{stroke:#1f9d55;stroke-width:3;fill:none}
.insight .mi{font-size:10.2mm;line-height:1.25;margin-bottom:4mm}
.insight .mi .ic{margin-top:2.8mm}
.concl.stack .box li{font-size:8.2mm}
.concl.stack .box h4{font-size:9mm}
"""
def card(title, desc, graphic):
    return f'<div class="c4"><div class="ct">{title}</div><div class="cd">{desc}</div>{graphic}</div>'
def rd(n): return open(os.path.join(H, "cards", n)).read()
seen = [1, 8, 9]; fut = [10, 11]
STRIP = ('<div><div class="strip">' + ''.join(f'<div class="fr"><img src="fig/frames/f{i:02d}.jpg" alt=""></div>' for i in seen)
         + '<div class="now"><span>now</span></div>'
         + ''.join(f'<div class="fr fut"><img src="fig/frames/f{i:02d}_future.jpg" alt=""><b>?</b></div>' for i in fut)
         + '</div><div class="axis"><span>&larr; seen so far</span><span>not seen yet &rarr;</span></div></div>')
CARDS = '<div class="cards">' + card("Streaming", "Video arrives frame by frame. The model can&rsquo;t see the future and must respond while it plays.", STRIP) \
      + card("Asynchronous", "Keep watching while thinking and speaking. A model that stops to think misses events.", rd("async.svg.html")) \
      + card("Proactive", "Asked once, the model decides when to speak: as soon as the evidence is sufficient.", rd("proactive.svg.html")) \
      + card("Real time", "Processing must keep pace with the video, or the delay keeps growing.", rd("realtime.svg.html")) + '</div>'
QTEXT = INTRO_TEXT[INTRO_TEXT.index('<div class="q">'):]
QTEXT = QTEXT[:QTEXT.index('</div>') + 6]
INSIGHTS = ''.join(m for m in re.findall(r'<div class="mi"><span class="ic"></span><div>Off-the-shelf.*?</div></div>', INTRO_TEXT, flags=re.S))

V["E"] = page(f'''
<section>
  <h2>Introduction</h2>
  {QTEXT}
  <div class="row" style="gap:9mm">
    <div style="flex:0 0 468mm">{CARDS}</div>
    <div class="col" style="flex:1;gap:6mm">
      {TEASER}
      <div class="insight">{INSIGHTS}</div>
    </div>
  </div>
</section>
<div class="cols" style="flex:0 0 auto">
  <div class="colL" style="flex:0 0 505mm">
    {sec("Foresight", ARCH + '<div style="height:4mm"></div>' + STREAM)}
  </div>
  <div class="colR" style="flex:1">
    {sec("Ablation", '<div class="pair">' + fig("chart_abl_compute") + fig("chart_abl_f1") + '</div>')}
    {sec("Conclusion", CONCL_BOXES.replace('class="concl"', 'class="concl stack"'))}
    {QR}
  </div>
</div>
<section>
  <h2>Results</h2>
  <div class="row">
    <div class="col" style="flex:0 0 392mm">{fig("chart_omnipro", OMNI_T)}</div>
    <div class="col" style="flex:1">{fig("chart_sb", "StreamingBench")}</div>
    <div class="col" style="flex:1">{fig("chart_ovo", "OVO-Bench")}</div>
  </div>
</section>''').replace("</style>", CARD_CSS + "</style>")

# ---------------- F: one shared 2-column grid, numbered reading order ----------------
L, Rw = 477, 318
F_CSS = """
.step{display:inline-grid;place-items:center;flex:0 0 13mm;width:13mm;height:13mm;border-radius:50%%;background:var(--g);color:#fff;font-size:8mm;font-weight:800}
h2.st::before{display:none}
.qfull{font-size:15.5mm;font-weight:700;font-style:italic;line-height:1.18;color:var(--gd);padding:1mm 0 1mm 7mm;border-left:2.8mm solid var(--g);margin:1mm 0 2mm}
.gridrow{display:flex;gap:10mm}
.gl{flex:0 0 %dmm;min-width:0;display:flex;flex-direction:column;gap:5mm}
.gr{flex:0 0 %dmm;min-width:0;display:flex;flex-direction:column;gap:5mm}
.gr h3,.gl h3{margin-bottom:1.5mm}
.obs{font-size:11.5mm;font-weight:800;color:var(--fg);margin-bottom:4mm}
""" % (L, Rw)
def h2n(n, t): return f'<h2 class="st"><span class="step">{n}</span>{t}</h2>'
QF = QTEXT.replace('class="q"', 'class="qfull"')
V["F"] = page(f'''
<section>
  {h2n(1, "Introduction")}
  {QF}
  <div class="gridrow">
    <div class="gl">{CARDS}</div>
    <div class="gr" style="justify-content:space-between">{TEASER}<div class="insight"><div class="obs">Our observations</div>{INSIGHTS}</div></div>
  </div>
</section>
<div class="gridrow">
  <section class="gl">{h2n(2, "Foresight")}{ARCH}{STREAM}</section>
  <section class="gr">{h2n(3, "Results")}
    {fig("chart_omnipro", OMNI_T)}
    {fig("chart_sb_zoom", "StreamingBench")}
    {fig("chart_ovo_zoom", "OVO-Bench")}
  </section>
</div>
<div class="gridrow">
  <section class="gl">{h2n(4, "Ablation")}<div class="pair">{fig("chart_abl_compute_w")}{fig("chart_abl_f1_zoom")}</div>{CAP_ABL}</section>
  <section class="gr">{h2n(5, "Conclusion")}{CONCL_BOXES}{QR}</section>
</div>''').replace("</style>", CARD_CSS + F_CSS + "</style>")

if len(sys.argv) == 3 and sys.argv[1] == "--final":
    open(os.path.join(H, "poster.html"), "w").write(V[sys.argv[2]])
    print("poster.html <-", sys.argv[2]); sys.exit()
names = sys.argv[1:] or list(V)
for k in names:
    open(os.path.join(H, "variants", f"{k}.html"), "w").write(V[k].replace('src="fig/', 'src="../fig/').replace('href="fig/', 'href="../fig/').replace('src="logos/', 'src="../logos/').replace("url(fonts/", "url(../fonts/"))
print("wrote", names)
