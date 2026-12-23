#!/usr/bin/env bash
# Build the public preprint PDF (the one served on the project page) from this source.
# The source itself is the submission version (anonymous, revisions in blue). This script
# compiles a copy with author names shown, a "Preprint" header, plain-colour revisions and
# Times (TeX Gyre Termes) under XeTeX. Requires tectonic: https://tectonic-typesetting.github.io
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
cp -r "$here"/. "$tmp"/
cd "$tmp"
python3 - <<'PY'
import re
p = "iclr2027_conference.tex"; s = open(p).read()
s = s.replace(r"\usepackage{iclr2027_conference,times}",
              r"\usepackage{iclr2027_conference,times}" "\n"
              r"\usepackage{fontspec}\setmainfont{texgyretermes}[Extension=.otf,UprightFont=*-regular,"
              r"BoldFont=*-bold,ItalicFont=*-italic,BoldItalicFont=*-bolditalic]", 1)
s = re.sub(r"\\newcommand\{\\rev\}\[1\]\{\{\\color\{blue\}#1\}\}", r"\\newcommand{\\rev}[1]{#1}", s)
s = s.replace(r"\begin{document}", r"\iclrfinalcopy" "\n" r"\begin{document}", 1)
s = s.replace("\\maketitle\n", "\\maketitle\n\\lhead{Preprint}\n", 1)
open(p, "w").write(s)
import glob
for f in glob.glob("sections/*.tex"):
    t = open(f).read().replace(r"\color{blue}", ""); open(f, "w").write(t)
PY
tectonic -X compile iclr2027_conference.tex
cp iclr2027_conference.pdf "$here/foresight_preprint.pdf"
echo "wrote $here/foresight_preprint.pdf"
