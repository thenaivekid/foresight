"""Make the paper's architecture figure more saturated for the poster, keeping its layering.
fig/foresight_archi_orig.svg -> fig/foresight_archi.svg"""
import os, re
H = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(H, "fig", "foresight_archi_orig.svg")).read()
MAP = {
    "rgb(96.470642%, 95.68634%, 94.117737%)": "#e2f3e7",   # big back panel: beige -> mint
    "rgb(92.156982%, 90.98053%, 88.627625%)": "#c4e8d0",   # Live Executor bar: grey -> deeper mint
    "rgb(91.372681%, 93.333435%, 94.902039%)": "#d3e4fb",  # Vision Encoder box: pale grey-blue -> light blue
    "rgb(56.471252%, 88.235474%, 34.117126%)": "#1f9d55",  # control lines + gate: pale lime -> brand green
    "rgb(85.098267%, 85.098267%, 85.098267%)": "#9aa3ad",  # light grey outlines -> darker grey
}
for a, b in MAP.items():
    assert a in s, a
    s = s.replace(f'"{a}"', f'"{b}"')
# faded strokes / text drawn at half opacity -> mostly opaque
s = re.sub(r'fill-opacity="0\.5"', 'fill-opacity="0.85"', s)
s = s.replace('fill-opacity="0.8"', 'fill-opacity="0.95"').replace('fill-opacity="0.7"', 'fill-opacity="0.95"')
open(os.path.join(H, "fig", "foresight_archi.svg"), "w").write(s)
print("ok")
