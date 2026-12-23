"""Pick OVERALL_H so the StreamingBench / OVO-Bench charts render exactly as tall as OmniPro
in the Results row (OmniPro column 392 mm, the other two ~197.5 mm wide). Rewrites the default in make_charts.py."""
import re, subprocess, sys, os
H = os.path.dirname(os.path.abspath(__file__)); MC = os.path.join(H, "make_charts.py")
def asp(f):
    s = open(os.path.join(H, "fig", f + ".svg")).read()
    w, h = map(float, re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', s).groups()); return h / w
def run(v):
    subprocess.run([sys.executable, MC], check=True, stdout=subprocess.DEVNULL, env={**os.environ, "OVERALL_H": str(v)})
    return 392 * asp("chart_omnipro"), 197.5 * asp("chart_sb")
v = float(re.search(r'"OVERALL_H", "([\d.]+)"', open(MC).read()).group(1))
for _ in range(4):
    target, now = run(v); print(f"OVERALL_H={v:.3f}  omni={target:.1f} mm  sb={now:.1f} mm")
    if abs(target - now) < 0.4: break
    v *= target / now
s = re.sub(r'"OVERALL_H", "[\d.]+"', f'"OVERALL_H", "{v:.3f}"', open(MC).read()); open(MC, "w").write(s)
run(v)
