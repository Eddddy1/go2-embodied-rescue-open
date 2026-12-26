# SPDX-License-Identifier: Apache-2.0
"""Make a compact SVG from actual frozen-envelope evaluation receipts."""
from pathlib import Path
import json
from benchmark.fetch_assets import ROOT

def plot(out):
    r=json.loads((ROOT/"evidence/terrain_envelope_v10.json").read_text())
    s=json.loads((ROOT/"evidence/terrain_envelope_v10_stress.json").read_text())
    g=json.loads((ROOT/"evidence/terrain_envelope_v10_screen.json").read_text())
    items=[("Nominal: calibrated kinematic",r["metrics"]["test"]["kinematic"]["calibrated"],2938),
           ("Nominal: calibrated learned",r["metrics"]["test"]["learned"]["calibrated"],2938),
           ("Shift A: calibrated kinematic",s["metrics"]["kinematic"]["calibrated"],2758),
           ("Shift A: calibrated learned",s["metrics"]["learned"]["calibrated"],2758),
           ("Shift B: learned + abstention",g["domain_screening"],2788)]
    lines=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="380" viewBox="0 0 1000 380">',
           '<rect width="1000" height="380" fill="#f7f9fc"/>',
           '<g font-family="system-ui,sans-serif" fill="#122642">',
           '<text x="35" y="40" font-size="24" font-weight="700">v0.10 | Short-horizon body-envelope diagnostics</text>',
           '<text x="35" y="68" font-size="14">Native MuJoCo clearance queries; correlated samples, not a physical safety proof.</text>',
           '<text x="355" y="100" font-size="13" font-weight="600">Safe query acceptance</text>',
           '<text x="787" y="100" font-size="13" font-weight="600">Unsafe accepted</text>']
    for i,(label,m,den) in enumerate(items):
        y=126+i*43;safe=m["safe_admitted"];u=m["unsafe_admitted"];ut=m["unsafe_queries"]
        lines.extend([f'<text x="35" y="{y+17}" font-size="15">{label}</text>',
        f'<rect x="355" y="{y}" width="330" height="22" rx="4" fill="#dfe6ee"/>',
        f'<rect x="355" y="{y}" width="{330*safe/den:.2f}" height="22" rx="4" fill="#317c99"/>',
        f'<text x="695" y="{y+17}" font-size="14">{safe}/{den}</text>',
        f'<text x="820" y="{y+17}" font-size="15" fill="{("#b54336" if u else "#287450")}">{u}/{ut}</text>'])
    lines.extend(['<text x="35" y="360" font-size="14" fill="#b54336" font-weight="600">Nominal benefit; shifted-command gates fail. No default promotion.</text>','</g></svg>'])
    Path(out).write_text("\n".join(lines)+"\n")

if __name__=="__main__":plot(ROOT/"evidence/terrain_envelope_v10.svg")
