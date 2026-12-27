"""Render compact vector PDFs for the unified-v1 IEEE manuscript.

The renderer deliberately uses only PDF primitives, so it has no plotting
dependency and produces portable vector assets.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "final/figures"
SUMMARY = ROOT / "data/research_results_unified_v1/summary_metrics.csv"


class Pdf:
    def __init__(self, path: Path, width=720, height=420):
        self.path, self.w, self.h, self.ops = path, width, height, []
    def text(self, x, y, value, size=12, bold=False):
        font = "Helvetica-Bold" if bold else "Helvetica"
        escaped = str(value).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        self.ops.append(f"BT /{font} {size} Tf {x:.1f} {y:.1f} Td ({escaped}) Tj ET")
    def line(self, x1, y1, x2, y2, color=(0.2,0.25,0.35), width=1):
        r,g,b=color; self.ops.append(f"{r} {g} {b} RG {width} w {x1} {y1} m {x2} {y2} l S")
    def rect(self, x, y, w, h, color, fill=True):
        r,g,b=color; self.ops.append(f"{r} {g} {b} {'rg' if fill else 'RG'} {x} {y} {w} {h} re {'f' if fill else 'S'}")
    def circle(self, x, y, radius, color):
        # Four cubic Bézier arcs.
        k=0.5522848*radius; r,g,b=color
        self.ops.append(f"{r} {g} {b} rg {x+radius} {y} m {x+radius} {y+k} {x+k} {y+radius} {x} {y+radius} c {x-k} {y+radius} {x-radius} {y+k} {x-radius} {y} c {x-radius} {y-k} {x-k} {y-radius} {x} {y-radius} c {x+k} {y-radius} {x+radius} {y-k} {x+radius} {y} c f")
    def save(self):
        content="\n".join(self.ops).encode("latin-1", "replace")
        objects=[b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>", f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w} {self.h}] /Resources << /Font << /Helvetica 4 0 R /Helvetica-Bold 5 0 R >> >> /Contents 6 0 R >>".encode(), b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>", b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content)]
        out=b"%PDF-1.4\n"; offsets=[]
        for i,obj in enumerate(objects,1): offsets.append(len(out)); out += f"{i} 0 obj\n".encode()+obj+b"\nendobj\n"
        xref=len(out); out += f"xref\n0 {len(objects)+1}\n0000000000 65535 f \n".encode(); out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets); out += f"trailer\n<< /Size {len(objects)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode(); self.path.write_bytes(out)


COLORS=[(0.15,0.39,0.92),(0.10,0.64,0.34),(0.49,0.24,0.78),(0.90,0.35,0.08)]
STRATEGIES=["Nearest Eligible","Current Score","Predictive Demand-Aware","Reinforcement Learning"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s=pd.read_csv(SUMMARY)
    def mean(scenario,strategy,metric): return float(s[(s.scenario==scenario)&(s.strategy==strategy)&(s.metric==metric)].iloc[0]["mean"])
    # Framework diagram.
    p=Pdf(OUT/"unified_fig1_framework.pdf"); p.text(24,385,"MediConnect unified evaluation framework",18,True)
    boxes=[("Reference hospitals",40,250),("Synthetic streams",200,250),("Four strategies",360,250),("Scenario evaluation",520,250),("Paired statistics",280,100)]
    for label,x,y in boxes:
        p.rect(x,y,140,58,(0.90,0.94,1.0)); p.text(x+10,y+33,label,11,True); p.text(x+10,y+16,"isolated from production",8)
    for x1,x2,y in [(180,200,279),(340,360,279),(500,520,279),(590,350,250)]: p.line(x1,y,x2,y)
    p.line(590,250,590,158); p.line(590,158,350,158); p.line(350,158,350,158)
    p.line(350,250,350,158); p.line(350,158,350,158); p.text(250,70,"Same streams, horizons and states per paired seed; operational values are synthetic/model-derived.",9)
    p.save()
    # Scenario load imbalance.
    p=Pdf(OUT/"unified_fig2_load_imbalance.pdf"); p.text(24,390,"Load imbalance by scenario (lower is better)",18,True); left,bottom,w,h=70,70,600,270
    p.line(left,bottom,left,bottom+h); p.line(left,bottom,left+w,bottom)
    scenarios=["normal","surge","icu_reduction","uneven"]; maxv=max(mean(sc,st,"load_imbalance") for sc in scenarios for st in STRATEGIES)
    for j,st in enumerate(STRATEGIES):
        pts=[]
        for i,sc in enumerate(scenarios):
            x=left+i*w/3; y=bottom+h*(1-mean(sc,st,"load_imbalance")/maxv); pts.append((x,y))
            p.text(x-20,bottom-22,sc.replace("_"," ") if j==0 else "",8)
        for (x1,y1),(x2,y2) in zip(pts,pts[1:]): p.line(x1,y1,x2,y2,COLORS[j],2)
        for x,y in pts: p.circle(x,y,4,COLORS[j])
        p.text(500,350-j*18,st,9)
    p.text(8,220,"imbalance",9); p.save()
    # Distance/imbalance trade-off.
    p=Pdf(OUT/"unified_fig3_distance_imbalance.pdf"); p.text(24,390,"Average distance versus load imbalance",18,True); left,bottom,w,h=80,70,580,270
    p.line(left,bottom,left,bottom+h); p.line(left,bottom,left+w,bottom); maxd=max(mean("overall",st,"avg_distance_km") for st in STRATEGIES); maxi=max(mean("overall",st,"load_imbalance") for st in STRATEGIES)
    for j,st in enumerate(STRATEGIES):
        x=left+w*mean("overall",st,"avg_distance_km")/maxd; y=bottom+h*(1-mean("overall",st,"load_imbalance")/maxi); p.circle(x,y,7,COLORS[j]); p.text(x+10,y+3,st,9)
    p.text(300,35,"Average straight-line distance (km)",10); p.text(12,205,"load imbalance",10); p.save()


if __name__=="__main__": main()
