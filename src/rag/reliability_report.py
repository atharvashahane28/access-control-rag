"""Render aggregate CSVs as a standalone CPU analysis report."""
from pathlib import Path
import sys
import pandas as pd


def render(folder):
    tables = {name: pd.read_csv(folder/(name+".csv"),dtype={"row":str,"column":str})
              for name in ("dev_reliability","dev_confusion","test_lossy_contrasts","test_generation")}
    data = "const [rel,cm,contrasts,gen]=["+",".join(
        t.to_json(orient="records").replace("<","\\u003c") for t in tables.values())+"]"
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    (folder/"index.html").write_text(page.replace("/* DATA */",data),encoding="utf8")


if __name__=="__main__":
    render(Path(sys.argv[1]))
