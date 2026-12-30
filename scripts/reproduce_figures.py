"""Render all quantitative figures from public tables. Run from any working directory."""
import argparse
import os
from io import StringIO
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from property_energy.modeling import paper4_figures as plots
from figures import figure2, figure_s1, figure_s3, figure_s4, figure_s5, shared


def supplementary(output):
    data = ROOT / "data"
    six = data / "six_city"
    sup = data / "supplementary"

    def frame(folder, name):
        return pd.read_csv(folder / (name + ".csv"), dtype={"segment": str})

    def read(name):
        return json.loads((six / (name + ".json")).read_bytes())

    terms = frame(sup, "pooled_terms")
    segments = frame(sup, "segment_cells")
    h6 = frame(sup, "h6_cells")
    hypotheses = read("hypotheses")
    calls = {
        2: lambda: plots.figure2(frame(six, "confirmation_features"), frame(six, "confirmation_sets"), read("development_counts")),
        6: lambda: plots.figure5(terms, frame(sup, "h5_cells"), hypotheses, target="EI"),
        7: lambda: plots.figure6(segments, h6, hypotheses),
        8: lambda: plots.figure6(segments, h6, hypotheses, target="EI"),
        9: lambda: plots.figure7(frame(six, "small_segment_loss_share"), frame(six, "x2_learned_segments"),
                              frame(six, "x3_city_pooling"), frame(six, "pooled_modelled"),
                              (six / "x2_development_table.md").read_text(encoding="utf-8")),
    }
    custom = {1: figure_s1, 3: figure_s3, 4: figure_s4, 5: figure_s5}
    for i in range(1, 10):
        if i in custom:
            custom[i].build(output)
            print(f"Figure S{i}")
            continue
        render = calls[i]
        with matplotlib.rc_context({**plots.STYLE, "svg.hashsalt": f"figure_s{i}"}):
            fig, plotted = render()
            expected = pd.read_csv(data / "figures" / f"figure_s{i}.csv", dtype={"segment": str})
            # A weight column can contain both a numerical grid value and the label "w*".
            actual = pd.read_csv(StringIO(plotted.to_csv(index=False)), dtype={"segment": str})
            pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-9, atol=1e-10)
            plots.export(fig, output / f"figure_s{i}")
        print(f"Figure S{i}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1798156800")
    figure2.build(args.output)
    print("Figure 2")
    shared.build(args.output)
    supplementary(args.output)


if __name__ == "__main__":
    main()
