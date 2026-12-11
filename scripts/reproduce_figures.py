"""Render all quantitative figures from public tables. Run from any working directory."""
import argparse
import importlib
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
    calls = (
        lambda: plots.figure2(frame(six, "confirmation_features"), frame(six, "confirmation_sets"), read("development_counts")),
        lambda: plots.figure6(segments, h6, hypotheses),
        lambda: plots.figure5(terms, frame(sup, "h5_cells"), hypotheses, target="EI"),
        lambda: plots.figure6(segments, h6, hypotheses, target="EI"),
        lambda: plots.figure7(frame(six, "small_segment_loss_share"), frame(six, "x2_learned_segments"),
                              frame(six, "x3_city_pooling"), frame(six, "pooled_modelled"),
                              (six / "x2_development_table.md").read_text(encoding="utf-8")),
    )
    for i, render in enumerate(calls, start=1):
        with matplotlib.rc_context(plots.STYLE):
            fig, plotted = render()
            expected = pd.read_csv(data / "figures" / f"figures{i}.csv", dtype={"segment": str})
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
    for number in range(2, 8):
        plot = importlib.import_module(f"figures.figure{number}")
        print(f"Figure {number}: {plot.build(args.output).name}")
    supplementary(args.output)


if __name__ == "__main__":
    main()

