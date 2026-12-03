"""Additional analyses of frozen forecasts; no refitting or change to the experiment."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

ADAPTIVE = "AdaptiveLeadRegimeWeighted"
CONTROLS = ["WeightedEnsemble", "LeadWeightedEnsemble", "StaticMAEEnsemble"]
HS = [("24h", 24, [7, 14, 28]), ("7d", 168, [3, 5, 7]), ("1m", 720, [5, 7, 9])]


def interval(values, length, repetitions, seed, alpha):
    n = len(values)
    rng = np.random.default_rng(seed)
    starts = rng.integers(
        0, n - length + 1, size=(repetitions, int(np.ceil(n / length)))
    )
    indices = (starts[:, :, None] + np.arange(length)).reshape(repetitions, -1)[:, :n]
    counts = np.stack([np.bincount(i, minlength=n) for i in indices])
    samples = counts @ values / n
    return np.quantile(samples, [alpha / 2, 1 - alpha / 2], axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    results = args.input_dir.resolve()
    output = args.output_dir or results / "robustness"
    output.mkdir(parents=True, exist_ok=True)

    source = results / "test_predictions_all.csv.gz"
    before = sha256(source.read_bytes()).hexdigest()
    frame = pd.read_csv(
        source,
        usecols=[
            "horizon_name",
            "origin_timestamp",
            "target_timestamp",
            "lead_hours",
            "model",
            "y_true",
            "y_pred",
        ],
        parse_dates=["origin_timestamp", "target_timestamp"],
    )
    frame = frame[frame.model.isin(CONTROLS + [ADAPTIVE])].copy()
    frame["loss"] = (frame.y_true - frame.y_pred).abs()
    old = pd.read_csv(results / "paired_comparisons.csv").set_index(
        ["horizon_name", "comparator"]
    )
    bonferroni = []
    quarters = []
    trajectories = []
    for hi, (name, H, lengths) in enumerate(HS):
        panel = (
            frame[frame.horizon_name == name]
            .pivot(
                index=["origin_timestamp", "lead_hours"], columns="model", values="loss"
            )
            .sort_index()
        )
        differences = (
            panel[CONTROLS].sub(panel[ADAPTIVE], axis=0).groupby(level=0).mean()
        )
        assert len(panel) == len(differences) * H
        # Reproduce the published 4000-draw primary intervals before extracting
        # corrected percentiles from the same realizations and all block lengths.
        primary = 7 if H == 24 else 5
        reproduced = interval(differences.to_numpy(), primary, 4000, 42 + hi, 0.05)
        for ci, control in enumerate(CONTROLS):
            expected = old.loc[(name, control)]
            assert abs(differences[control].mean() - expected.delta_MAE) < 1e-9
            assert (
                np.max(abs(reproduced[:, ci] - [expected.lower, expected.upper])) < 1e-9
            )
        for length in lengths:
            for family_size in [3, 9]:
                corrected = interval(
                    differences.to_numpy(), length, 20000, 42 + hi, 0.05 / family_size
                )
                for ci, control in enumerate(CONTROLS):
                    bonferroni.append(
                        dict(
                            horizon_name=name,
                            horizon_hours=H,
                            comparator=control,
                            family_size=family_size,
                            alpha_family=0.05,
                            confidence_individual=1 - 0.05 / family_size,
                            block_origins=length,
                            primary=length == primary,
                            repetitions=20000,
                            seed=42 + hi,
                            delta_MAE=float(differences[control].mean()),
                            lower=float(corrected[0, ci]),
                            upper=float(corrected[1, ci]),
                        )
                    )
        for quarter, sub in differences[differences.index.year == 2022].groupby(
            differences[differences.index.year == 2022].index.quarter
        ):
            for control in CONTROLS:
                quarters.append(
                    dict(
                        horizon_name=name,
                        horizon_hours=H,
                        quarter=int(quarter),
                        origin_count=len(sub),
                        comparator=control,
                        delta_MAE=float(sub[control].mean()),
                    )
                )
        d = differences.reset_index()
        d.insert(0, "horizon_name", name)
        trajectories.append(d)

    assert sha256(source.read_bytes()).hexdigest() == before
    pd.DataFrame(bonferroni).to_csv(output / "bonferroni_intervals.csv", index=False)
    pd.DataFrame(quarters).to_csv(output / "quarterly_comparisons.csv", index=False)
    pd.concat(trajectories, ignore_index=True).to_csv(
        output / "trajectory_comparisons.csv", index=False
    )
    manifest = {
        "source_sha256": before,
        "source_unchanged": True,
        "base_forecasts_and_weights_unchanged": True,
        "family_definition": "Three horizons within each comparator, plus the more conservative family of all nine combinations of the three horizons and three displayed comparators.",
        "inference": "Bonferroni-corrected moving-block percentile bootstrap; conditional on fixed models. Approximate coverage, not an exact finite-sample guarantee.",
        "quarter_definition": "Grouped by forecast issuance quarter in 2022; trajectories may cross quarter boundaries. Exploratory descriptive analysis only.",
    }
    (output / "robustness_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(pd.DataFrame(bonferroni).query("primary").to_string(index=False))
    print(
        pd.DataFrame(quarters)
        .query("comparator == 'LeadWeightedEnsemble'")
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
