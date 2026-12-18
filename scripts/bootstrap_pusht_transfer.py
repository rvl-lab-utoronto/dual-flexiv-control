"""Paired simulation resampling for the nine curriculum policies, conditional on transfer fit."""

import numpy as np
from pusht_family_replay import FAMILIES, LEVELS, OUT, SEEDS, rows, write_csv


def main():
    data = rows(OUT / "transfer_trials.csv")
    cells = rows(OUT / "transfer_cells.csv")
    records = []
    names = sorted({r["policy"] for r in data if r["policy"] not in FAMILIES})
    assert len(names) == 9
    for model in ("Curriculum", "shared"):
        rng = np.random.default_rng(231)
        a = np.full((len(names), 4, len(SEEDS), 20, 2), np.nan)
        for r in data:
            if (
                r["excluded"] == model
                and r["renderer"] == "original"
                and r["policy"] in names
            ):
                a[
                    names.index(r["policy"]),
                    list(LEVELS).index(r["condition"]),
                    SEEDS.index(int(r["seed"])),
                    int(r["position"]),
                ] = [float(r[k]) for k in ("estimated_sr", "expected_return_iou")]
        assert np.isfinite(a).all()
        avg = a.mean(axis=(1, 2, 3))
        # Identical draw for all policies and all four conditions. Preserve
        # dependence across camera conditions for the same physical start.
        sw = rng.multinomial(5, np.full(5, 0.2), size=5000) / 5
        pw = rng.multinomial(20, np.full(20, 0.05), size=5000) / 20
        b = np.einsum("ds,dp,nspk->dnk", sw, pw, a.mean(axis=1), optimize=True)
        mesh = np.array(
            [
                [
                    np.mean(
                        [
                            float(t[k])
                            for t in cells
                            if t["excluded"] == model
                            and t["renderer"] == "mesh"
                            and t["policy"] == p
                        ]
                    )
                    for k in ("estimated_sr", "expected_return_iou")
                ]
                for p in names
            ]
        )
        for j, key in enumerate(("SR", "return AUC")):
            best = np.argmax(avg[:, j])
            matched = a[:, :, SEEDS.index(14488), :, j].mean(axis=(1, 2))
            print(
                model,
                key,
                "seed 14488",
                names[np.argmax(matched)],
                "3D",
                names[np.argmax(mesh[:, j])],
            )
            for i, p in enumerate(names):
                delta = b[:, best, j] - b[:, i, j]
                row = {
                    "excluded": model,
                    "metric": key,
                    "policy": p,
                    "estimate": avg[i, j],
                    "rank": int(1 + sum(avg[:, j] > avg[i, j])),
                    "nominal": a[i, 0, :, :, j].mean(),
                    "easy": a[i, 1, :, :, j].mean(),
                    "hard": a[i, 2, :, :, j].mean(),
                    "extra_hard": a[i, 3, :, :, j].mean(),
                    "first_fraction": np.mean(b[:, :, j].argmax(axis=1) == i),
                    "leader_gap_low": np.quantile(delta, 0.025),
                    "leader_gap_high": np.quantile(delta, 0.975),
                    "seed_14488": matched[i],
                    "mesh": mesh[i, j],
                }
                records.append(row)
                if p in ("Curriculum 01", "Curriculum 03", "Curriculum 09"):
                    print(
                        p,
                        *(
                            round(row[k], 4)
                            for k in (
                                "estimate",
                                "first_fraction",
                                "leader_gap_low",
                                "leader_gap_high",
                            )
                        ),
                    )
    write_csv(
        OUT / "curriculum.csv",
        sorted(records, key=lambda r: (r["excluded"], r["metric"], r["rank"])),
    )


if __name__ == "__main__":
    main()
