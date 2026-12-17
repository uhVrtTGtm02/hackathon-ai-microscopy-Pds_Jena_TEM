"""The public pipeline must reproduce the frozen submission candidate."""

import csv

import numpy as np

from tem_inverse.predict import predict_all

NM, DEG, ANGSTROM = 1e-6, 1e-6, 1e-9  # far below the 3 nm, 10 degree and 0.02 angstrom score scales


def test_all_92_predictions_match_the_frozen_candidate(data_dir, template_source, frozen_dir):
    rows, _ = predict_all(data_dir, template_source)
    with (frozen_dir / "predictions.csv").open(newline="") as stream:
        frozen = list(csv.DictReader(stream))
    assert [r["case"] for r in rows] == [r["case"] for r in frozen]
    for new, old in zip(rows, frozen, strict=True):
        assert new["specimen"] == old["specimen"], new["case"]
        for key, tol in [("defocus_nm", NM), ("astigmatism_nm", NM), ("a_A", ANGSTROM)]:
            if old[key] == "":
                assert new[key] == "", new["case"]
            else:
                assert abs(new[key] - float(old[key])) <= tol, (new["case"], key)
        if old["astigmatism_deg"]:
            d = (new["astigmatism_deg"] - float(old["astigmatism_deg"]) + 90) % 180 - 90
            assert abs(d) <= DEG, new["case"]


def test_prediction_is_deterministic_and_leaves_the_input_unchanged(data_dir):
    from tem_inverse.part_a import estimate

    with np.load(data_dir / "ctf" / "ctf-000.npz") as z:
        image = z["image"]
    before = image.copy()
    assert estimate(image) == estimate(image)
    assert np.array_equal(image, before)
