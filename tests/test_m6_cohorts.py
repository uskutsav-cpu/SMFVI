"""Unit checks of source decoding using service-independent examples."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)


import numpy as np
import pytest

from smfvi_ft.m6.cohorts import (collapse, diagnosis_site, gdc_inventory,
                                 geo_outcome, target_outcome)


def test_m6_average_duplicate_symbols_and_drop_unusable_measurements():
    names = [" Wnt1 ", "wnt1", "", None, "R2///R3", "K-1", "UNCHANGED", "BAD", "Z"]
    values = np.array([[1, 2, 3], [9, 4, 7], [5, 0, 1], [1, 2, 3], [1, 7, 8],
                       [1, 0, 3], [3, 3, 3], [1, np.nan, 2], [4, 5, 6]])
    genes, expression, counts = collapse(names, values)
    assert genes == ["K-1", "WNT1", "Z"]
    np.testing.assert_array_equal(expression, [[1, 0, 3], [5, 3, 5], [4, 5, 6]])
    assert counts["constant"] == counts["nonfinite"] == counts["repeated_symbols"] == 1
    assert counts["excluded_non_single_or_invalid"] == 1 and counts["unmapped"] == 2
    assert counts["source_rows"] == (counts["unmapped"]+counts["excluded_non_single_or_invalid"]
                                    +counts["accepted_rows"])


def test_m6_death_is_not_the_metastasis_time_and_prevalent_disease_counts():
    group = "Metastases at 10 months after diagnosis of the primary tumor"
    assert geo_outcome("Deceased at 47 months after diagnosis of the primary tumor", group) == (47, 1, 1, 10)
    assert geo_outcome("Deceased after 38 months.", "Metastases present at diagnosis") == (38, 1, 1, 0)
    alive = "Alive at 120 months after diagnosis of the primary tumor"
    assert geo_outcome(alive, "No metastases") == (120, 0, 0, None)
    assert geo_outcome(alive, group) == (120, 0, 1, 10)
    with pytest.raises(ValueError, match="survival"):
        geo_outcome("Unknown", group)
    with pytest.raises(ValueError, match="metastasis"):
        geo_outcome(alive, "Unknown group")


def test_m6_gdc_endpoint_priority_and_unknown_status():
    follow = {"days_to_last_follow_up": 85}
    assert target_outcome(dict(vital_status="Dead", days_to_death=115), follow, [90]) == (115., 1)
    assert target_outcome(dict(vital_status="Alive"), follow, [80, 110]) == (110., 0)
    assert target_outcome(dict(vital_status="Alive"), {"days_to_last_follow_up": 0}, []) == (0., 0)
    assert target_outcome(dict(vital_status="Dead"), follow, [110]) is None
    assert target_outcome(dict(vital_status="Not Reported"), follow, [110]) is None
    assert target_outcome(dict(vital_status="Dead", days_to_death=-1), follow, []) is None
    with pytest.raises(ValueError, match="live case"):
        target_outcome(dict(vital_status="Alive", days_to_death=115), follow, [])


def test_m6_specific_location_precedes_broad_region():
    pelvis = dict(tissue_or_organ_of_origin="Pelvic bones, sacrum, coccyx and associated joints")
    assert diagnosis_site(pelvis, {"Specific tumor site": "Ilium", "Primary tumor site": "Leg/foot"}) == 1
    assert np.isnan(diagnosis_site({"tissue_or_organ_of_origin": "Bone, NOS"}, {}))
    assert diagnosis_site({}, {"Primary tumor site": "Leg/foot"}) == 0
    with pytest.raises(ValueError, match="disagree"):
        diagnosis_site(pelvis, {"Specific tumor site": "Femur"})


def test_m6_one_diagnostic_specimen_per_patient_no_recurrence():
    files, samples = [], []
    for code in ["01B", "02A", "01A"]:
        k = "SUBJECT-"+code
        kind = "Primary Tumor" if code.startswith("01") else "Recurrent Tumor"
        s = dict(submitter_id=k, sample_type=kind, tissue_type="Tumor",
                 tumor_descriptor="Primary" if code.startswith("01") else "Recurrence")
        samples.append(s)
        files.append(dict(file_id="file-"+code, data_type="Gene Expression Quantification",
                          access="open", analysis={"workflow_type": "STAR - Counts"},
                          cases=[dict(submitter_id="SUBJECT", samples=[s])],
                          associated_entities=[dict(entity_submitter_id=k+"-RNA")]))
    cases = {"SUBJECT": {"samples": samples}}
    selected, options = gdc_inventory(cases, files)
    assert selected == {"SUBJECT": "file-01A"} and len(options["SUBJECT"]) == 2
    files[0]["associated_entities"][0]["entity_submitter_id"] = "UNRELATED-01A-RNA"
    with pytest.raises(ValueError, match="aliquot mismatch"):
        gdc_inventory(cases, files)
