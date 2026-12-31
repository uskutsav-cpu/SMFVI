"""Decoders for the two public source formats, after the GSE293065 Git lock.

Field names and units follow the downloaded records. The only expression
join is by exact source symbol. These readers never receive signature genes.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)


from collections import Counter, defaultdict
import csv
import gzip
from hashlib import md5
import json
import re
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

from .common import CLINICAL, check
from .scoring import symbol_key
from .validation import Cohort

GEO = "GSE21257_series_matrix.txt.gz"
GPL = "GPL10295_family.soft.gz"
DICTIONARY = "TARGET_OS_CDE_20230329.xlsx"
DISCOVERY = "TARGET_OS_ClinicalData_Discovery_20230709.xlsx"
VALIDATION = "TARGET_OS_ClinicalData_Validation_20230329.xlsx"
STAR = "TARGET-OS.expression_files.json"
GDC_FILES = (STAR, "TARGET-OS.cases.json", "TARGET-OS.clinical_files.json", "TARGET-OS.follow_ups.json")
DAYS_PER_YEAR = 365.25
SITES = {
    "Long bones of lower limb and associated joints": 0.,
    "Short bones of lower limb and associated joints": 0.,
    "Long bones of upper limb, scapula and associated joints": 0.,
    "Pelvic bones, sacrum, coccyx and associated joints": 1.,
    "Not Reported": np.nan, "Bone, NOS": np.nan, None: np.nan,
}
STAGES = {"No Metastasis": 0., "Metastasis, NOS": 1., "Not Reported": np.nan, None: np.nan}
SEX = {"male": 1., "female": 0., None: np.nan, "not reported": np.nan}
GRADE = {"1": 0., "2": 0., "3": 1., "4": 1., "Unknown": np.nan}


def collapse(symbols, values):
    """Average duplicate rows on the supplied scale before within-gene standardization."""
    x = np.asarray(values, float)
    check(x.ndim == 2 and x.shape[0] == len(symbols), "wrong expression orientation")
    names = [symbol_key(v) if v is not None else "" for v in symbols]
    defined = np.array([s not in ("NA", "NONE", "N/A", "NULL", "UNKNOWN") and
                        bool(re.fullmatch(r"[A-Z0-9][A-Z0-9._-]*", s)) for s in names])
    good = np.flatnonzero(defined)
    check(len(good) > 0, "no annotated rows")
    genes, index, count = np.unique(np.asarray(names)[good], return_inverse=True, return_counts=True)
    out = np.zeros((len(genes), x.shape[1]), float)
    np.add.at(out, index.reshape(-1), x[good])
    out /= count[:, None]
    finite = np.isfinite(out).all(1)
    keep = np.zeros(len(genes), bool)
    keep[finite] = out[finite].std(1, ddof=1) > 1e-12
    details = dict(source_rows=len(names), unmapped=sum(not s for s in names),
                   excluded_non_single_or_invalid=int((~defined).sum())-sum(not s for s in names),
                   accepted_rows=len(good), distinct_symbols=len(genes),
                   repeated_symbols=int((count > 1).sum()), duplicate_rows_collapsed=len(good)-len(genes),
                   nonfinite=int((~finite).sum()), constant=int(finite.sum()-keep.sum()), varying=int(keep.sum()))
    return genes[keep].tolist(), out[keep], details


def platform_map(path):
    """Only the original GPL10295 table at the head of the SOFT file is needed."""
    with gzip.open(path, "rt", encoding="latin1") as stream:
        rows = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        platform = next((r for r in rows if r and r[0].startswith("^PLATFORM")), None)
        check(platform == ["^PLATFORM = GPL10295"], "unexpected array platform")
        for r in rows:
            if r == ["!platform_table_begin"]:
                break
        fields = next(rows)
        a, b = fields.index("ID"), fields.index("Symbol")
        mapping = {}
        for r in rows:
            if r == ["!platform_table_end"]:
                break
            check(r[a] and r[a] not in mapping, "ambiguous or duplicated platform probe")
            mapping[r[a]] = r[b].strip()
        else:
            raise ValueError("truncated GPL table")
    return mapping


def geo_outcome(status, group):
    """The source's group is a binary endpoint independent of the vital status field."""
    v = re.fullmatch(r"(Alive|Deceased) at (\d+) months after diagnosis of the primary tumor", status)
    if v is None:
        # One record uses a shorter wording.
        v = re.fullmatch(r"(Deceased) after (\d+) months\.", status)
    check(v is not None, "unrecognized overall survival text")
    time, death = int(v[2]), int(v[1] == "Deceased")
    if group == "No metastases":
        delay = None
    elif group == "Metastases present at diagnosis":
        delay = 0
    else:
        hit = re.fullmatch(r"Metastases at (\d+) months after diagnosis of the primary tumor", group)
        check(hit is not None, "unrecognized metastasis group")
        delay = int(hit[1])
    return time, death, int(delay is not None), delay


def geo():
    annotation = platform_map(CLINICAL/GPL)
    metadata, traits = {}, {}
    with gzip.open(CLINICAL/GEO, "rt", encoding="utf-8-sig") as f:
        lines = csv.reader(f, delimiter="\t")
        for row in lines:
            if not row:
                continue
            if row[0] == "!series_matrix_table_begin":
                break
            if row[0] == "!Sample_characteristics_ch1":
                keys, values = zip(*(x.split(": ", 1) for x in row[1:]), strict=True)
                check(len(set(keys)) == 1 and keys[0] not in traits, "inconsistent GEO metadata")
                traits[keys[0]] = values
            else:
                metadata[row[0]] = row[1:]
        head = next(lines)
        ids = head[1:]
        check(metadata["!Series_geo_accession"] == ["GSE21257"] and head[0] == "ID_REF" and
              len(set(ids)) == len(ids) == len(set(metadata["!Sample_title"])) == 53, "wrong GEO series")
        check(ids == metadata["!Sample_geo_accession"] and set(metadata["!Sample_platform_id"]) == {"GPL10295"}
              and all(len(v) == len(ids) for v in traits.values()), "GEO sample alignment")
        check(set(metadata["!Sample_source_name_ch1"]) == {"Osteosarcoma pre-chemotherapy biopsy"},
              "unexpected specimen")
        check(all("variance stabilizing transformation" in x and "robust spline normalization" in x
                  for x in metadata["!Sample_data_processing"]), "unrecognized GEO scale")
        values = np.empty((len(annotation), len(ids)), float)
        probes, seen = [], set()
        for r in lines:
            if r == ["!series_matrix_table_end"]:
                break
            check(len(r) == len(head) and r[0] in annotation and r[0] not in seen, "probe mismatch")
            values[len(probes)] = r[1:]
            probes.append(r[0])
            seen.add(r[0])
        else:
            raise ValueError("truncated series matrix")
    check(len(probes) == len(annotation) == 48701 and np.isfinite(values).all(), "incomplete array")
    genes, x, details = collapse([annotation[p] for p in probes], values)
    ages = [re.fullmatch(r"(\d+) months", s) for s in traits["age"]]
    check(all(ages), "invalid age in months")
    covars = dict(age10=np.array([int(a[1])/120 for a in ages]),
                  male=np.array([{"M": 1., "F": 0.}[v] for v in traits["gender"]]),
                  huvos_good=np.array([GRADE[s] for s in traits["huvos grade"]]))
    clinical = [geo_outcome(s, g) for s, g in zip(traits["status"], traits["group"], strict=True)]
    t, e, y, delays = zip(*clinical, strict=True)
    check(sum(y) == 34 and len(y)-sum(y) == 19, "published five-year groups disagree")
    delayed = [d for d in delays if d is not None and d > 0]
    info = dict(expression=GEO, platform=GPL, platform_key="nuID ID to Symbol", study_pmid="21372215",
                samples=len(ids), platform_rows=len(annotation), unmatched_probes=0,
                scale="Published lumi variance stabilization and robust spline normalization, no second log",
                range=[float(values.min()), float(values.max())], mapping=details,
                survival="Sample status in months from diagnosis. Deceased is the death event.",
                reported_short_death_format=sum(s.startswith("Deceased after ") for s in traits["status"]),
                age="Age in months divided by 120", male=int(covars["male"].sum()),
                grade_counts=dict(Counter(traits["huvos grade"])),
                huvos_good="Post-treatment grades 3 and 4 versus 1 and 2, unknown excluded from that model",
                grouping="Use the metastasis group verbatim, including metastatic presentation",
                cases=sum(y), controls=len(y)-sum(y), metastatic_at_diagnosis=delays.count(0),
                subsequent_metastasis=len(delayed), subsequent_range_months=[min(delayed), max(delayed)],
                beyond_five_years=sum(d > 60 for d in delayed),
                metastasis_after_last_observation=sum(d is not None and d > u for u, d in zip(t, delays, strict=True)),
                controls_under_five_years=sum(g == 0 and u < 60 for u, g in zip(t, y, strict=True)),
                deaths_by_group={label: sum(z for z, case in zip(e, y, strict=True) if case == cls)
                                 for cls, label in enumerate(("controls", "cases"))})
    return Cohort("GSE21257", ids, genes, x, np.array(t, float), np.array(e, int), covars, np.array(y, int)), info


def api_rows(name):
    doc = json.loads((CLINICAL/name).read_text())
    body = doc["data"]
    check(not doc.get("warnings") and len(body["hits"]) == body["pagination"]["total"], "incomplete GDC query")
    return body["hits"]


def verified_file(record, path):
    """Check the producer-provided MD5 and size in addition to the local SHA-256."""
    check(record["access"] == "open" and path.stat().st_size == record["file_size"], "GDC size mismatch")
    check(md5(path.read_bytes()).hexdigest() == record["md5sum"], "GDC MD5 mismatch")
    return path


def worksheet(path):
    """Read the first worksheet of the unmodified TARGET XLSX, including missing cells."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with ZipFile(path) as workbook:
        strings = ["".join(e.itertext()) for e in
                   ElementTree.fromstring(workbook.read("xl/sharedStrings.xml")).iter(ns+"si")]
        tab = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
    data = []
    for row in tab.iter(ns+"row"):
        cells = {}
        for c in row.iter(ns+"c"):
            key = re.sub(r"\d+$", "", c.get("r"))
            raw = c.findtext(ns+"v")
            if raw is not None:
                cells[key] = strings[int(raw)] if c.get("t") == "s" else raw
        if cells:
            data.append(cells)
    header = data[0]
    check(len(header) == len(set(header.values())), "nonunique TARGET field names")
    return [{header[k]: v.strip() for k, v in r.items()} for r in data[1:]]


def supplements():
    files = {r["file_name"]: r for r in api_rows("TARGET-OS.clinical_files.json")}
    code, first, second = (worksheet(verified_file(files[name], CLINICAL/name))
                           for name in (DICTIONARY, DISCOVERY, VALIDATION))
    fields = {r.get("Column Header") for r in code}
    check({"Overall Survival Time in Days", "Vital Status", "Disease at diagnosis",
           "Age at Diagnosis in Days", "Primary tumor site", "Specific tumor site"} <= fields,
          "unrecognized TARGET clinical dictionary")
    rows = {r["TARGET USI"]: r for r in first+second}
    check(len(rows) == len(first)+len(second), "duplicate TARGET supplement identifier")
    return rows, first, second


def target_outcome(demographic, diagnosis, followups):
    """Use GDC days to death for deaths, and the last observed contact for survivors."""
    vital = demographic.get("vital_status")
    if vital == "Dead":
        t, e = demographic.get("days_to_death"), 1
    elif vital == "Alive":
        check(demographic.get("days_to_death") is None, "live case with GDC death time")
        contacts = [diagnosis.get("days_to_last_follow_up"), *followups]
        t, e = max((v for v in contacts if v is not None and np.isfinite(v) and v >= 0), default=None), 0
    elif vital in (None, "Unknown", "Not Reported"):
        return None
    else:
        raise ValueError("unrecognized vital status")
    return None if t is None or not np.isfinite(t) or t < 0 else (float(t), e)


def diagnosis_site(diagnosis, supplement):
    """Prefer the detailed location. A broad limb field can disagree for pelvic tumors."""
    detailed = SITES[diagnosis.get("tissue_or_organ_of_origin")]
    exact = supplement.get("Specific tumor site")
    broad = supplement.get("Primary tumor site")
    if exact:
        named = {"Ilium": 1., "Pelvis": 1., "Sacrum": 1., "Tibia": 0., "Humerus": 0.,
                 "Fibula": 0., "Femur": 0., "Radius": 0., "Arm NOS": 0., "Leg NOS": 0., "Foot NOS": 0.}
        if exact in named:
            check(not np.isfinite(detailed) or detailed == named[exact],
                  "specific GDC and TARGET sites disagree")
            detailed = named[exact]
    if np.isfinite(detailed):
        return detailed
    return {"Leg/foot": 0., "Arm/hand": 0., "Pelvis": 1.}.get(broad, np.nan)


def gdc_inventory(cases, files):
    """Confirm sample, aliquot and diagnosis mapping before any survival matching."""
    candidates = defaultdict(list)
    for r in files:
        check(r["data_type"] == "Gene Expression Quantification" and r["access"] == "open" and
              r["analysis"]["workflow_type"] == "STAR - Counts", "unexpected GDC expression product")
        check(len(r["cases"]) == len(r["associated_entities"]) == 1 and
              len(r["cases"][0]["samples"]) == 1, "ambiguous GDC specimen")
        link = r["cases"][0]
        patient, sample = link["submitter_id"], link["samples"][0]
        ident = sample["submitter_id"]
        aliquot = r["associated_entities"][0]["entity_submitter_id"]
        check(ident.startswith(patient+"-") and aliquot.startswith(ident+"-"), "GDC aliquot mismatch")
        actual = [s for s in cases[patient]["samples"] if s["submitter_id"] == ident]
        check(len(actual) == 1 and actual[0]["sample_type"] == sample["sample_type"], "GDC case mismatch")
        if sample["sample_type"] == "Primary Tumor":
            check(sample["tissue_type"] == "Tumor" and actual[0]["tumor_descriptor"] == "Primary"
                  and ident.removeprefix(patient+"-").startswith("01"), "unexpected tumor type")
            candidates[patient].append((aliquot, r["file_id"]))
    return {patient: sorted(options)[0][1] for patient, options in sorted(candidates.items())}, candidates


def star_matrix(paths):
    """Read the unstranded TPM field and its GENCODE v36 annotations from each STAR file."""
    reference = None
    totals = []
    for j, path in enumerate(paths):
        with path.open() as f:
            check(next(f).strip() == "# gene-model: GENCODE v36", "unexpected gene model")
            reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            header = next(reader)
            check(header[:2] == ["gene_id", "gene_name"], "unexpected GDC gene fields")
            column = header.index("tpm_unstranded")
            qc = [next(reader)[0] for _ in range(4)]
            check(qc == ["N_unmapped", "N_multimapping", "N_noFeature", "N_ambiguous"], "missing STAR QC")
            rows = [(r[0], r[1], float(r[column])) for r in reader]
        if reference is None:
            reference = [(gene, symbol) for gene, symbol, _ in rows]
            check(all(re.fullmatch(r"ENSG\d+\.\d+(?:_PAR_Y)?", name) for name, _ in reference),
                  "unrecognized versioned Ensembl gene")
            # Keep the pseudoautosomal suffix on Y-linked copies.
            stable = [re.sub(r"\.\d+(?=_PAR_Y$|$)", "", g) for g, _ in reference]
            check(len(set(stable)) == len(stable) == 60660, "ambiguous Ensembl identifiers")
            values = np.empty((len(rows), len(paths)), float)
        check(reference == [(gene, symbol) for gene, symbol, _ in rows], "inconsistent Ensembl or symbol axis")
        values[:, j] = [val for _, _, val in rows]
        totals.append(float(values[:, j].sum()))
    check(reference and np.isfinite(values).all() and (values >= 0).all()
          and np.allclose(totals, 1e6, atol=10., rtol=0), "invalid unlogged TPM")
    genes, scaled, profile = collapse([name for _, name in reference], np.log2(1.+values))
    profile.update(tpm_sum_range=[min(totals), max(totals)], pseudoautosomal_suffix_preserved=True)
    return genes, scaled, profile


def target():
    source = api_rows("TARGET-OS.cases.json")
    cases = {r["submitter_id"]: r for r in source}
    files = api_rows(STAR)
    follow = {r["submitter_id"]: [x.get("days_to_follow_up") for x in r.get("follow_ups", [])]
              for r in api_rows("TARGET-OS.follow_ups.json")}
    check(len(cases) == len(source) == len(follow) and set(cases) == set(follow), "case inventory")
    primary, options = gdc_inventory(cases, files)
    paths = {r["file_id"]: verified_file(r, CLINICAL/(r["file_id"]+".star.tsv")) for r in files}
    check(len(paths) == len(files), "duplicate STAR file")
    trial, first, second = supplements()
    people, audit, differences = [], Counter(), []
    for patient, uid in primary.items():
        row = cases[patient]
        check(len(row["diagnoses"]) == 1, "ambiguous diagnosis")
        diag, demographic = row["diagnoses"][0], row["demographic"]
        check(diag["primary_diagnosis"] == "Osteosarcoma, NOS", "unexpected disease")
        if row.get("index_date") is None:
            audit["unspecified_index_date"] += 1
        else:
            check(row["index_date"] == "Diagnosis" and diag.get("diagnosis_is_primary_disease") is True
                  and diag.get("days_to_diagnosis") == 0, "unexpected GDC time origin")
        supplemental = trial.get(patient, {})
        age_days = diag.get("age_at_diagnosis")
        sex = SEX[demographic.get("sex_at_birth")]
        stage = STAGES[diag.get("metastasis_at_diagnosis")]
        site = diagnosis_site(diag, supplemental)
        if np.isfinite(site) and not np.isfinite(SITES[diag.get("tissue_or_organ_of_origin")]):
            audit["site_from_supplement_only"] += 1
        event = target_outcome(demographic, diag, follow[patient])
        if supplemental:
            audit["supplement_matches"] += 1
            check(np.isclose(age_days, float(supplemental["Age at Diagnosis in Days"]), atol=1e-6, rtol=0)
                  and {"Male": 1., "Female": 0.}[supplemental["Gender"]] == sex, "age or sex mismatch")
            text = supplemental["Disease at diagnosis"].casefold()
            check(text in ("metastatic", "metastatic (confirmed)", "non-metastatic (confirmed)")
                  and stage == int(text.startswith("metastatic")), "GDC stage disagreement")
            broad = {"Leg/foot": 0., "Arm/hand": 0., "Pelvis": 1.}[supplemental["Primary tumor site"]]
            audit["specific_vs_broad_site_disagreement"] += int(broad != site)
            status = supplemental.get("Vital Status")
            check((status or "Not Reported") == demographic["vital_status"], "vital-status disagreement")
            if event is not None:
                audit["survival_comparisons"] += 1
                gap = event[0]-float(supplemental["Overall Survival Time in Days"])
                if not np.isclose(gap, 0., atol=1e-6):
                    differences.append(float(round(gap, 6)))
                    audit["discordant_death_days" if event[1] else "discordant_last_contact_days"] += 1
            else:
                check(not status and not supplemental.get("Overall Survival Time in Days"),
                      "unresolved supplemental survival record")
        if event is None:
            audit["missing_vital_status" if demographic["vital_status"] == "Not Reported"
                  else "missing_or_invalid_time"] += 1
            continue
        t, death = event
        audit["zero_day_censors"] += int(t == 0 and death == 0)
        audit["survivors_with_follow_up_records"] += int(not death and bool(follow[patient]))
        if not death:
            check(t == diag.get("days_to_last_follow_up"), "GDC last-contact fields disagree")
        people.append(dict(identifier=patient, path=paths[uid], months=t*12./DAYS_PER_YEAR, death=death,
                           age10=age_days/(DAYS_PER_YEAR*10) if age_days is not None else np.nan,
                           male=sex, metastatic_dx=stage, axial=site))
    check(len(people) >= 80, "fewer than 80 matched diagnostic tumors")
    genes, x, mapping = star_matrix([r["path"] for r in people])
    covars = {key: np.array([r[key] for r in people], float)
              for key in ("age10", "male", "metastatic_dx", "axial")}
    detail = dict(project="TARGET-OS", source="NCI Genomic Data Commons open API",
                  expression="STAR - Counts, GENCODE v36 gene_id to embedded gene_name",
                  scale="log2(1 + tpm_unstranded) once, then duplicate-symbol mean",
                  project_cases=len(cases), expression_files=len(files), verified_md5=len(paths),
                  primary_patients=len(primary), duplicate_primary_files=sum(len(v)-1 for v in options.values()),
                  selection="Primary Tumor, primary tumor descriptor and specimen code 01, first aliquot by ID",
                  phenotype_source="demographic, diagnoses, samples and follow_ups from the GDC cases endpoint",
                  survival="days_to_death for deaths, latest days_to_last_follow_up or days_to_follow_up for survivors",
                  time_conversion="days times 12 / 365.25, zero-day censoring retained",
                  age="age_at_diagnosis in days / 3652.5", sex="sex_at_birth, male = 1",
                  metastatic_dx="metastasis_at_diagnosis, Metastasis NOS = 1 and No Metastasis = 0",
                  axial="Pelvic bones, sacrum and coccyx = 1, limb bones = 0, unspecified bone site missing",
                  covariate_ones={k: int(np.sum(v == 1)) for k, v in covars.items() if k != "age10"},
                  supplement_files=[DICTIONARY, DISCOVERY, VALIDATION],
                  supplement_rows=[len(first), len(second)],
                  supplement_overlap=[sum(r["TARGET USI"] in primary for r in rows) for rows in (first, second)],
                  supplement_checks=dict(audit), gdc_minus_supplement_days=sorted(differences),
                  precedence="Use current harmonized GDC times. Prefer specific tissue location to the broad site field.",
                  mapping=mapping)
    return Cohort("TARGET-OS", [r["identifier"] for r in people], genes, x,
                  np.array([r["months"] for r in people]), np.array([r["death"] for r in people]), covars), detail


def load_cohorts(archive):
    """Verify pinned local bytes before parsing. No network actions or score selection."""
    book = archive.verify()
    registered = set(book["downloads"])
    check({GEO, GPL, DICTIONARY, DISCOVERY, VALIDATION, *GDC_FILES} <= registered, "missing source receipt")
    required = {r["file_id"]+".star.tsv" for r in api_rows(STAR)}
    check(required <= registered, "missing RNA receipt")
    a, info_a = target()
    b, info_b = geo()
    a.validate()
    b.validate()
    return [a, b], {a.name: info_a, b.name: info_b}
