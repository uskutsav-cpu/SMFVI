# Author Declarations, Sign-Off Checklist, and AI Assistance Disclosure

**Target Venue:** *Nature Machine Intelligence* (Article; transfer-ready for *Nature Computational Science*)  
**Repository & Release Tag:** `https://github.com/uskutsav-cpu/SMFVI` (`v1.0.0-nmi-submission`)  
**Status:** Author sign-off required prior to portal upload. Replace all bracketed placeholders (`[...]`) before submission.

---

## 1. Authorship, Affiliations & Correspondence (Human Verification Required)

- [ ] **Author list and order confirmed:**  
  1. Utsav Sunil Kumar `[Affiliation, City, Country; ORCID: 0000-0000-0000-0000]`  
  *(Add any co-authors, affiliations, and ORCIDs if applicable.)*
- [ ] **Corresponding author & institutional email:** `[Name, institutional email — do not submit a Git noreply address]`.
- [ ] **Author contributions (CRediT / Nature Portfolio format):**  
  `[e.g., U.S.K. conceived the three-tier identifiability framework, designed and verified all formal proofs, benchmark protocols, and post-audit diagnostics, audited all code and quantitative outputs, and wrote and approved the final manuscript.]`
- [ ] **All listed authors have read, verified, and approved the final manuscript, figures, Extended Data, and code release.**

---

## 2. Ethics, Data Reuse & Privacy Compliance

- [ ] **Secondary reuse of public de-identified datasets only:** No new human participants, animal experiments, biospecimens, or clinical interventions were collected for this study.
- [ ] **Local institutional review / secondary-use compliance confirmed** for all public human cohorts reanalyzed:
  - Spatial CITE-seq / DBiT-seq / Spatial-Mux-seq (`GSE263333` and published companion matrices; Refs. 1–3)
  - Public cancer spatial transcriptomics platform benchmark (Visium, CytAssist, Visium HD, Xenium, Xenium MT, Xenium 5K; Zenodo DOIs `10.5281/zenodo.17999961`, `10.5281/zenodo.17986017`, `10.5281/zenodo.18000256`; Ref. 14)
  - Osteosarcoma spatial transcriptomics (`GSE293065`; Ref. 15)
  - Osteosarcoma bulk clinical validation cohorts (`TARGET-OS` via NCI GDC; `GSE21257` via NCBI GEO; Ref. 16)
- [ ] **No restricted individual-level clinical data or identifiable metadata** are redistributed in the Git repository, Zenodo deposit, or submission package.
- [ ] **Sex/gender and demographic reporting:** Confirmed that primary analyses operate on spatial molecular coordinates and pre-locked univariate/binary endpoints across existing public cohorts; any missing sex/age annotations in source metadata are transparently noted in the Reporting Summary.

---

## 3. Funding & Competing Interests

- [ ] **Funding statement:** `[Insert grant numbers, fellowship support, or explicitly declare: "The author(s) received no specific external funding for this work."]`
- [ ] **Competing interests:** `[Insert disclosures or explicitly declare: "The author(s) declare no competing interests."]`
- [ ] **Prior dissemination / exclusivity:** Confirmed that this manuscript is not under consideration elsewhere and has not been published in archival computer-science conference proceedings (see `BIORXIV_AND_ZENODO_CHECKLIST.md`).

---

## 4. Nature Portfolio–Compliant AI Assistance Disclosure

In accordance with Springer Nature's editorial policy on AI-assisted research and writing (*Guidance for Researchers on Use of AI in Publishing*):

> **LLM / Coding-Agent Assistance Statement (for Methods & Submission Portal):**  
> Automated coding and writing assistants (OpenAI Codex during the `v1.0.0-rc1` release preparation and Gemini-based Antigravity during the `v1.0.0-nmi-submission` elevation) assisted with software refactoring (`smfvi_audit` API, packaging, and test suites), Lean 4.15 proof drafting, post-audit diagnostic instrumentation, vector plotting scripts, LaTeX typesetting, and prose editing. **No AI system is listed as an author.** All scientific claims, mathematical theorems, Lean 4.15 axiom checks, statistical estimates, negative results, post-audit diagnostic traces, bibliography citations, and rendered figures were generated deterministically from committed source code and data arrays and must be independently inspected and verified by the human author(s) prior to submission. The human author(s) take full scientific and ethical responsibility for the entire work.

### Human Pre-Submission Audit Sign-Off
- [ ] Verified all 52 Lean 4.15 declarations (`22 + 21 + 9`) compile with `-DwarningAsError=true` and depend only on standard Lean axioms (`propext`, `Quot.sound`, `Classical.choice`).
- [ ] Verified every locked M1–M6 / M4a / M4b / M5b statistic and every negative/boundary finding matches `results/release_evidence.json` and `results/release_audit.json`.
- [ ] Verified every post-audit diagnostic result (`results/post_audit/`) is explicitly separated from locked pre-audit baselines and never re-tuned against `TARGET-OS` or `GSE21257`.
- [ ] Verified every citation DOI, author list, journal title, volume, page range, and publication year in `references_nmi.bib`.
- [ ] Visually inspected every page of `SMFVI-GF-NMI-Article.pdf`, `SMFVI-GF-NMI-ExtendedData.pdf`, and all six Main Figures (`Fig1_NMI.pdf`–`Fig6_NMI.pdf`).
