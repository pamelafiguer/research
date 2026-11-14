# Design decisions — c17-2026

Editorial requirements for *Engineering Applications of Artificial Intelligence*
(EAAI, Elsevier, ISSN 0952-1976) that constrain this paper's manuscript and
build. Source of truth: the offline Guide-for-Authors bank under
`templates/journals/engineering-applications-of-artificial-intelligence/guide/`
(retrieved 2026-10-10, provenance in that folder's `SOURCES.md`). No online
research was done; nothing under `templates/` was modified.

Paths below are relative to that journal folder: `sections/…` is the journal's
own guide, `../../_shared/elsevier/…` is the shared Elsevier text the journal
links to (written here as `_shared/elsevier/…` for brevity).

**Status: setup stage.** `paper/main.qmd` is a skeleton with no results. This
file lists requirements and gaps; it does not certify the manuscript as
compliant.

---

## 1. Fit and article type

- Article type: **Original Research article** (detailed exposition of
  new high-quality research or applications of AI in engineering)
  — `sections/03-article-types.md`.
- Scope test: the paper must report a **novel AI aspect applied to a real-world
  engineering application**, and be **validated on public data sets for easy
  replicability** — `sections/01-aims-and-scope.md`. For c17-2026 that means the
  AI contribution (thermal-anomaly decomposition + GBM/LSTM/TFT comparison) and
  the engineering application (subseasonal temperature forecasting in the
  Central Andes) are both stated explicitly, and the station series is made
  available (see §7 Data Option C).
- The four desk-reject gates in §2 are applied by the editor before review;
  the metaphor-metaheuristic gate is not applicable to this method family, but
  the other three bind this paper.

## 2. Desk-reject gates (hard)

Papers failing any of these four are desk-rejected without review
— `sections/02-desk-reject-gates.md`, repeated in
`sections/52-submission-checklist.md`:

1. New metaphor-based metaheuristics are very rarely accepted (n/a here).
2. The abstract must state **which part is the AI contribution and which is
   the engineering application** — two distinguishable statements, not one
   blended sentence.
3. **Undefined acronyms in the title and in the abstract are forbidden.**
4. The manuscript must be in **single-column format**.

Concrete consequence for the current title: it contains the acronym **LSTM**.
Under gate 3 that must either be spelled out ("long short-term memory") or
removed from the title. The same holds for every acronym in the abstract at
first mention (also required by `_shared/elsevier/abstract.md`).

Note the apparent inconsistency in the bank: `_shared/elsevier/file-format.md`
says double-column is permitted for LaTeX submissions, while the desk-reject
gate and the submission checklist require single column. The build uses the
single-column `cas-sc` class, which satisfies the stricter reading.

## 3. Title, abstract, keywords

- **Title**: concise and informative; avoid abbreviations and formulae where
  possible unless established and widely understood (e.g. DNA)
  — `_shared/elsevier/title-page.md`. Plus the acronym gate above.
- **Abstract**: **maximum 250 words**; state purpose, outline procedures,
  include main findings and their **statistical significance where applicable**,
  and principal conclusions; must stand alone; avoid references; define any
  non-standard abbreviation at first mention — `_shared/elsevier/abstract.md`.
  EAAI adds the AI-contribution/engineering-application split (§2).
- **Keywords**: **1 to 6**, in English; avoid multi-word keywords built with
  "and"/"of"; abbreviations only if firmly established in the field
  — `sections/28-keywords.md`. The skeleton currently has 6 keywords, several
  multi-word: check against this advice before submission.

## 4. Highlights and graphical abstract

Both are **encouraged, not required** — `_shared/elsevier/highlights.md`,
`_shared/elsevier/graphical-abstract.md`.

- **Highlights**: 3 to 5 bullet points, **each a maximum of 85 characters
  including spaces**; submitted as a separate editable file whose name contains
  "highlights".
- **Graphical abstract**: separate file; **531 x 1328 pixels (h x w)** or
  proportionally more, readable at **5 x 13 cm**; TIFF, EPS, PDF or MS Office;
  third-party material needs permission; GenAI use in producing it follows
  Elsevier's GenAI policy.
  The portrait orientation matters: 531 px wide and 1328 px tall. `type.yaml`'s
  `notes:` writes "531x1328" without the axis order — read it as height x
  width, per the section.

Repo plumbing already present: `scripts/paper_build.py` reads
`journal.highlights` from `main.qmd`, warns on bullets over 85 characters, and
writes `highlights.txt` into the LaTeX submission zip. Neither highlights nor a
graphical abstract exist yet.

## 5. Figures, tables, units, codes, structure

- **Figures**: supplied as separate files alongside the manuscript, cited in the
  text, numbered in order of appearance, logical file names (Figure_1, …); text
  graphics may be embedded — `_shared/elsevier/figures-images-and-other-artwork.md`.
- **Tables**: editable text, never images; cited in the text; numbered
  consecutively; captions supplied; notes below the table body; **no vertical
  rules or cell shading**; use sparingly — `_shared/elsevier/tables.md`.
- **Units**: SI required; any other unit must be given with its SI equivalent —
  `sections/31-units-classifications-codes-and-nomenclature.md`.
- **Inspec codes**: **up to 6** standard Inspec classification codes
  — same section. Not yet chosen.
- **Section structure**: numbered sections, subsections 1.1 then 1.1.1, 1.2…;
  cross-reference by number, never "the text"; abstract is not numbered
  — `sections/45-article-structure.md`. Appendices use A, B with Eq. (A.1),
  Table A.1, Fig. A.1 — `sections/50-conclusion.md`.

## 6. References

- In-text citations are **author–year**: one author = name + year (no initials
  unless ambiguous); two authors = both names + year; three or more = first
  author + "et al." + year; direct or parenthetical; groups may be listed
  alphabetically then chronologically or vice versa
  — `sections/51-references/style.md`. Examples there: "(Allan, 2020a, 2020b;
  Allan and Jones, 2019)", "Kramer et al. (2023) have recently shown".
- Reference list **alphabetical, then chronological**; same author(s) same year
  disambiguated with a, b, c; journal names abbreviated per **LTWA**
  — same file.
- At submission, `sections/51-references/format.md` states the journal **does
  not set strict formatting requirements**: any consistent style is accepted as
  long as author names, titles, year, volume/article number/pages are present;
  the house style is applied at proof. This is looser than the author–year rule
  above — treat author–year as the target and the flexibility as a safety net,
  not as permission to mix styles.
- Datasets and software are cited as references with their DOI
  — `sections/51-references/examples.md` (dataset and software examples), plus
  `_shared/elsevier/references-web-and-data.md` and
  `_shared/elsevier/references-software-and-preprints.md`.
- Build note: the extension renders citations with natbib + `cas-model2-names`
  (author–year). `paper_build.py` mirrors the in-text policy from
  `journal.natbib-options` (e.g. `cas-model2-names-etal` gives "et al." from the
  first citation; with no option set, the first citation lists all authors).
  That is an editorial choice to make in `main.qmd`, not yet made.

## 7. Mandatory declarations

- **CRediT author statement** — required of the corresponding author, using the
  14 roles: Conceptualization; Data curation; Formal analysis; Funding
  acquisition; Investigation; Methodology; Project administration; Resources;
  Software; Supervision; Validation; Visualization; Writing – original draft;
  Writing – review and editing; not every role applies to every author
  — `sections/50-conclusion.md`.
- **Declaration of competing interests** — all authors must disclose financial
  and personal relationships; the Elsevier declarations tool should always be
  completed; authors with nothing to declare select "I have nothing to declare";
  the resulting .doc/.docx is uploaded at submission
  — `_shared/elsevier/declaration-of-competing-interests.md`.
- **Data statement** — required at submission, stating availability of any data;
  it is published with the article; if data cannot be shared, state why
  — `_shared/elsevier/data-statement.md`.
- **Research data policy — Option C for this journal**: you are **required** to
  deposit the research data in a relevant repository, **cite and link the
  dataset in the article**, and, if that is impossible, state why
  — `_shared/elsevier/research-data.md`. This is stricter than a generic
  "encouraged to share": a DOI and a citation in the reference list are part of
  the submission, which is why the dataset DOI is on the pending list.
- **Declaration of generative AI use** — must be declared at submission if any
  AI tool was used in preparing the manuscript; placed in a **new section before
  the references**, titled *Declaration of generative AI and AI-assisted
  technologies in the manuscript preparation process*, with the prescribed
  statement naming the tool and the reason; basic grammar/spelling/reference
  tools are exempt; if there is nothing to disclose, **no statement is needed**
  — `_shared/elsevier/declaration-of-generative-ai-use.md`. AI tools may never
  be listed as authors.
- **Funding** — declared on the title page (see §8); the manifest carries the
  exact funder text (SENATI, Project C17-2026).
- **Acknowledgements** — only on the title page, never in the manuscript
  — `sections/26-double-anonymized-peer-review.md`.

## 8. Double-anonymized review

- The journal uses **double anonymized** review; the **title page and the
  anonymized manuscript are separate files**
  — `sections/26-double-anonymized-peer-review.md`.
- The **title page** carries the article title, author names, affiliations
  (lower-case superscript letters, full postal address and country),
  corresponding author with **full postal address and email**, and in addition:
  **acknowledgements**, **declaration of competing interests** (when no separate
  file), and the corresponding author's full address — `sections/26-double-anonymized-peer-review.md`
  plus `_shared/elsevier/title-page.md`.
- The **anonymized manuscript** contains the main body **including references
  and tables**, and **no author names, affiliations or acknowledgements**;
  the same applies to supplementary material — `sections/26-double-anonymized-peer-review.md`.
- Repo mechanics: `journal.formatting: doubleblind` makes `cas-sc.cls` hide
  authors, affiliations and CRediT in the PDF and `cas-docx.lua` do the same in
  the DOCX; `paper_build.py` renders `build/<slug>-title-page.docx/.pdf` from
  the same front matter, with acknowledgements, funding and competing interests
  taken from a top-level `title-page:` block.
- **Current defects in the skeleton** (reported, not fixed here):
  - authors use plain-string `affiliation:` values while the title-page builder
    expects an `affiliations:` list with ids and per-author `ref`s — the
    generated title page would not be usable;
  - there is no `title-page:` block, so funding and competing interests are
    missing from the title page (`scripts/paper_title_page.py` fails on both);
  - the manuscript body still has an **Acknowledgements** section, which must
    live only on the title page;
  - the CRediT comment lists author names in the body (hidden in the rendered
    blind PDF/DOCX, but it is identifying text in the source — and the roles are
    still to be confirmed with the authors).

## 9. Size limits

- **Maximum 50 pages**, manuscript file **under 100 MB**; exceeding either is a
  desk-reject trigger — `sections/03-article-types.md`. Page count is unknown
  until the skeleton has content; both must be measured on the built PDF, not
  assumed.

## 10. Build targets vs `type.yaml` and the extension

Checked because the paper must produce PDF, DOCX and a LaTeX zip:

- `type.yaml` declares `format: latex`, `extension`/`quarto_extension:
  quarto-journals/elsevier-cas`, `quarto_format: elsevier-cas-pdf`,
  `formatting: doubleblind`, `cite_style: authoryear`, plus the banked guide.
- The untouched extension contributes **`elsevier-cas-pdf`** (`cas-sc`,
  single column, natbib, `cas-model2-names`, `keep-tex`) and
  **`elsevier-cas-docx`** (`reference.docx`, `elsevier-harvard.csl`,
  `cas-docx.lua`). All three repo targets are therefore covered;
  `paper_build.py` auto-detects the docx format from the extension's
  `_extension.yml` and packages `.tex` + `.bib` + `.bbl` (+ `highlights.txt`)
  into `<slug>-latex.zip`.
- **Gap found, not fixed:** `type.yaml` has **no `quarto_docx_format:
  elsevier-cas-docx`**, which every other Elsevier CAS journal in
  `templates/journals/` sets. Consequence: `paper_new.py` / `paper_journal.py`
  would write `docx: default` in a regenerated format block. c17-2026's
  `main.qmd` already names `elsevier-cas-docx: {}` explicitly and
  `paper_build.py` resolves the docx target from the extension, so the build is
  unaffected today — but re-running `paper_journal.py` would silently downgrade
  the DOCX to pandoc's default. Worth adding to `type.yaml` later, deliberately,
  not as part of this stage.
- Two cosmetic notes: `extension` and `quarto_extension` are duplicated with the
  same value (harmless, code prefers `extension`); the `notes:` line "IFAC
  journal" is consistent with `sections/01-aims-and-scope.md` ("A journal of
  IFAC").
- Parity thresholds exist in `type.yaml` (`parity.docx`, `parity.latex_zip`) but
  there is nothing to measure yet.

## 11. Pending for submission

Because the manuscript is a skeleton with no results, the following do not exist
and cannot be certified:

- **Abstract text** (currently a "Pending" placeholder): <= 250 words with the
  AI contribution and engineering application stated separately.
- **Highlights**: none (`journal.highlights` absent); 3–5 bullets, <= 85
  characters each.
- **Graphical abstract**: none; 531 x 1328 px (h x w), readable at 5 x 13 cm.
- **Dataset DOI / repository** for the Option C deposit, plus its citation in
  the reference list and the Data statement text.
- **CRediT roles**: draft exists only as a comment; roles must be confirmed with
  all three authors.
- **Generative-AI declaration**: decide whether a statement is needed and, if
  so, write it before the references.
- **Title-page file data**: `affiliations:` list with ids, full postal
  addresses, and the `title-page:` block (acknowledgements, funding,
  competing interests); corresponding author e-mail already present.
- **Inspec codes** (up to 6), **keywords** review against `sections/28`, and a
  reference list (currently only `references.bib` scaffolding).
- **Title acronym fix** (LSTM) and a page/size measurement once content exists.

## 12. Differences from a generic Elsevier CAS template

- **Single column is a submission gate**, not a layout preference; the generic
  CAS bundle also offers `cas-dc`, which would be desk-rejected here
  — `sections/02-desk-reject-gates.md`.
- **Double anonymized with a separate title page file**, whereas the generic
  CAS setup has no blinding and one manuscript file
  — `sections/26-double-anonymized-peer-review.md`.
- **Author–year citations** wired through natbib/`cas-model2-names` and an
  author–year CSL, instead of a numbered reference scheme
  — `type.yaml` + `sections/51-references/style.md`.
- **Journal-specific desk-reject gates** (AI-vs-application split in the
  abstract, no undefined acronyms in title/abstract, 50-page / 100 MB caps)
  that a generic Elsevier template neither states nor enforces
  — `sections/02`, `sections/03`.
- **Data Option C** (deposit + cite/link, mandatory) rather than a generic
  data-sharing encouragement — `_shared/elsevier/research-data.md`.
- **Acknowledgements belong on the title page only**; a generic manuscript
  template would keep them in the article — `sections/26`.
- Highlights and graphical abstract are encouraged, with the usual Elsevier
  numbers (3–5 x 85 characters; 531 x 1328 px), not additional hard gates.
