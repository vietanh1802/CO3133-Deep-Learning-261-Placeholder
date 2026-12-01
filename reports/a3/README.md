# Assignment 3 report

This report uses the same university style and English research prose as A1/A2.
It covers problem/data, methodology, implementation results, an evidence appendix
and references. AI Usage is intentionally blank at the group's request.

## Compile

Use main.tex as the main document and pdfLaTeX as the Overleaf compiler.
Upload this directory's contents to the project root, preserving Images/,
Sections/, Tables/, hcmut.sty, preamble.tex and metadata.tex.
For a local TeX installation, run pdflatex main.tex twice from this directory.
The delivered PDF was also checked with the Tectonic TeX engine.

## Regenerate evidence

From the repository root, with Flickr8k extracted under data/flickr8k/:

~~~bash
uv run --locked python -m scripts.report.a3_report
~~~

This writes tables, numerical macros, figures and evidence_manifest.json.
It reads the saved extended metrics, training logs, compute records, probes,
gallery and CLIP evaluation. It checks resolved configuration and checkpoint
epoch consistency, and records SHA-256 digests of its evidence inputs.
It does not train models or replace stored measurements.

The extended fitting run records commit
a059c4bab308304320c00f8b8259ffac5d02bfd8; CLIP records
0ff483f547548821f14591fc147d700ceba26944.
The report states the limits of the single-modality controls, one seed,
historical test inspection, timing boundaries and unavailable historical weights.
The dataset-approval waiver is recorded from the group's clarification.

Experimental JSON files remain the source of truth. Edit prose in Sections/;
regenerate files under Tables/ rather than changing their measurements by hand.
