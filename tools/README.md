# tools/ — one-off generators (provenance only)

These scripts were written on Windows to produce the report, dashboard and benchmark artifacts
that are already committed in this repository. They contain **hard-coded Windows paths**
(`C:\Users\...`, `D:\...`) and are not needed to run the app. Edit the paths before re-running.

| Script | Produces |
|---|---|
| `build_master_html.py` | `index.html` (standalone console) |
| `generate_latex_report.py` | `report/ClearParty_Technical_Report.tex` |
| `run_mossformer_25_tests.py` | 25-test MossFormer benchmark (`speech_enhancement/results/25_tests_mossformer_enhancement/`) |
| `generate_mossformer_report.py` | Markdown report + HTML dashboard for that benchmark |
