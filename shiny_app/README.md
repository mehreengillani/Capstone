# Citation in AI Search: interactive results app

A Shiny for Python app that shows every result of the DATA 698 capstone
(Mehreen Ali Gillani

Supervised by Professor George Hagstrom). It reads small
aggregated tables built from the capstone notebooks and, on the Code tab, reads
files live from the GitHub repository.

## What is inside

| Tab | What it shows |
|---|---|
| Overview | Question, headline results, pipeline figure |
| Data and design | Prompts, engines, compositions, call counts |
| Test 1 | Stability of retrieval and citation (Jaccard, RBO), by topic and question |
| Test 2 | What gets ranked first, IIA, transitivity, item scores |
| Test 3 | Page features, edit effects, page by page, six-page rankings, composition check |
| Methods | Statistical methods, limits, glossary |
| Code | Repository map, live file viewer, how to reproduce |

## Run it

```bash
pip install -r requirements.txt
shiny run app.py
```

Then open http://127.0.0.1:8000. The folder `data/` already holds the compact
tables (about 0.3 MB), so no API keys and no raw data are needed.

## Rebuild the data tables

The tables are built from the capstone notebooks. This needs the restricted data
bundle (see DATA.md in the repository), unzipped into the repository root:

```bash
python shiny_app/build_app_data.py     # writes shiny_app/data/*.parquet
```

Only aggregated results are exported. Raw page text, URLs and API responses
are never written to the app.

## Deploy

The app is a normal Shiny for Python app (`app.py`, `www/`, `data/`,
`requirements.txt`), so it runs on shinyapps.io (`rsconnect deploy shiny .`),
Posit Connect Cloud, or a Hugging Face Space (Docker or Shiny template).

## Cite

Gillani, M. A. (2026). Measuring What Drives Citation in AI Search Engines.
DATA 698 Capstone, supervised by Prof. George Hagstrom.
https://github.com/mehreengillani/Capstone

Please do not republish the data bundle without asking the author.
