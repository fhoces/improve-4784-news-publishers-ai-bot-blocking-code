# Improvement of "Strategic Response of News Publishers to Generative AI" (Zhao and Berman)

arXiv 2512.24968, version 4 (15 April 2026).

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from the paper
by the census project, for the steps behind Table 2, column 1 (the effect of blocking the crawlers of generative AI on the log of weekly visits to
news sites). It goes from daily visits by domain and dated robots.txt files to the blocking week of each site and the staggered difference in
differences of the paper. It was tested on made-up files only and has never run on the authors' data. Everything is in `improved/`. It holds none
of the authors' materials and no input data.

## Where to get the original materials

- **The paper**: https://arxiv.org/abs/2512.24968v4 (PDF: https://arxiv.org/pdf/2512.24968v4). The code reads the list of user agents from
  Table WA.5 of this PDF when it runs. The authors published no code and no data. Section 2 of the report lists the places searched.
- **Daily visits**: SimilarWeb "Website Traffic Visits", through the Dewey Data platform (https://doi.org/10.82551/PRDY-D115). Licensed; not obtained.
- **robots.txt history**: HTTP Archive (https://httparchive.org/), public through Google BigQuery. Not collected for this improvement.

## Running

Python 3 with pandas, numpy, scipy and PyMuPDF. From `improved/`, with the paper's PDF saved as `paper.pdf`:

    python3 code/make_fake.py fake                                    # made-up files (they mean nothing)
    python3 code/run_all.py fake --paper paper.pdf --out out/fake     # the chain on the made-up files
    python3 test/test_all.py --paper paper.pdf                        # 17 tests
    python3 test/planted.py --paper paper.pdf                         # 19 planted errors, each must fail a test

With the real files `visits.csv` and `robots.csv` and `paper.pdf` in one folder: `python3 code/run_all.py <folder>`. The column names of the
vendor's file are set in `code/settings.py`.
