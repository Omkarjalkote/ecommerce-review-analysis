# E-Commerce Review Tagging & Feedback Analysis

A configurable, rule-based NLP pipeline for multi-label analysis of electronics and mobile-product review text. It extracts feedback categories from noisy reviews, handles negation and exports structured results and visualizations for benchmarking and product analysis.

## Workflow
Review input → preprocessing → phrase/regex tagging and negation handling → CSV/JSON output → evaluation and charts.

## Quick start
Create and activate a Python virtual environment, then:
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python ecommerce_review_nlp_pipeline.py
python evaluate_model.py
python interactive_demo.py
```
The original pinned dependencies are preserved; their availability and compatibility have not been tested here. The tagger can fall back to a blank English spaCy pipeline when the language model is unavailable, with potentially different behavior.

## Included
- `src/`: preprocessing, tagging, evaluation, visualization, scraping and sample-data generator.
- `config/`: configurable tag taxonomy and rules.
- `data/`: generated 1,000-review sample and 100-example benchmark.
- `reports/`: supplied CSV/JSON outputs, evaluation report and figures.
- `ecommerce_review_nlp_pipeline.ipynb`: notebook demonstration.
- `scripts/`: documentation and notebook generation helpers.

## Supplied benchmark results
The archived `reports/evaluation_results.json` reports these results on the 100-sample benchmark:

| Metric | Reported result |
| --- | ---: |
| Micro precision | 97.95% |
| Micro recall | 100% |
| Micro F1 | 98.96% |
| Exact match | 96% |

These are historical results on the project's generated/curated benchmark, not independent or production validation. The run was not reproduced during packaging.

## Example visualization
![Tag frequency bar chart](charts/tag_frequency_bar_chart.png)

Use only reviews you have permission to collect or analyze. The included scraper is optional; the default demonstration uses the supplied generated sample.
