# Earth911 LLM-Based Scraper

This script demonstrates how to extract structured recycling facility data from Earth911 using an open-source zero-shot classification model instead of OpenAI.

## Tools Used
- `transformers` (Hugging Face `facebook/bart-large-mnli` model)
- `requests`, `bs4` (for scraping - mocked in this script)
- `json` for structured output

## Output Format
Each facility is represented as a JSON object containing:
- `business_name`
- `last_update_date`
- `street_address`
- `materials_category`
- `materials_accepted`

## Prompting Strategy
We used Hugging Face's zero-shot classifier to match raw material text against predefined material subcategories. The top predictions with confidence > 0.3 are retained.

## How to Run
```bash
pip install transformers
python earth911_llm_scraper.py
```# -earth911-llm-scraper
