# Model Radar

Automated AI Model Discovery System - v0.1.0

A lightweight, modular Python system that automatically identifies new AI models worth paying attention to.

## Features

- **Discover** new and trending models from HuggingFace Hub
- **Filter** using configurable hard filters (size, license, task type)
- **Score** with soft heuristics (trending, architecture, lab reputation)
- **Enrich** high-signal models using LLM for structured assessments
- **Rank** and categorize into benchmark / watch / ignore
- **Output** daily JSON artifacts and human-readable console summaries

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set your OpenRouter API key
export OPENROUTER_API_KEY=your_key_here

# Run the pipeline
python main.py
```

## Usage

```bash
# Run with default config
python main.py

# Use alternate config file
python main.py --config custom_config.yaml

# Use mock LLM (no API calls, for testing)
python main.py --mock

# Skip LLM enrichment entirely
python main.py --dry-run

# Verbose logging
python main.py -v

# Override output directory
python main.py --output-dir ./custom_output
```

## Configuration

All settings are in `config.yaml`. Key sections:

### Sources

```yaml
sources:
  huggingface:
    enabled: true
    lookback_days: 7
    max_models_per_fetch: 100
    task_types:
      - text-generation
      - conversational
```

### Heuristics

```yaml
heuristics:
  hard_filters:
    min_downloads: 100
    max_parameters_b: 200
    blocked_keywords:
      - gguf
      - gptq
  
  scoring:
    trusted_labs:
      - meta-llama
      - mistralai
```

### LLM Enrichment

```yaml
enrichment:
  enabled: true
  llm:
    provider: openrouter
    model: anthropic/claude-3-haiku
  max_models_to_enrich: 20
```

### Ranking

```yaml
ranking:
  thresholds:
    benchmark: 0.75  # >= this → benchmark
    watch: 0.50      # >= this → watch
```

## Project Structure

```
model_radar/
├── config.yaml          # Configuration
├── main.py              # Pipeline entry point
├── schemas.py           # Pydantic data models
├── sources/
│   ├── huggingface.py   # HuggingFace fetcher
│   └── github.py        # GitHub fetcher (stubbed)
├── heuristics/
│   ├── filters.py       # Hard filters
│   └── scoring.py       # Soft scoring
├── enrichment/
│   └── llm.py           # LLM enrichment
├── ranking/
│   └── rank.py          # Final ranking
└── outputs/
    ├── json_out.py      # JSON output
    └── console.py       # Console output
```

## Pipeline Flow

```
┌─────────────────┐
│  Source Fetch   │  HuggingFace API → RawModelData
└────────┬────────┘
         │
┌────────▼────────┐
│  Hard Filters   │  Drop models that don't meet criteria
└────────┬────────┘
         │
┌────────▼────────┐
│  Soft Scoring   │  Score on multiple factors → FilteredModel
└────────┬────────┘
         │
┌────────▼────────┐
│ LLM Enrichment  │  Top N models get LLM assessment → EnrichedModel
└────────┬────────┘
         │
┌────────▼────────┐
│    Ranking      │  Combine scores → RankedModel + Category
└────────┬────────┘
         │
┌────────▼────────┐
│    Outputs      │  JSON file + Console summary
└─────────────────┘
```

## Output

### JSON Output

Daily JSON files in `./output/model_radar_YYYY-MM-DD.json`:

```json
{
  "metadata": {
    "generated_at": "2024-01-15T10:30:00",
    "pipeline_version": "0.1.0"
  },
  "stats": {
    "models_fetched": 150,
    "models_after_filter": 45,
    "models_enriched": 20,
    "categories": {
      "benchmark": 5,
      "watch": 15,
      "ignore": 25
    }
  },
  "models": {
    "benchmark": [...],
    "watch": [...],
    "ignore": [...]
  }
}
```

### Console Output

Rich-formatted summary showing:
- Pipeline statistics
- Benchmark models with scores and LLM summaries
- Watch list models

## Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `OPENROUTER_API_KEY` | OpenRouter API key for LLM calls | Yes (unless --mock) |
| `GITHUB_TOKEN` | GitHub token for higher rate limits | No |

## Development

### Running with Mock LLM

For development without API costs:

```bash
python main.py --mock
```

### Dry Run Mode

Skip LLM enrichment entirely:

```bash
python main.py --dry-run
```

### Adding a New Source

1. Create `sources/new_source.py` with a fetcher class
2. Implement `fetch_models() -> list[RawModelData]`
3. Add config section in `config.yaml`
4. Register in `main.py`

## Roadmap (v1)

- [ ] GitHub source implementation
- [ ] arXiv paper correlation
- [ ] Historical trend tracking
- [ ] Slack/Discord notifications
- [ ] Scheduled runs via cron

## License

MIT
