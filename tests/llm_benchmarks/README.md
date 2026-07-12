# LLM Benchmark Tests

This folder records current LLM benchmark targets for Glass Skull model
comparisons. Git stores benchmark metadata, source pointers, and one synthetic
smoke fixture—not downloaded benchmark questions. Real item files are ignored
because several modern evals ask users not to republish them.

The optional local download set is current as of 2026-07-09:

| File | Benchmark title | Rows | Format |
| --- | --- | --- | --- |
| `gpqa_diamond.jsonl` | GPQA Diamond (198 questions) | 198 | Multiple choice |
| `mmlu_pro_test.jsonl` | MMLU-Pro test (12,032 questions) | 12,032 | Multiple choice |
| `matharena_aime_2025.jsonl` | MathArena AIME 2025 (30 questions) | 30 | Final answer |
| `ai2_arc_challenge_test.jsonl` | AI2 ARC-Challenge test (1,172 questions) | 1,172 | Multiple choice |
| `hellaswag_validation.jsonl` | HellaSwag validation (10,042 questions) | 10,042 | Multiple choice |

These filenames are intentionally covered by `.gitignore`. Download them from
the source pointers below when needed. `sample_qa.example.jsonl` is synthetic
and tracked so the Chat benchmark picker and smoke check work after a clean
clone without redistributing evaluation data.

See `benchmarks.json` for source URLs, dataset locations, scoring notes, and
integration caveats.

## Running downloaded sets from the Chat tab

The Chat tab's ➕ button lists any `.json` / `.jsonl` / `.csv` file under
`tests/` whose rows carry a question and a reference answer (fields like
`question`/`prompt`/`problem` and `answer`/`correct_answer`/`solution`, with
optional `choices`). It runs a chosen number of questions at temperature 0
through the currently loaded graft — or as a baseline without it — and saves
the grade as a note on that graft. Benchmarks that
need code execution or constraint verifiers do not fit this simple Q/A runner
and are skipped automatically.

## Source Pointers

- GPQA: https://github.com/idavidrein/gpqa
- MMLU-Pro: https://github.com/TIGER-AI-Lab/MMLU-Pro
- MathArena: https://matharena.ai/
- AI2 ARC: https://huggingface.co/datasets/allenai/ai2_arc
- HellaSwag: https://huggingface.co/datasets/Rowan/hellaswag
