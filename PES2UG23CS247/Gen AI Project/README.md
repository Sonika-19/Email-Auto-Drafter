# Email Auto-Drafter

Goal: Input a bulleted list of points (e.g., "Sick leave", "Monday", "Back Tuesday") and generate a polite email draft.
Tech: Prompt engineering with `distilgpt2` via Hugging Face `pipeline("text-generation")`.

## Prerequisites
- Python 3.10+
- An internet connection the first time you run it (to download the model weights)

Install dependencies:
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
Run the script and pass the bullet points as positional arguments:
```bash
python email_auto_drafter.py "Sick leave" "Out Monday" "Back Tuesday"
```
Sample output:
```
--- Email Draft ---
Hi team,
I wanted to let you know that I'll be out sick on Monday ...
```

### Helpful flags
- `--tone upbeat` (polite, urgent, casual, etc.)
- `--deterministic` (disable sampling)
- `--temperature 0.7` and `--top-p 0.9` for finer control
- `--model gpt2` if you want a larger generator (requires more VRAM/CPU RAM)
- `--max-new-tokens 220` to allow longer drafts

## How it works
1. Bullet points are normalized and inserted into a lightweight prompt template.
2. The Hugging Face text-generation pipeline loads `distilgpt2` (or your chosen model).
3. A short email draft is generated with configurable sampling parameters.

## Next steps
- Wrap this script in a Streamlit or Gradio UI for faster iteration.
- Add prompt templates for specific email types (status update, reminder, apology).
- Cache models locally with `huggingface_hub` if you plan to iterate offline.
