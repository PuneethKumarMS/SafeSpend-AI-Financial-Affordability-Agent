# Buy or Wait Run Guide

The project uses Python 3.10+ and the standard library only. No `pip install` step is required.

## Offline Run

From the repository root, run the deterministic engine:

```powershell
$env:BUY_WAIT_OFFLINE="1"
python code/main.py
```

This writes the validated predictions to root-level `output.csv`. The offline path is the recommended submission path when no provider access is available.

## Running with a live LLM

Set these environment variables in the local, gitignored `.env` file or in the process environment:

```dotenv
BUY_WAIT_LLM_PROVIDER=openai
BUY_WAIT_LLM_BASE_URL=https://api.openai.com/v1
BUY_WAIT_LLM_MODEL=gpt-4o-mini
BUY_WAIT_LLM_API_KEY=your_provider_key
BUY_WAIT_OFFLINE=0
```

Then run:

```powershell
python code/main.py
```

Live mode is fully wired through `code/llm.py` and `code/main.py`, not a stub. It uses the configured model for request interpretation, relevant message-fact extraction, image-amount extraction for the 16 blank-amount events when linked image evidence exists, and grounded decision explanations. Deterministic financial reconstruction, planning, validation, and output fields remain authoritative.

Never commit or paste a real API key into source control or chat. The evaluator may provide its own environment variables; no local `.env` file is included in `code.zip`.

## Calibration

Run the sample-only calibration from the repository root:

```powershell
python code/evaluation/main.py
```
