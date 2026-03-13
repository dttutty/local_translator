# Translator

A lightweight local translation API built with FastAPI and Hugging Face NLLB-200.

## What this repo does

This project exposes an OpenAI-style chat completions endpoint and performs automatic Chinese-English translation:

- If input contains Chinese characters: translate Chinese -> English
- Otherwise: translate English -> Chinese

Current endpoint:

- `POST /v1/chat/completions`

## Tech stack

- Python
- FastAPI
- PyTorch
- transformers (`facebook/nllb-200-distilled-600M`)

## Project structure

- `main.py`: API server and translation logic
- `README.md`: project documentation

## Quick start

### 1. Create and activate virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install fastapi uvicorn torch transformers sentencepiece
```

### 3. Start the service

```powershell
uvicorn main:app --host 0.0.0.0 --port 8000
```

Service URL:

- `http://127.0.0.1:8000`

## API usage

### Request example

```powershell
curl -X POST "http://127.0.0.1:8000/v1/chat/completions" ^
  -H "Content-Type: application/json" ^
  -d "{\"model\":\"local-nllb-translator\",\"messages\":[{\"role\":\"user\",\"content\":\"你好，今天天气怎么样？\"}]}"
```

### Response shape (example)

```json
{
  "id": "...",
  "object": "chat.completion",
  "created": 1710000000,
  "model": "local-nllb-translator",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Hello, how is the weather today?",
        "reasoning_content": "Detect source language, select target language, run NLLB-200 translation, decode to plain text.",
        "refusal": null
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0
  },
  "system_fingerprint": "fp_nllb_local_v2"
}
```

## Notes

- First startup may take time because model files are downloaded.
- This repository is currently a prototype and keeps all logic in `main.py`.
- CPU inference is configured; performance depends on your hardware.

## Next improvements

- Add `requirements.txt`
- Remove duplicate imports and duplicate tokenizer initialization in `main.py`
- Add health check endpoint and basic tests
- Add Docker support
