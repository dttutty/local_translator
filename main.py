from fastapi import FastAPI, Request, HTTPException
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch, time, uuid, re
from fastapi import FastAPI, Request, HTTPException
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, BitsAndBytesConfig
import torch, time, uuid, re

MODEL_NAME = "facebook/nllb-200-distilled-600M"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)  # INT8 CPU 量化
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32      # 不用 half/quant
).to("cpu").eval()

app = FastAPI()
CHINESE_CHAR = re.compile(r"[\u4e00-\u9fff]")

def get_lang_id(lang_code: str) -> int:
    return tokenizer.convert_tokens_to_ids(lang_code)   # just "eng_Latn" / "zho_Hans"


print(tokenizer.convert_tokens_to_ids("<2zho_Hans>"))   # 248059 ← 正确 id
print(tokenizer.convert_tokens_to_ids("▁<2zho_Hans>"))  # 3      ← <unk>

def build_usage(inputs_ids, output_ids, reasoning_len=0):
    prompt_tokens = inputs_ids.shape[1]
    completion_tokens = max(output_ids.shape[1] - 1, 0)  # exclude BOS
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens + reasoning_len,
        "prompt_tokens_details": {
            "text_tokens": prompt_tokens,
            "audio_tokens": 0,
            "image_tokens": 0,
            "cached_tokens": 0
        },
        "completion_tokens_details": {
            "reasoning_tokens": reasoning_len,
            "audio_tokens": 0,
            "accepted_prediction_tokens": completion_tokens,
            "rejected_prediction_tokens": 0
        }
    }


@app.post("/v1/chat/completions")
async def chat_completion(request: Request):
    data = await request.json()
    prompt = data.get("messages", [{}])[-1].get("content")
    if prompt is None:
        raise HTTPException(status_code=400, detail="Invalid message format")

    if CHINESE_CHAR.search(prompt):
        src, tgt = "zho_Hans", "eng_Latn"
    else:
        src, tgt = "eng_Latn", "zho_Hans"

    tokenizer.src_lang = src
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    bos_id = tokenizer.convert_tokens_to_ids(tgt)  # "eng_Latn" / "zho_Hans"

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            forced_bos_token_id=bos_id,
            max_new_tokens=256
        )

    translated = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    # optional reasoning text (dummy example)
    reasoning_txt = (
        "Detect source language, select target language, "
        "run NLLB‑200 translation, decode to plain text."
    )

    usage = build_usage(inputs.input_ids, output_ids, reasoning_len=len(reasoning_txt.split()))

    return {
        "id": str(uuid.uuid4()),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": data.get("model", "local-nllb-translator"),
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": translated,
                    "reasoning_content": reasoning_txt,
                    "refusal": None
                },
                "finish_reason": "stop"
            }
        ],
        "usage": usage,
        "system_fingerprint": "fp_nllb_local_v2"
    }


