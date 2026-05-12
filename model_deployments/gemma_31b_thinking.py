"""
gemma4_api.py

Modal web endpoint serving unsloth/gemma-4-31B-it on H100.

Deploy:
    modal deploy gemma4_api.py

Call:
    curl -X POST https://<your-modal-url>/generate \
      -H "Content-Type: application/json" \
      -d '{
        "messages": [
          {"role": "system", "content": "<|think|>\\nYou are a helpful assistant."},
          {"role": "user",   "content": "What is the capital of France?"}
        ]
      }'
"""

import modal

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

APP_NAME   = "gemma4-31b-api"
MODEL_NAME = "unsloth/gemma-4-31B-it"
GPU        = "H100"

# ---------------------------------------------------------------------------
# Image
# ---------------------------------------------------------------------------

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "unsloth",
        "unsloth_zoo",
        "fastapi",
        "uvicorn",
        "pydantic",
    )
)

app = modal.App(APP_NAME)

# ---------------------------------------------------------------------------
# Model class
# ---------------------------------------------------------------------------

@app.cls(
    image=image,
    gpu=GPU,
    timeout=600,
    min_containers=1,
    scaledown_window=3600,
)
class Gemma4:

    @modal.enter()
    def load_model(self):
        from unsloth import FastModel

        print(f"Loading {MODEL_NAME} ...")
        self.model, self.tokenizer = FastModel.from_pretrained(
            model_name=MODEL_NAME,
            max_seq_length=32768,
            load_in_4bit=True,
            load_in_8bit=False,
        )

        # Gemma4Processor wraps an inner tokenizer for text operations.
        # Resolve it once here so generate() and decode() don't have to guess.
        inner = getattr(self.tokenizer, "tokenizer", self.tokenizer)
        self.eos_token_id = inner.convert_tokens_to_ids("<turn|>")
        self.inner_tokenizer = inner
        print("Model ready")

    def _build_prompt(self, messages: list) -> str:
        """
        Manually build the Gemma 4 prompt string from a list of
        {"role": ..., "content": ...} dicts.

        Gemma 4 format:
            <bos><|turn>system\n<system content><turn|>\n
                 <|turn>user\n<user content><turn|>\n
                 <|turn>model\n          <- generation starts here

        The <|think|> token at the start of the system content enables
        thinking mode — callers are responsible for including it.
        EOS for each turn is <turn|>.
        """
        parts = ["<bos>"]
        for msg in messages:
            role    = msg["role"]
            content = msg["content"]
            parts.append(f"<|turn>{role}\n{content}<turn|>\n")
        parts.append("<|turn>model\n")
        return "".join(parts)

    @modal.method()
    def generate(
        self,
        messages: list,
        max_new_tokens: int = 4096,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 64,
    ) -> str:
        prompt = self._build_prompt(messages)

        # Gemma4Processor expects text as a list of strings
        raw_inputs = self.tokenizer(
            text=[prompt],
            return_tensors="pt",
            add_special_tokens=False,   # <bos> already in the string
        )

        # Processor may include vision keys (pixel_values etc.) that
        # model.generate does not accept — keep only what it needs.
        inputs = {
            k: v.to("cuda")
            for k, v in raw_inputs.items()
            if k in ("input_ids", "attention_mask")
        }

        input_len = inputs["input_ids"].shape[1]

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            eos_token_id=self.eos_token_id,
        )

        new_tokens = outputs[0][input_len:]

        # skip_special_tokens=False preserves the thought block delimiters
        # (<|channel>thought ... <channel|>) so call_llm can log and strip them.
        return self.inner_tokenizer.decode(new_tokens, skip_special_tokens=False)


# ---------------------------------------------------------------------------
# FastAPI web endpoint
# ---------------------------------------------------------------------------

from pydantic import BaseModel
from typing import Any

class GenerateRequest(BaseModel):
    messages: list[dict[str, Any]]
    max_new_tokens: int = 4096
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 64

class GenerateResponse(BaseModel):
    response: str
    model: str = MODEL_NAME

@app.function(image=image)
@modal.concurrent(max_inputs=10)
@modal.fastapi_endpoint(method="POST", label="gemma4-generate")
def generate_endpoint(request: GenerateRequest) -> GenerateResponse:
    model = Gemma4()
    text = model.generate.remote(
        messages=request.messages,
        max_new_tokens=request.max_new_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
    )
    return GenerateResponse(response=text)


# ---------------------------------------------------------------------------
# Local test
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main():
    # system content starts with <|think|> to enable thinking mode
    messages = [
        {"role": "system", "content": "<|think|>\nYou are a helpful assistant."},
        {"role": "user",   "content": "What is the capital of France?"},
    ]

    print("Calling Gemma-4 31B with thinking enabled ...\n")
    model = Gemma4()
    response = model.generate.remote(messages=messages)
    print("Raw response (thought block + answer):\n")
    print(response)