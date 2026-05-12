"""
gemma4_api.py

Modal web endpoint serving unsloth/gemma-4-31B-it on H100.

Deploy:
    modal deploy gemma4_api.py

Call:
    curl -X POST https://<your-modal-url>/generate \
      -H "Content-Type: application/json" \
      -d '{
        "messages": [{
          "role": "user",
          "content": [{"type": "text", "text": "Write a poem about sloths."}]
        }]
      }'

Or from Python:
    import requests
    resp = requests.post("https://<your-modal-url>/generate", json={"messages": [...]})
    print(resp.json()["response"])
"""

import modal

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

APP_NAME   = "gemma4-31b-api"
MODEL_NAME = "unsloth/gemma-4-31B-it"
GPU        = "H100"

# ---------------------------------------------------------------------------
# Image — unsloth nightly + flash-attn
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
# Model class — loaded once, reused across requests (keep_warm=1)
# ---------------------------------------------------------------------------

@app.cls(
    image=image,
    gpu=GPU,
    timeout=600,
    min_containers=1,          # always keep 1 container alive — zero cold starts
    scaledown_window=3600,     # stay alive for 1hr of inactivity
)
class Gemma4:

    @modal.enter()
    def load_model(self):
        from unsloth import FastModel
        from unsloth.chat_templates import get_chat_template

        print(f"Loading {MODEL_NAME} …")
        self.model, self.tokenizer = FastModel.from_pretrained(
            model_name=MODEL_NAME,
            max_seq_length=8192,
            load_in_4bit=True,       # fits comfortably on H100 80GB
            load_in_8bit=False,
        )

        self.tokenizer = get_chat_template(
            self.tokenizer,
            chat_template="gemma-4",
        )
        print("Model ready ✅")

    @modal.method()
    def generate(
        self,
        messages: list,
        max_new_tokens: int = 512,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 64,
    ) -> str:
        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            tokenize=True,
            return_dict=True,
        ).to("cuda")

        input_len = inputs["input_ids"].shape[1]

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )

        # Decode only the newly generated tokens (skip the prompt)
        new_tokens = outputs[0][input_len:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)


# ---------------------------------------------------------------------------
# FastAPI web endpoint
# ---------------------------------------------------------------------------

from pydantic import BaseModel
from typing import Any

class GenerateRequest(BaseModel):
    messages: list[dict[str, Any]]
    max_new_tokens: int = 512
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
# Local test entrypoint
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main():
    messages = [{
        "role": "user",
        "content": [{"type": "text", "text": "Write a poem about sloths."}]
    }]

    print("Calling Gemma-4 31B …\n")
    model = Gemma4()
    response = model.generate.remote(messages=messages)
    print("Response:\n")
    print(response)