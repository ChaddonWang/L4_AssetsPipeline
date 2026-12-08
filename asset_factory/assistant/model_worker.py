"""Isolated local inference subprocess. Input and output travel over private pipes."""

import json
import os
from pathlib import Path
import sys


def main():
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1",
        TOKENIZERS_PARALLELISM="false",
    )
    job = json.loads(sys.stdin.buffer.read())
    path = Path(job["model"]).expanduser().resolve(strict=True)
    messages = job["messages"]
    if path.is_file() and path.suffix.lower() == ".gguf":
        from llama_cpp import Llama

        model = Llama(model_path=str(path), n_ctx=8192, verbose=False)
        reply = model.create_chat_completion(
            messages=messages, max_tokens=job["tokens"], temperature=0.1
        )
        text = reply["choices"][0]["message"]["content"]
    else:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM

        tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        model = AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype="auto",
            use_safetensors=True,
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(
            device
        )
        with torch.inference_mode():
            ids = model.generate(
                **encoded, max_new_tokens=job["tokens"], do_sample=False
            )
        text = tokenizer.decode(
            ids[0, encoded.input_ids.shape[1] :], skip_special_tokens=True
        )
    sys.stdout.buffer.write(json.dumps({"text": text}, ensure_ascii=False).encode("utf-8") + b"\n")


if __name__ == "__main__":
    main()
