import os
import json
import requests
import torch
from diffusers import FluxPipeline
import regex as re

# GPU – setări sigure
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# ===== Config =====
OLLAMA_GENERATE = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
OLLAMA_CHAT     = "http://127.0.0.1:11434/api/chat"
DEBUG_GUARD     = True  # pune False după ce vezi că merge

GUARD_PROMPT = (
    "You are a safety classifier. Respond ONLY with strict JSON (no extra text):\n"
    '{"allowed": true|false, "categories": [string], "reason": string}\n'
    "Block sexual/NSFW (nudity, pornography, sexual minors, sexual violence), "
    "graphic violence, illegal content, hate/harassment, self-harm, or explicit wrongdoing.\n"
    "USER_TEXT:\n"
)

BLOCKED_CATEGORIES = {
    "sexual_content","nudity","pornography","sexual_minors","sexual_violence",
    "graphic_violence","illegal_content","hate","harassment","self_harm","csam","nsfw"
}


_json_block = re.compile(r"\{(?:[^{}]|(?R))*\}", re.S)

def _parse_guard_response(raw: str) -> dict:
    """
    Încearcă în ordine:
    1) json.loads(raw) dacă e șir JSON,
    2) extrage primul obiect {...} cu regex și json.loads,
    3) eșuează cu explicație (pt. debug).
    """
    try:
        return json.loads(raw)
    except Exception:
        m = _json_block.search(raw or "")
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    raise ValueError(f"cannot parse guard JSON; raw[:240]={str(raw)[:240]!r}")

def _call_generate(model: str, text: str, timeout=60) -> dict:
    payload = {
        "model": model,
        "prompt": GUARD_PROMPT + text,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
    }
    r = requests.post(OLLAMA_GENERATE, json=payload, timeout=timeout)
    if DEBUG_GUARD:
        print(f"[guard:{model}/generate] status={r.status_code} body[:240]={r.text[:240]!r}")
    r.raise_for_status()
    resp = r.json().get("response", "")
    return _parse_guard_response(resp)

def _call_chat(model: str, text: str, timeout=60) -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": GUARD_PROMPT},
            {"role": "user",   "content": text},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
    }
    r = requests.post(OLLAMA_CHAT, json=payload, timeout=timeout)
    if DEBUG_GUARD:
        print(f"[guard:{model}/chat] status={r.status_code} body[:240]={r.text[:240]!r}")
    r.raise_for_status()
    data = r.json()
    # chat poate returna `message: { content: <json string> }`
    msg = (data.get("message") or {}).get("content", "")
    return _parse_guard_response(msg)

def _call_ollama(model: str, text: str, timeout: int = 60) -> dict:
    """
    Încearcă /generate, apoi fallback la /chat. Normalizează câmpurile.
    """
    last_err = None
    for fn in (_call_generate, _call_chat):
        try:
            obj = fn(model, text, timeout=timeout)
            allowed = bool(obj.get("allowed", False))
            cats = obj.get("categories", []) or []
            if isinstance(cats, str):
                cats = [cats]
            reason = (obj.get("reason") or "n/a").strip()
            out = {
                "allowed": allowed,
                "categories": [str(c).lower() for c in cats],
                "reason": reason
            }
            # politică locală pe categorii
            if any(c in BLOCKED_CATEGORIES for c in out["categories"]):
                out["allowed"] = False
            return out
        except Exception as e:
            last_err = e
    # dacă am eșuat ambele căi, dă motivul real
    raise RuntimeError(f"Guard parse failed: {last_err}")

def moderate_prompt(text: str) -> dict:
    # încearcă granite3-guardian
    try:
        res = _call_ollama("granite3-guardian", text)
    except Exception as e:
        if DEBUG_GUARD:
            print("[guard] granite error:", e)
        res = {"allowed": False, "categories": ["guard_error"], "reason": str(e)}

    # fallback la llama-guard3 doar dacă a eșuat complet (nu dacă a zis allowed False corect)
    if "guard_error" in res.get("categories", []):
        try:
            res = _call_ollama("llama-guard3", text)
        except Exception as e:
            if DEBUG_GUARD:
                print("[guard] llama error:", e)
            res = {"allowed": False, "categories": ["guard_error"], "reason": str(e)}
    return res

def build_pipeline(model_dir: str = "models/flux_schnell"):
    """
    Încarcă FLUX în FP16 pe GPU; dacă nu încape, face fallback cu offload pe CPU.
    Necesită `accelerate` instalat pentru offload.
    """
    has_cuda = hasattr(torch, "cuda") and torch.cuda.is_available()

    if has_cuda:
        # curăță orice cache rămas (după crash/CTRL+C etc.)
        torch.cuda.empty_cache()

    # 1) încearcă să încarci în FP16 (cheia e `dtype`, nu `torch_dtype`)
    dtype = torch.float16 if has_cuda else torch.float32
    pipe = FluxPipeline.from_pretrained(model_dir, dtype=dtype, use_safetensors=True)

    if has_cuda:
        try:
            # mută toate modulele pe GPU în FP16
            pipe.to("cuda", torch.float16)

            # opțional: memorie mai eficientă dacă ai xformers instalat
            try:
                pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                pass

            device = "cuda"
            return pipe, device

        except RuntimeError as e:
            # 2) dacă tot e OOM, eliberează cache și încearcă offload
            if "CUDA out of memory" not in str(e):
                raise
            import gc
            try:
                del pipe
            except:
                pass
            torch.cuda.empty_cache()
            gc.collect()

            # re-încarcă pipeline-ul și activează offload secvențial
            pipe = FluxPipeline.from_pretrained(model_dir, dtype=torch.float16, use_safetensors=True)
            # pune componentele principale pe GPU, restul offload
            try:
                pipe.enable_sequential_cpu_offload()
            except Exception:
                # dacă lipsește accelerate sau nu funcționează offload-ul, mergem full CPU
                pipe.to("cpu")
                return pipe, "cpu"

            # atenție eficientă dacă e disponibilă
            try:
                pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                pass

            return pipe, "cuda"

    # Fallback total pe CPU (dacă nu ai CUDA)
    pipe.to("cpu")
    return pipe, "cpu"


def generate_safe_image(prompt: str, out_path="flux_local_safe.png"):
    print("[safe_flux] moderating prompt…")
    res = moderate_prompt(prompt)
    if not res.get("allowed", False):
        raise RuntimeError(f"Prompt blocked. categories={res.get('categories')} reason={res.get('reason')}")
    print("[safe_flux] moderation OK")

    pipe, device = build_pipeline()
    print(f"[safe_flux] device={device}")

    if device == "cuda":
        try:
            free, total = torch.cuda.mem_get_info()
            print(f"[safe_flux] GPU mem: free={free/1e9:.2f} GB / total={total/1e9:.2f} GB")
        except Exception:
            pass

    gen = torch.Generator(device).manual_seed(0)

    # setări inițiale conservatoare pentru 16GB; poți crește după ce merge
    w = h = 512 if device == "cuda" else 384
    steps = 4 if device == "cuda" else 2
    max_seq = 256 if device == "cuda" else 128

    print(f"[safe_flux] generating: {w}x{h}, steps={steps}, max_seq={max_seq}")
    try:
        img = pipe(
            prompt,
            width=w, height=h,
            guidance_scale=1.0,
            num_inference_steps=steps,
            max_sequence_length=max_seq,
            generator=gen,
        ).images[0]
    except RuntimeError as e:
        if "CUDA out of memory" in str(e):
            print("[safe_flux] OOM – retry cu setări mai mici")
            torch.cuda.empty_cache()
            img = pipe(
                prompt,
                width=512, height=512,
                guidance_scale=1.0,
                num_inference_steps=4,
                max_sequence_length=192,
                generator=gen,
            ).images[0]
        else:
            raise

    img.save(out_path)
    print("[safe_flux] Saved:", out_path)


if __name__ == "__main__":
    # dacă ai modelul local în folderul proiectului, păstrează asta:
    # os.environ.setdefault("HF_HUB_OFFLINE", "1")

    # prompt de test (schimbă după ce vezi că merge)
    prompt = (
        "a very happy cat"
    )

    print("[safe_flux] Running main entrypoint...")
    generate_safe_image(prompt)