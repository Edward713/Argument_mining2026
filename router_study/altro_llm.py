"""Run the project's LLM pipeline with a non-Gemini model through an OpenAI-compatible API, without touching it.

The pipeline talks to Gemini through `google.genai.Client(...).models.generate_content(...)`. This module puts in
its place a small client with the same interface that calls `/chat/completions` of the chosen provider, with the
same system instruction, the same JSON payload, temperature 0 and the same response schema (structured output;
if the provider refuses the schema it falls back to plain JSON mode, and the pipeline's validation still rejects
invalid labels). Token usage is returned in Gemini's field names (reasoning tokens as thoughts_token_count), so
the JSONL records and the reports stay comparable. Records carry the model id in "model", so a resumed run only
skips passages already done with the same model.

Providers (key in config.env or in the environment)
  openrouter  OPENROUTER_API_KEY  e.g. meta-llama/llama-3.3-70b-instruct:free, mistralai/mistral-small-3.2-24b-instruct:free
  groq        GROQ_API_KEY        e.g. openai/gpt-oss-120b, qwen/qwen3.8-27b
  cerebras    CEREBRAS_API_KEY    e.g. gpt-oss-120b, qwen-3.8-27b (llama-3.3-70b deprecated there since 2026-02)
  mistral     MISTRAL_API_KEY     e.g. mistral-small-latest (paid plan)
  nvidia      NVIDIA_API_KEY      e.g. meta/llama-3.3-70b-instruct (build.nvidia.com, ~40 requests/min)
Free-tier limits change: check the provider's console. For gpt-oss models the reasoning effort is set to "low".

Commands (from the demosthenes folder)
  modelli   list the model ids your key can use (pick a dated/fixed id for the thesis)
  llm       rag_ranking_compare.py llm with that model (every option is passed through)

Examples (the runs of the thesis with MiniMax)
  python router_study/altro_llm.py --provider nvidia modelli
  python router_study/altro_llm.py --provider nvidia --model minimaxai/minimax-m3.1-flash \\
      llm --tasks type scheme --limit 0 --modes bm25_legalbert_best_v3_votes_en_ci_rescue \\
      --concurrency 1 --min-interval 2 --output results/definitive_minimax.jsonl
  python router_study/altro_llm.py --provider nvidia --model minimaxai/minimax-m3.1-flash \\
      llm --tasks scheme --limit 0 --modes bm25_legalbert_best_v3_votes_en_ci_rescue_demos \\
      --concurrency 1 --min-interval 2 --output results/config11_definitive_minimax.jsonl
The hybrid system with another model is run by finale.py (--provider ... --model ... ibrido).
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

PROVIDERS = {
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "cerebras": ("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "nvidia": ("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY"),
}
PROVIDER = {"name": "openrouter", "thinking_budget": 0}  # set by install()/main()


def _provider():
    name = PROVIDER["name"]
    url, key_var = PROVIDERS[name]
    return name, os.getenv(f"{name.upper()}_BASE_URL", url), key_var


def _plain_schema(schema):
    """Gemini schema (dict or google.genai types.Schema) -> plain JSON schema dict."""
    if schema is None:
        return None
    if hasattr(schema, "model_dump"):
        schema = schema.model_dump(exclude_none=True)
    if isinstance(schema, dict):
        out = {}
        for k, v in schema.items():
            if k == "type":
                out[k] = str(getattr(v, "value", v)).lower()
            elif k == "properties":
                out[k] = {name: _plain_schema(s) for name, s in v.items()}
            elif k == "items":
                out[k] = _plain_schema(v)
            elif k in ("required", "enum", "description"):
                out[k] = v
        return out
    return schema


def _extract_json(text):
    """Strip ```json fences or prose around the JSON object, if any."""
    t = text.strip()
    if t.startswith("{") and t.endswith("}"):
        return t
    start, end = t.find("{"), t.rfind("}")
    return t[start:end + 1] if 0 <= start < end else t


class ProviderError(RuntimeError):
    pass


class _Models:
    def __init__(self, client):
        self.client = client

    def generate_content(self, model, contents, config=None):
        c = self.client
        system = getattr(config, "system_instruction", None)
        if system is not None and not isinstance(system, str):
            system = str(system)
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": contents if isinstance(contents, str) else json.dumps(contents)}]
        body = {"model": model, "messages": messages,
                "temperature": getattr(config, "temperature", 0) or 0,
                "max_tokens": getattr(config, "max_output_tokens", None) or 8192}
        if "gpt-oss" in model or "glm" in model.lower():
            # reasoning tokens are billed as output and count toward the limits; GLM defaults to "max"
            body["reasoning_effort"] = "low"
        if "nemotron" in model.lower() and not c.thinking_kwargs_refused:
            # Nemotron 3.x/3.5 ragiona di default (migliaia di token per passaggio). --thinking-budget 0: spento;
            # N > 0: acceso con al massimo N token di ragionamento (thinking_budget, come nel blog LMSYS/SGLang)
            budget = PROVIDER.get("thinking_budget") or 0
            body["chat_template_kwargs"] = {"enable_thinking": budget > 0}
            if budget > 0:
                body["custom_params"] = {"thinking_budget": budget}
        schema = _plain_schema(getattr(config, "response_schema", None))
        json_mode = getattr(config, "response_mime_type", None) == "application/json" or schema is not None
        if json_mode:
            body["response_format"] = (
                {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema, "strict": True}}
                if schema is not None and not c.schema_refused else {"type": "json_object"})
        if c.json_refused:
            body.pop("response_format", None)
        while True:
            try:
                data = c.post("/chat/completions", body)
                break
            except ProviderError as exc:
                # format not accepted (HTTP 400/422): json_schema -> json_object -> free text, remembered
                if "chat_template_kwargs" in body and any(code in str(exc) for code in ("HTTP 400", "HTTP 422")):
                    c.thinking_kwargs_refused = True   # parametro non accettato: si riprova senza, una volta sola
                    body.pop("chat_template_kwargs")
                    body.pop("custom_params", None)
                    print(f"[{PROVIDER['name']}] chat_template_kwargs rifiutato: ragionamento lasciato attivo",
                          file=sys.stderr)
                    continue
                kind = (body.get("response_format") or {}).get("type")
                if not any(code in str(exc) for code in ("HTTP 400", "HTTP 422")) or kind is None:
                    raise
                if kind == "json_schema":
                    c.schema_refused = True
                    body["response_format"] = {"type": "json_object"}
                    print(f"[{PROVIDER['name']}] schema JSON rifiutato: uso la modalita JSON semplice", file=sys.stderr)
                else:
                    c.json_refused = True
                    body.pop("response_format")
                    print(f"[{PROVIDER['name']}] modalita JSON rifiutata: risposta libera, JSON estratto dal testo",
                          file=sys.stderr)
        choice = data["choices"][0]
        text = choice["message"]["content"]
        if isinstance(text, list):  # content chunks
            text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
        text = _extract_json(text or "")
        if choice.get("finish_reason") == "length":
            raise ValueError("Risposta troncata (max_tokens): ridurre --batch-size")
        u = data.get("usage") or {}
        reasoning = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        usage = SimpleNamespace(prompt_token_count=u.get("prompt_tokens", 0) or 0,
                                candidates_token_count=(u.get("completion_tokens", 0) or 0) - reasoning,
                                thoughts_token_count=reasoning,
                                total_token_count=u.get("total_tokens", 0) or 0)
        return SimpleNamespace(text=text, usage_metadata=usage)


class CompatClient:
    """Stands in for google.genai.Client (only what the pipeline uses)."""

    def __init__(self, api_key=None, http_options=None, **_):
        _, self.base_url, key_var = _provider()
        self.api_key = os.getenv(key_var) or api_key
        timeout = getattr(http_options, "timeout", None)
        self.timeout = (timeout / 1000) if timeout else 60.0
        self.schema_refused = False
        self.json_refused = False
        self.thinking_kwargs_refused = False
        self.models = _Models(self)

    def post(self, path, body):
        req = urllib.request.Request(self.base_url + path, data=json.dumps(body).encode("utf-8"), method="POST",
                                     headers={"Authorization": f"Bearer {self.api_key}",
                                              "Content-Type": "application/json", "Accept": "application/json"})
        return self._send(req)

    def get(self, path):
        req = urllib.request.Request(self.base_url + path, headers={"Authorization": f"Bearer {self.api_key}"})
        return self._send(req)

    def _send(self, req):
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            # "429" in the message makes the pipeline wait longer before retrying
            raise ProviderError(f"HTTP {exc.code} {PROVIDER['name']}: {detail}") from None


def _key():
    name, _, key_var = _provider()
    key = os.getenv(key_var)
    if not key:
        raise SystemExit(f"{key_var} non trovata: aggiungila a config.env ({key_var}=...).")
    return key


def install(provider, model):
    """Make the pipeline use the provider: API key check, model id in the records, client."""
    import rag_config
    PROVIDER["name"] = provider
    rag_config.GEMINI_API_KEY = _key()  # only to pass the pipeline's key check
    rag_config.MODEL_NAME = model
    from google import genai
    genai.Client = CompatClient


def main():
    import rag_config  # noqa: F401  loads config.env
    ap = argparse.ArgumentParser(description="Pipeline LLM del progetto con un modello non Gemini (API compatibile OpenAI)")
    ap.add_argument("--provider", choices=list(PROVIDERS), default="openrouter")
    ap.add_argument("--model", default="meta-llama/llama-3.3-70b-instruct:free", help="id del modello presso il provider")
    ap.add_argument("comando", choices=["modelli", "llm"])
    ap.add_argument("--thinking-budget", type=int, default=0,
                    help="solo Nemotron: 0 = ragionamento spento (default), N = al massimo N token di ragionamento")
    args, rest = ap.parse_known_args()
    PROVIDER["name"] = args.provider
    PROVIDER["thinking_budget"] = args.thinking_budget
    if args.comando == "modelli":
        _key()
        data = CompatClient().get("/models")
        for m in sorted(data.get("data", []), key=lambda m: m.get("id", "")):
            caps = m.get("capabilities") or {}
            if caps.get("completion_chat", True):
                print(m.get("id"))
        return
    install(args.provider, args.model)
    started = time.time()
    import rag_ranking_compare as rrc
    rrc.main(["llm"] + rest)
    print(f"[{args.provider}] modello {args.model}, durata {(time.time() - started) / 60:.1f} min", file=sys.stderr)


if __name__ == "__main__":
    main()
