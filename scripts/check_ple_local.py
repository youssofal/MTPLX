import base64
import io
import json
import urllib.request

from PIL import Image


def run(name, prompt, endpoint="chat/completions", **opts):
    data = {
        "model": "local",
        "temperature": 0,
        "max_tokens": 96,
        "messages": [{"role": "user", "content": prompt}],
    }
    if endpoint == "chat/completions":
        data["chat_template_kwargs"] = {"enable_thinking": name == "thinking"}
    if endpoint == "responses":
        data.pop("messages")
        data["input"] = prompt
        data["max_output_tokens"] = data.pop("max_tokens")
    req = urllib.request.Request(
        "http://127.0.0.1:18753/v1/" + endpoint,
        json.dumps(data | opts).encode(),
        {"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            o = json.load(r)
    except urllib.error.HTTPError as e:
        print(name, e.code, e.read()[:190])
        return
    s = o.get("mtplx_stats", {})
    print(
        name,
        str(o.get("choices", o.get("content", o.get("output"))))[:380],
        o.get("usage", {}).get("prompt_tokens"),
        [
            s.get(k)
            for k in (
                "mode",
                "prefill_tok_s",
                "decode_tok_s",
                "accepted_drafts",
                "drafted_tokens",
                "peak_memory_bytes",
            )
        ],
        flush=True,
    )


if __name__ == "__main__":
    run("arithmetic", "What is 2+2? Answer in words.")
    run("code", "Write a Python function square(x). Return only code.")
    run("thinking", "Calculate 17*19.")
    run("json", 'Return {"n":42}', response_format={"type": "json_object"})
    run(
        "tool",
        "Call weather for Paris.",
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
    )
    run("anthropic", "Say OK", "messages")
    run("responses", "Say OK", "responses")
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), "red").save(buf, "PNG")
    run(
        "vision",
        [
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64,"
                    + base64.b64encode(buf.getvalue()).decode()
                },
            },
            {"type": "text", "text": "What color is this?"},
        ],
    )
    run(
        "long",
        "Remember the number 7812. " + "green forest. " * 1800 + "Which number came first?",
    )
