"""Checks an inkfront endpoint: models, the key, a plain answer, thinking, a tool call, streaming, prefix reuse.
    python front/smoke.py [--url http://127.0.0.1:8395] [--key-file %USERPROFILE%\\inkfront\\api-key]"""
import argparse, json, os, time, urllib.error, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8395")
ap.add_argument("--key-file", default=os.path.join(os.path.expanduser("~"), "inkfront", "api-key"))
a = ap.parse_args()
KEY = open(a.key_file).read().strip()


def call(path, body=None, key=KEY, stream=False):
    req = urllib.request.Request(a.url + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            if stream:
                events = [l.decode()[6:] for l in r if l.startswith(b"data: ")]
                return r.status, events, time.time() - t
            return r.status, json.loads(r.read()), time.time() - t
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:200], time.time() - t


def chat(msgs, **kw):
    return call("/v1/chat/completions", dict({"model": "inkling-2-mini", "messages": msgs, "temperature": 0}, **kw))


print("health", call("/health", key=None)[:2])
print("models", call("/v1/models")[:2])
print("no key", call("/v1/models", key="wrong")[0])
s, r, dt = chat([{"role": "user", "content": "Reply with exactly one word: pong"}], max_tokens=200, reasoning_effort="none")
m = r["choices"][0]["message"]
print("pong %.2f s:" % dt, repr(m.get("content")), "| reasoning", len(m.get("reasoning_content") or ""), "chars |", r["usage"])
s, r, dt = chat([{"role": "user", "content": "Is 91 prime? Answer in one sentence."}], max_tokens=2000, reasoning_effort="high")
m = r["choices"][0]["message"]
print("91 %.2f s:" % dt, repr(m.get("content")), "| reasoning", len(m.get("reasoning_content") or ""), "chars |", r["usage"])
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
q = [{"role": "user", "content": "What's the weather in Bristol? Use the tool."}]
s, r, dt = chat(q, tools=tools, max_tokens=1000, reasoning_effort="low")
c = r["choices"][0]
print("tool %.2f s:" % dt, c["finish_reason"], c["message"].get("tool_calls"), "|", repr(c["message"].get("content")))
if c["message"].get("tool_calls"):
    tc = c["message"]["tool_calls"][0]
    q2 = q + [{"role": "assistant", "content": c["message"].get("content"), "tool_calls": [tc],
               "reasoning_content": c["message"].get("reasoning_content")},
              {"role": "tool", "tool_call_id": tc["id"], "content": '{"temp_c": 11, "sky": "drizzle"}'}]
    s, r, dt = chat(q2, tools=tools, max_tokens=1000, reasoning_effort="low")
    print("tool turn 2 %.2f s:" % dt, repr(r["choices"][0]["message"].get("content")), "|", r["usage"])
s, ev, dt = call("/v1/chat/completions", {"model": "inkling-2-mini", "stream": True, "temperature": 0.7,
                 "stream_options": {"include_usage": True}, "reasoning_effort": "none", "max_tokens": 300,
                 "messages": [{"role": "user", "content": "Write two sentences about rain."}]}, stream=True)
text = "".join((json.loads(e)["choices"][0]["delta"].get("content") or "") for e in ev[:-1] if json.loads(e)["choices"])
print("stream %.2f s: %d events, last %s, usage %s" % (dt, len(ev), ev[-1], json.loads(ev[-2]).get("usage")))
print("  text:", repr(text))
