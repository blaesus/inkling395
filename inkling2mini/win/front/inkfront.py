#!/usr/bin/env python3
"""inkfront: an OpenAI-compatible HTTP front-end for the inkling engine (`inkling --serve`).

It owns the tokenizer and the chat template (the checkpoint's own `tokenizer.json` and `chat_template.jinja`),
the API key and the HTTP server; the engine behind it takes token ids and gives token ids back, one request at a
time, over JSON lines on its stdin and stdout (engine/src/serve.cpp).

    python inkfront.py --engine build\\inkling.exe --model C:\\models\\inkling-2-mini-tm --dense-q8 \\
        --spec C:\\models\\inkling-2-mini-tm\\mtp.safetensors --ctx 131072 --port 8395 --key-file api-key

Endpoints: GET /health (no key), GET /v1/models, POST /v1/chat/completions (stream or not, tools, thinking).
Thinking: `reasoning_effort` (top level or in `chat_template_kwargs`): none, minimal, low, medium, high (the
template's default), xhigh, max, or a number in [0, 0.99]; `chat_template_kwargs.thinking: false` means none.
The reasoning comes back in `reasoning_content`. Images are replaced by a note: the engine has no vision encoder.

Needs `tokenizers` and `jinja2` (front/requirements.txt). Logs carry sizes and timings, never content.
"""
import argparse
import itertools
import json
import os
import queue
import secrets
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jinja2
import jinja2.ext
import jinja2.nodes
import jinja2.sandbox
from tokenizers import Tokenizer


def log(msg):
    sys.stderr.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
    sys.stderr.flush()


# ------------------------------------------------------------------ the chat template


class GenerationTag(jinja2.ext.Extension):
    """HF's `{% generation %}...{% endgeneration %}` (marks the assistant's tokens for training): its body as is."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.Scope(body, lineno=lineno)


def _tojson(x, indent=None, separators=None, sort_keys=False, ensure_ascii=False):
    return json.dumps(x, indent=indent, separators=separators, sort_keys=sort_keys, ensure_ascii=ensure_ascii)


def _raise(msg):
    raise ValueError(msg)


class Template:
    def __init__(self, path):
        env = jinja2.sandbox.ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=[GenerationTag, jinja2.ext.loopcontrols])
        env.filters["tojson"] = _tojson
        env.globals["raise_exception"] = _raise
        with open(path, encoding="utf-8") as f:
            self.t = env.from_string(f.read())

    def render(self, messages, tools, effort):
        kw = {"messages": messages}
        if tools:
            kw["tools"] = tools
        if effort is not None:
            kw["reasoning_effort"] = effort
        return self.t.render(**kw)


def prepare_messages(msgs):
    """OpenAI messages as the template wants them: tool-call arguments parsed, images replaced, `developer` as
    `system`."""
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("role") == "developer":
            m["role"] = "system"
        c = m.get("content")
        if isinstance(c, list):
            parts = []
            for p in c:
                if isinstance(p, dict) and p.get("type") in ("image", "input_image", "image_url"):
                    parts.append({"type": "text", "text": "(image omitted: this server reads text only)"})
                else:
                    parts.append(p)
            # adjacent text parts become one, as a client sending a single string would
            if all(isinstance(p, str) or (isinstance(p, dict) and p.get("type", "text") in ("text", "input_text"))
                   for p in parts):
                m["content"] = "".join(p if isinstance(p, str) else (p.get("text") or "") for p in parts)
            else:
                m["content"] = parts
        if m.get("role") == "assistant" and m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc = dict(tc)
                fn = dict(tc.get("function") or {})
                a = fn.get("arguments")
                if isinstance(a, str):
                    try:
                        a = json.loads(a) if a.strip() else {}
                    except ValueError:
                        a = {"_raw": a}
                fn["arguments"] = a if isinstance(a, dict) else {"_value": a}
                tc["function"] = fn
                tcs.append(tc)
            m["tool_calls"] = tcs
        if m.get("role") == "assistant":
            # clients that keep the reasoning send it back under one of these names
            for k in ("reasoning", "thinking"):
                if m.get(k) and not m.get("reasoning_content"):
                    m["reasoning_content"] = m[k]
        if m.get("content") is None and m.get("role") != "assistant":
            m["content"] = ""
        out.append(m)
    return out


def effort_of(body):
    kw = body.get("chat_template_kwargs") or {}
    for k in ("thinking", "enable_thinking"):
        if kw.get(k) is False:
            return "none"
    e = kw.get("reasoning_effort", body.get("reasoning_effort"))
    if e is None and isinstance(body.get("reasoning"), dict):
        e = body["reasoning"].get("effort")
    if isinstance(e, str):
        e = e.strip().lower()
        if e in ("off", "disabled", "false"):
            e = "none"
    return e


# ------------------------------------------------------------------ the engine


class Engine:
    """The `inkling --serve` child: requests one at a time, events routed by request id."""

    def __init__(self, cmd, log_path):
        self.cmd = cmd
        self.log_path = log_path
        self.ids = itertools.count(1)
        self.lock = threading.Lock()   # one request at a time
        self.queues = {}
        self.ready = None
        self.proc = None
        self.start()

    def start(self):
        logf = open(self.log_path, "ab")
        log("engine: starting " + " ".join(self.cmd))
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=logf)
        self.ready = None
        threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()

    def _read(self, proc):
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                log("engine: unreadable line from the engine")
                continue
            if ev.get("event") == "ready":
                self.ready = ev
                log("engine: ready, context %d, drafter %s" % (ev["ctx"], ev["draft"]))
                continue
            q = self.queues.get(ev.get("id"))
            if q is not None:
                q.put(ev)
            elif ev.get("event") == "error":
                log("engine: error " + str(ev.get("message")))
        rc = proc.wait()
        log("engine: exited with %s" % rc)
        self.ready = None
        for q in list(self.queues.values()):
            q.put({"event": "error", "message": "the engine exited"})

    def alive(self):
        return self.proc is not None and self.proc.poll() is None and self.ready is not None

    def send(self, obj):
        self.proc.stdin.write((json.dumps(obj) + "\n").encode())
        self.proc.stdin.flush()

    def request(self, req):
        """Starts req: its id, and a generator of its events until done or error (a "wait" every 5 s without
        one). The caller holds self.lock."""
        rid = next(self.ids)
        q = queue.Queue()
        self.queues[rid] = q
        self.send(dict(req, op="generate", id=rid))

        def events():
            try:
                while True:
                    try:
                        ev = q.get(timeout=5)
                    except queue.Empty:
                        yield {"event": "wait"}
                        continue
                    yield ev
                    if ev["event"] in ("done", "error"):
                        return
            finally:
                self.queues.pop(rid, None)
        return rid, events()

    def cancel(self, rid):
        try:
            self.send({"op": "cancel", "id": rid})
        except OSError:
            pass


# ------------------------------------------------------------------ the model's output


class Parser:
    """The model's output tokens as OpenAI message parts. It writes `<|message_model|>`, an optional name (a tool
    call's function), a content marker (`<|content_thinking|>`, `<|content_text|>`, `<|content_invoke_tool_json|>`),
    the content and `<|end_message|>`, as many messages as it likes, then `<|content_model_end_sampling|>`."""

    def __init__(self, tok):
        self.tok = tok
        i = tok.token_to_id
        self.MSG = {i("<|message_model|>")}
        self.OTHER_MSG = {i("<|message_user|>"), i("<|message_system|>"), i("<|message_tool|>")}
        self.THINK, self.TEXT = i("<|content_thinking|>"), i("<|content_text|>")
        self.TOOL_JSON, self.TOOL_TEXT = i("<|content_invoke_tool_json|>"), i("<|content_invoke_tool_text|>")
        self.END = i("<|end_message|>")
        self.EOS = i("<|content_model_end_sampling|>")
        self.mode = "text"     # before any marker, text
        self.header = []
        self.seg = []          # this segment's token ids
        self.sent = ""         # this segment's text already handed out
        self.tool_calls = []
        self.reasoning = ""
        self.content = ""

    def stop_ids(self):
        return sorted({self.EOS, self.tok.token_to_id("<|endoftext|>")} | self.OTHER_MSG)

    def _flush_text(self, final):
        """The segment's new text since the last call; a trailing incomplete UTF-8 sequence is held back."""
        s = self.tok.decode(self.seg, skip_special_tokens=False)
        if not final:
            s = s.rstrip("\ufffd")
        if not s.startswith(self.sent):   # byte-level BPE only appends, so this should not happen
            return ""
        new, self.sent = s[len(self.sent):], s
        return new

    def _end_segment(self):
        """Closes the segment: (kind, text) for text and reasoning, a tool call for a tool segment."""
        out = []
        if self.mode in ("text", "think"):
            new = self._flush_text(True)
            if new:
                out.append((self.mode, new))
        elif self.mode in ("tool_json", "tool_text"):
            raw = self.tok.decode(self.seg, skip_special_tokens=False)
            name = self.tok.decode(self.header, skip_special_tokens=True).strip()
            args = None
            try:
                j = json.loads(raw)
                if isinstance(j, dict):
                    name = j.get("name") or name
                    args = j.get("args", j.get("arguments", {}))
            except ValueError:
                pass
            if args is None:
                args = {"input": raw} if self.mode == "tool_text" else {"_raw": raw}
            tc = {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                  "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
            self.tool_calls.append(tc)
            out.append(("tool", tc))
        self.seg, self.sent = [], ""
        return out

    def feed(self, ids):
        out = []
        for t in ids:
            if t in self.MSG:
                out += self._end_segment()
                self.mode, self.header = "header", []
            elif t == self.THINK:
                self.mode, self.seg, self.sent = "think", [], ""
            elif t == self.TEXT:
                self.mode, self.seg, self.sent = "text", [], ""
            elif t == self.TOOL_JSON:
                self.mode, self.seg, self.sent = "tool_json", [], ""
            elif t == self.TOOL_TEXT:
                self.mode, self.seg, self.sent = "tool_text", [], ""
            elif t == self.END:
                out += self._end_segment()
                self.mode = "between"
            elif self.mode == "header":
                self.header.append(t)
            elif self.mode == "between":
                # text outside a message: keep it as text rather than lose it
                self.mode, self.seg, self.sent = "text", [t], ""
            else:
                self.seg.append(t)
        if self.mode in ("text", "think") and self.seg:
            new = self._flush_text(False)
            if new:
                out.append((self.mode, new))
        for kind, v in out:
            if kind == "text":
                self.content += v
            elif kind == "think":
                self.reasoning += v
        return out

    def finish(self):
        out = self._end_segment()
        for kind, v in out:
            if kind == "text":
                self.content += v
            elif kind == "think":
                self.reasoning += v
        return out


# ------------------------------------------------------------------ HTTP


class Front:
    def __init__(self, a):
        self.a = a
        self.tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
        self.tmpl = Template(os.path.join(a.model, "chat_template.jinja"))
        with open(a.key_file, encoding="utf-8") as f:
            self.key = f.read().strip()
        cmd = [a.engine, "--model", a.model, "--serve", "--ctx", str(a.ctx), "--rewind", str(a.rewind)]
        if a.spec:
            cmd += ["--spec", a.spec, "--spec-width", str(a.spec_width)]
        if a.dense_q8:
            cmd += ["--dense-q8"]
        self.engine = Engine(cmd, a.engine_log)
        self.ctx = a.ctx


def make_handler(front):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "inkfront"

        def log_message(self, fmt, *args):
            pass

        def _json(self, code, obj, extra=None):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(b)

        def _err(self, code, msg, typ="invalid_request_error"):
            self._json(code, {"error": {"message": msg, "type": typ, "code": code}})

        def _authed(self):
            h = self.headers.get("Authorization", "")
            ok = h.startswith("Bearer ") and secrets.compare_digest(h[7:].strip(), front.key)
            if not ok:
                self._err(401, "missing or wrong API key", "authentication_error")
            return ok

        def do_GET(self):
            if self.path == "/health":
                if front.engine.alive():
                    return self._json(200, {"status": "ok"})
                return self._json(503, {"status": "starting" if front.engine.proc.poll() is None else "down"})
            if self.path.rstrip("/") == "/v1/models":
                if not self._authed():
                    return
                return self._json(200, {"object": "list", "data": [
                    {"id": front.a.model_id, "object": "model", "owned_by": "inkling395",
                     "context_length": front.ctx}]})
            self._err(404, "not found")

        def do_POST(self):
            if self.path.rstrip("/") != "/v1/chat/completions":
                return self._err(404, "not found")
            if not self._authed():
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._err(400, "the body is not JSON")
            try:
                msgs = prepare_messages(body.get("messages") or [])
                if not msgs:
                    return self._err(400, "messages is empty")
                text = front.tmpl.render(msgs, body.get("tools"), effort_of(body))
            except Exception as e:  # the template raises on what it rejects
                return self._err(400, "chat template: %s" % e)
            ids = front.tok.encode(text, add_special_tokens=False).ids
            mt = body.get("max_completion_tokens") or body.get("max_tokens") or front.a.default_max_tokens
            mt = int(min(int(mt), front.a.max_tokens_cap))
            if len(ids) + 16 > front.ctx:
                return self._err(400, "the prompt is %d tokens, over the context of %d" % (len(ids), front.ctx))
            mt = max(1, min(mt, front.ctx - 16 - len(ids)))
            parser = Parser(front.tok)
            temp = body.get("temperature")
            req = {"tokens": ids, "max_tokens": mt, "stop": parser.stop_ids(),
                   "temperature": float(front.a.temperature if temp is None else temp),
                   "top_p": float(body.get("top_p") if body.get("top_p") is not None else front.a.top_p),
                   "top_k": int(body.get("top_k") or 0)}
            if body.get("seed") is not None:
                req["seed"] = int(body["seed"])
            stops = body.get("stop") or []
            if isinstance(stops, str):
                stops = [stops]
            stream = bool(body.get("stream"))
            include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
            cid = "chatcmpl-" + uuid.uuid4().hex[:24]
            created = int(time.time())
            model = front.a.model_id
            t_start = time.time()

            def chunk(delta, finish=None, usage=None):
                o = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                     "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                if usage is not None:
                    o["usage"] = usage
                return o

            def send_sse(obj):
                data = ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()

            def send_comment():
                data = b": keepalive\n\n"
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()

            if not front.engine.alive():
                return self._err(503, "the engine is not ready", "server_error")
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

            info = {"prompt": len(ids), "cached": 0, "gen": 0, "reason": "error", "prefill_s": 0, "decode_s": 0,
                    "drafted": 0, "accepted": 0}
            hit_stop_string = False
            gone = False
            n_tool = 0
            def out(part, v):
                nonlocal n_tool
                if not stream:
                    return
                if part == "text":
                    send_sse(chunk({"content": v}))
                elif part == "think":
                    send_sse(chunk({"reasoning_content": v}))
                elif part == "tool":
                    send_sse(chunk({"tool_calls": [dict(v, index=n_tool)]}))
                    n_tool += 1

            def text_part(v):
                """v cut at the first stop string, if one ends here; parser.content cut with it."""
                nonlocal hit_stop_string
                if not stops:
                    return v
                start = len(parser.content) - len(v)
                cut = None
                for st in stops:
                    k = parser.content.find(st, max(0, start - len(st) + 1))
                    if k >= 0 and (cut is None or k < cut):
                        cut = k
                if cut is None:
                    return v
                hit_stop_string = True
                parser.content = parser.content[:cut]
                return v[:max(0, cut - start)]

            with front.engine.lock:
                if not front.engine.alive():
                    return self._err(503, "the engine is not ready", "server_error")
                rid, gen = front.engine.request(req)
                try:
                    if stream:
                        send_sse(chunk({"role": "assistant", "content": ""}))
                    for ev in gen:
                        kind = ev["event"]
                        if kind == "wait":
                            if stream:
                                send_comment()
                        elif kind == "prompt":
                            info.update(prompt=ev["prompt"], cached=ev["cached"], prefill_s=ev["prefill_s"])
                        elif kind == "error":
                            raise RuntimeError(ev.get("message", "engine error"))
                        elif kind == "done":
                            info.update(gen=ev["gen"], reason=ev["reason"], decode_s=ev["decode_s"],
                                        drafted=ev["drafted"], accepted=ev["accepted"])
                        elif kind == "tokens" and not hit_stop_string:
                            for part, v in parser.feed(ev["t"]):
                                if part == "text":
                                    v = text_part(v)
                                if v:
                                    out(part, v)
                                if hit_stop_string:
                                    front.engine.cancel(rid)
                                    break
                    if not hit_stop_string:
                        for part, v in parser.finish():
                            if part == "text":
                                v = text_part(v)
                            if v:
                                out(part, v)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    gone = True
                    front.engine.cancel(rid)
                    for ev in gen:   # drain to the engine's done
                        pass
                except Exception as e:
                    log("request %s: %s" % (cid, e))
                    if not stream:
                        return self._err(500, str(e), "server_error")
                    try:
                        send_sse({"error": {"message": str(e), "code": 500}})
                        data = b"data: [DONE]\n\n"
                        self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(data), data))
                        self.wfile.flush()
                    except OSError:
                        pass
                    return

            finish = "tool_calls" if parser.tool_calls else ("length" if info["reason"] == "length" else "stop")
            usage = {"prompt_tokens": info["prompt"], "completion_tokens": info["gen"],
                     "total_tokens": info["prompt"] + info["gen"],
                     "prompt_tokens_details": {"cached_tokens": info["cached"]}}
            dt = info["decode_s"]
            log("request %s: %d prompt tokens (%d cached) in %.2f s, %d generated in %.2f s (%.1f tok/s, %d of %d "
                "drafts taken), %s%s, %d tool calls, %.2f s in all" % (
                    cid, info["prompt"], info["cached"], info["prefill_s"], info["gen"], dt,
                    info["gen"] / dt if dt > 0 else 0, info["accepted"], info["drafted"],
                    "stop string" if hit_stop_string else info["reason"], ", client gone" if gone else "",
                    len(parser.tool_calls), time.time() - t_start))
            if gone:
                return
            if stream:
                send_sse(chunk({}, finish, usage if not include_usage else None))
                if include_usage:
                    o = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                         "choices": [], "usage": usage}
                    send_sse(o)
                data = b"data: [DONE]\n\n"
                self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(data), data))
                self.wfile.flush()
                return
            msg = {"role": "assistant", "content": parser.content or (None if parser.tool_calls else "")}
            if parser.reasoning:
                msg["reasoning_content"] = parser.reasoning
            if parser.tool_calls:
                msg["tool_calls"] = parser.tool_calls
            self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": model,
                             "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                             "usage": usage})

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True, help="inkling.exe")
    ap.add_argument("--model", required=True, help="the official checkpoint's directory")
    ap.add_argument("--spec", help="mtp.safetensors: speculative decoding")
    ap.add_argument("--spec-width", type=int, default=4)
    ap.add_argument("--dense-q8", action="store_true")
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--rewind", type=int, default=7680)
    ap.add_argument("--host", action="append", help="address to listen on (repeatable); default 127.0.0.1")
    ap.add_argument("--port", type=int, default=8395)
    ap.add_argument("--key-file", required=True)
    ap.add_argument("--model-id", default="inkling-2-mini")
    ap.add_argument("--temperature", type=float, default=1.0, help="when the request sets none (the model's own)")
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--default-max-tokens", type=int, default=16384)
    ap.add_argument("--max-tokens-cap", type=int, default=32768)
    ap.add_argument("--engine-log", default="engine.log")
    a = ap.parse_args()
    hosts = a.host or ["127.0.0.1"]
    if "0.0.0.0" in hosts or "::" in hosts:
        sys.exit("inkfront: listen on specific addresses, not a wildcard")
    # bind first, so a second copy fails here rather than after loading the model
    servers = []
    for h in hosts:
        s = ThreadingHTTPServer((h, a.port), BaseHTTPRequestHandler, bind_and_activate=True)
        s.daemon_threads = True
        servers.append(s)
    front = Front(a)
    handler = make_handler(front)
    for h, s in zip(hosts, servers):
        s.RequestHandlerClass = handler
        threading.Thread(target=s.serve_forever, daemon=True).start()
        log("listening on %s:%d" % (h, a.port))
    try:
        while True:
            time.sleep(1)
            if front.engine.proc.poll() is not None:
                log("inkfront: the engine is gone; exiting so the task restarts both")
                os._exit(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
