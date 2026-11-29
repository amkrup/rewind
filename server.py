import json
import queue
from bisect import bisect_right
from itertools import accumulate
import re
import sys
import threading
import time
import traceback
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from engine import Context, encode_chat, load

PORT = 8137
PAGE = Path(__file__).with_name("index.html")
# What a knot needs, asked of the model itself off the record (probe), then answered with a cue in the answer's own voice.
# A word knot names its words: without them the model paraphrases the whole line.
# ponytail: Qwen chat markup. Other model families need their own turn markers here.
INTENT_QUESTION = (
    "<|im_end|>\n<|im_start|>user\nA reader got stuck on {target} in your answer above. What would help them most?\n"
    "A) what it means\nB) how it works or how it was derived\nC) why it is so\nD) a concrete example\n"
    "E) the same idea, said more simply\nAnswer with one letter.<|im_end|>\n<|im_start|>assistant\n"
)
INTENTS = {  # in the question's letter order, A to E: (cue for a line knot, cue for a word knot)
    "meaning": (" In other words,", " Here, {} means"),
    "how": (" Here is how we get there:", " Here is how we get {}:"),
    "why": (" This is because", " The reason for {} is that"),
    "example": (" For example,", " A concrete example of {}:"),
    "simpler": (" Put simply,", " Put simply, {} means"),
}
STILL_STUCK = (" Put even more simply,", " Put even more simply, {} means")  # same knot again, or a line of a strand
MAX_KNOT_WORDS = 80  # characters; a longer selection is treated as a line knot
MAX_ANSWER = 1500
MAX_UNTIE = 120
SENTENCE_END = re.compile(r"[.!?][\"')\]*]*\s*$|\n")
STRAND_END = re.compile(r"[.!?][\"')\]*]*\s*$|\n[ \t]*\n\s*$")  # a strand may hold single line breaks (display math), not a blank line
TEX_DELIMITER = re.compile(r"\\[()\[\]]|\$\$")
WORD = re.compile(r"\w+(?:['’-]\w+)*")
LIST_MARKER = re.compile(r"(^|\n)[ \t]*\d+\.\s*$")  # "2." opening a list item ends nothing


def ends(pattern, text):
    return bool(pattern.search(text)) and not LIST_MARKER.search(text) and not unfinished(text)


def unfinished(text):
    """Inside an open \\( \\), \\[ \\], $$ $$ or ``` fence? A period in an equation or code is not a sentence end."""
    return (
        text.count("\\(") > text.count("\\)")
        or text.count("\\[") > text.count("\\]")
        or text.count("$$") % 2 == 1
        or text.count("```") % 2 == 1
    )


def word_span(texts, start, end):
    """The deterministic knot checker: grow a knot to the whole words it touches ("Rew"+"rite", "well"+"-"+"known"),
    dropping spaces and punctuation at its edges. None if it touches no word at all (a space, a comma, a bullet)."""
    lo, hi = max(0, start - 8), min(len(texts), end + 9)  # ponytail: a word spanning more than 8 tokens gets clipped
    offsets = list(accumulate((len(t) for t in texts[lo:hi]), initial=0))
    a, b = offsets[start - lo], offsets[end + 1 - lo]  # the knot, in characters
    touched = [m.span() for m in WORD.finditer("".join(texts[lo:hi])) if m.end() > a and m.start() < b]
    if not touched:
        return None
    token_at = lambda char: lo + bisect_right(offsets, char) - 1
    return token_at(touched[0][0]), token_at(touched[-1][1] - 1)


class Session:
    """Owns the model. Only the worker thread (run) touches it; HTTP threads queue commands.
    ponytail: one session, one viewer. Per-tab sessions if more than one person uses a server."""

    def __init__(self):
        self.tok, self.model = load()
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.letters = [self.tok.encode(letter, add_special_tokens=False)[0] for letter in "ABCDE"[: len(INTENTS)]]
        self.commands, self.out = queue.Queue(), queue.Queue()
        self.cps, self.ahead = 25.0, 20
        self.ctx, self.paused, self.epoch = None, False, 0

    def run(self):
        while True:
            try:
                idle = self.ctx is None or self.paused or (self.finished and not self.buffer)
                try:
                    name, arg = self.commands.get(timeout=0.1) if idle else self.commands.get_nowait()
                    getattr(self, name)(arg)
                except queue.Empty:
                    if not idle:
                        time.sleep(0.002)  # not queue.get(timeout=...): on Windows that waits ~15 ms
                if self.ctx is not None:
                    self.tick()
            except Exception:
                traceback.print_exc()
                self.ctx = None
                self.send({"type": "error"})

    def tick(self):
        if self.paused:
            return
        due = time.monotonic() >= self.due
        if not self.finished and (len(self.buffer) < self.ahead or (due and not self.buffer)):
            self.generate()
        if due and self.buffer:
            self.reveal()

    def ask(self, question):
        ids = encode_chat(self.tok, question)
        self.ctx, self.prompt_len = Context(self.model, ids), len(ids)
        self.texts = ["\n"] * len(ids)  # text per position; the prompt acts as one sentence boundary
        self.kinds = ["prompt"] * len(ids)  # main / untie / connective per position
        self.buffer, self.untie, self.finished = deque(), None, False
        self.shown, self.due, self.pending = len(ids) - 1, 0.0, len(ids)
        self.stats, self.knotted = dict(knots=0, unread=0, dropped=0), set()
        self.epoch += 1
        self.send({"type": "reset", "epoch": self.epoch})
        self.pause(False)

    def pause(self, paused):
        """Freeze reveal and generation alike, so nothing is written while the reader is away."""
        self.paused = bool(paused)
        peek = "".join(e["text"] for e in self.buffer if e["type"] == "token") if self.paused and self.ctx else ""
        self.send({"type": "paused", "paused": self.paused, "peek": peek})  # peek: written ahead, not yet shown

    def stop(self, _=None):
        """End the answer at what the reader has seen. The unread buffer is dropped from the cache too,
        so a later knot can't point at text the page never got."""
        if self.ctx is None or self.finished and not self.buffer:
            return
        self.stats["unread"] += sum(e["type"] == "token" for e in self.buffer)
        self.buffer.clear()
        if self.untie is not None:
            self.send({"type": "untie_end"})
            self.untie = None
        self.truncate(self.shown + 1)
        self.finished = True
        self.pause(False)
        self.send({"type": "done", **self.stats})

    def generate(self):
        token, surprisal = self.ctx.next()
        if token in self.eos or len(self.ctx.ids) - self.prompt_len > MAX_ANSWER:
            self.end_untie()
            self.finished = True
            self.buffer.append({"type": "done", **self.stats})
            return
        # A character can span tokens (’ is 3 bytes). Decode the unfinished run; while it ends mid-character, the token shows as "".
        text = self.tok.decode(self.ctx.ids[self.pending :])
        if text.endswith("�"):
            text = ""
        else:
            self.pending = len(self.ctx.ids)
        if self.untie is not None and self.strand_can_end() and "\n\n" in text and not text.strip():  # a blank line: the strand is over
            self.end_untie()
        kind = "main" if self.untie is None else "untie"
        self.texts.append(text)
        self.kinds.append(kind)
        self.buffer.append({"type": "token", "i": len(self.texts) - 1, "text": text, "kind": kind, "surprisal": round(surprisal, 2)})
        if self.untie is not None:
            self.untie += 1
            self.strand += text
            if (self.strand_can_end() and ends(STRAND_END, self.strand)) or self.untie >= MAX_UNTIE:
                self.end_untie()

    def strand_can_end(self):
        """Not before it says anything (it may open with a blank line before display math),
        and not right after a colon: "here is an example:" announces what comes next."""
        said = self.strand[self.cue_length :].strip()
        return bool(said) and not said.endswith(":")

    def end_untie(self):
        if self.untie is not None:
            self.buffer.append({"type": "untie_end"})
            self.untie = None

    def reveal(self):
        event = self.buffer.popleft()
        if event["type"] == "token":
            self.shown = event["i"]
            self.due = max(self.due, time.monotonic()) + len(event["text"]) / self.cps
        self.send(event)

    def knot(self, arg):
        start, end = int(arg["start"]), int(arg["end"])
        stale = arg.get("epoch") != self.epoch  # positions renumbered since the page sent this (an earlier knot landed first)
        if self.ctx is None or stale or not self.prompt_len <= start <= end <= self.shown:
            return
        chosen = arg.get("intent") if arg.get("intent") in INTENTS else None  # the reader picked; otherwise the model is asked
        raw = "".join(self.texts[start : end + 1])
        math = bool(TEX_DELIMITER.search(raw)) or "\\" in raw
        line = bool(arg.get("line"))
        if not line and not math:  # equations are knotted whole by the page already
            span = word_span(self.texts, start, end)
            if span is None:
                return  # only spaces or punctuation: nothing to explain
            start, end = span
            raw = "".join(self.texts[start : end + 1])
        sentence, cut = self.sentence_start(start), self.sentence_end(end)
        words = TEX_DELIMITER.sub("", raw).strip(" \n.,;:") if math else raw.strip(" \n.,;:!?\"'()*`#")
        line = line or len(words) > MAX_KNOT_WORDS
        if line:
            start, end = sentence, cut
            text = "".join(self.texts[sentence : cut + 1]).strip()
            if not re.search(r"\w", text):
                return
            target = "this: " + text
            stuck = self.kinds[sentence] != "main"  # a line of a strand: the explanation itself lost them
        else:
            target = f"\\({words}\\)" if math else f'"{words}"'  # re-wrapped whole: a half-knotted equation can't break the strand
            stuck = words.lower() in self.knotted
            self.knotted.add(words.lower())
        stuck = stuck and chosen in (None, "meaning", "simpler")  # asking "why" or for an example after a "meaning" is a new question

        self.stats["dropped"] += max(0, self.shown - cut)
        while self.buffer and not (self.buffer[0]["type"] == "token" and self.buffer[0]["i"] > cut):
            self.reveal()
        self.stats["unread"] += sum(e["type"] == "token" for e in self.buffer)
        self.stats["knots"] += 1
        self.epoch += 1
        self.buffer.clear()
        self.truncate(cut + 1)
        self.shown, self.due, self.finished = cut, 0.0, False
        self.send({"type": "knot", "sentence": sentence, "start": start, "end": end, "cut": cut, "line": line, "epoch": self.epoch, **self.stats})
        if self.paused:
            self.pause(False)  # tying a knot means "go on, but explain this"

        intent = "simpler" if stuck else chosen or self.intent(target)
        line_cue, word_cue = STILL_STUCK if stuck else INTENTS[intent]
        cue = line_cue if line else word_cue.format(target)
        label = "" if line else "equation" if math else words
        self.buffer.append({"type": "untie_start", "line": line, "words": label, "intent": intent})
        self.strand, self.cue_length = cue, len(cue)
        ids = self.tok.encode(cue, add_special_tokens=False)
        self.ctx.feed(ids)
        for t in ids:
            self.texts.append(self.tok.decode([t]))
            self.kinds.append("connective")
            self.buffer.append({"type": "token", "i": len(self.texts) - 1, "text": self.texts[-1], "kind": "connective"})
        self.untie, self.pending = 0, len(self.ctx.ids)

    def intent(self, target):
        """Ask the model, off the record, what the reader needs: one of INTENTS, as letters A to E.
        Reads the letters' logits instead of generating, so the answer is always one of them."""
        logits = self.ctx.probe(self.tok.encode(INTENT_QUESTION.format(target=target), add_special_tokens=False))
        return list(INTENTS)[int(logits[self.letters].argmax())]

    def truncate(self, length):
        self.ctx.rewind(length)
        del self.texts[length:], self.kinds[length:]
        self.pending = length

    def sentence_start(self, i):
        while not SENTENCE_END.search(self.texts[i - 1]):
            i -= 1
        return i

    def sentence_end(self, i):
        """First sentence-ending position at or after i, generating ahead if it isn't written yet. Never inside an equation."""
        so_far = "".join(self.texts[self.prompt_len : i])
        while True:
            for j in range(i, len(self.texts)):
                so_far += self.texts[j]
                if SENTENCE_END.search(self.texts[j]) and ends(SENTENCE_END, so_far):
                    return j
            if self.finished:
                return len(self.texts) - 1
            i = len(self.texts)
            self.generate()
            so_far = "".join(self.texts[self.prompt_len : i])

    def send(self, event):
        self.out.put(event)

    def subscribe(self):
        self.out = queue.Queue()
        return self.out


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path in ("/markdown.js", "/sound.js"):
            self.reply(200, PAGE.with_name(self.path[1:]).read_bytes(), "text/javascript; charset=utf-8")
        elif self.path == "/events":
            q = session.subscribe()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            while q is session.out:  # a newer tab took over: let this stream end
                try:
                    self.wfile.write(f"data: {json.dumps(q.get(timeout=15))}\n\n".encode())
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                except ConnectionError:
                    return
                self.wfile.flush()
        else:
            self.reply(404, b"", "text/plain")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        if self.path == "/ask":
            session.commands.put(("ask", str(body["question"])[:4000]))
        elif self.path == "/knot":
            session.commands.put(("knot", body))
        elif self.path == "/pause":
            session.commands.put(("pause", body["paused"]))
        elif self.path == "/stop":
            session.commands.put(("stop", None))
        elif self.path == "/settings":
            session.cps = min(max(float(body["cps"]), 1.0), 500.0)
            session.ahead = min(max(int(body["ahead"]), 0), 400)
        self.reply(204, b"", "text/plain")

    def reply(self, code, data, kind):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def check():
    """Line knot, word knot inside its untie, the same word again, a stale knot, pause, stop.
    Checks event order, cue choice, and that the cache stays in sync with the text."""
    toks = ["\n", " Rew", "rite", " the", " well", "-", "known", " doesn", "'t", ",", " ", "-", " 42", "."]
    assert word_span(toks, 2, 2) == (1, 2), "half a word grows to the whole word"
    assert word_span(toks, 4, 4) == (4, 6) and word_span(toks, 7, 7) == (7, 8), "hyphens and apostrophes join"
    assert word_span(toks, 9, 11) is None, "a comma, a space and a dash are not a knot"
    assert word_span(toks, 9, 12) == (12, 12), "punctuation is trimmed from the edges"

    s = Session()
    s.cps, s.ahead = 1e9, 20
    s.ask("explain ascites.")
    while s.shown < s.prompt_len + 40:
        s.tick()
    drain(s.out)

    def tie(start, end, line=False, intent=None):
        s.knot({"start": start, "end": end, "line": line, "epoch": s.epoch, "intent": intent})
        while not any(e["type"] == "untie_end" for e in list(s.out.queue)):
            assert not (s.finished and not s.buffer), "answer ended before the untie did"
            s.tick()
        events = [e for e in drain(s.out) if e["type"] != "paused"]
        knot, start, *rest = events[next(k for k, e in enumerate(events) if e["type"] == "knot") :]  # before it: the knotted sentence's rest, flushed
        assert knot["type"] == "knot" and start["type"] == "untie_start" and start["line"] == knot["line"], (knot, start)
        assert rest[0]["kind"] == "connective" and rest[0]["i"] == knot["cut"] + 1
        assert s.ctx.cache.get_seq_length() == len(s.ctx.ids) == len(s.texts) == len(s.kinds)
        tokens = rest[: next(k for k, e in enumerate(rest) if e["type"] == "untie_end")]
        strand = "".join(e["text"] for e in tokens)
        assert not unfinished(strand), "a strand must not end inside an equation or code"
        print(f"knot {''.join(s.texts[knot['start'] : knot['end'] + 1])!r} [{start['intent']}] ->", repr(strand))
        return knot, start["intent"], strand

    knot, intent, _ = tie(s.prompt_len + 3, s.prompt_len + 3, line=True)
    assert knot["sentence"] == knot["start"] <= knot["end"] == knot["cut"] and intent in INTENTS

    # Knot a word of the answer, then the same word again: the second time must go simpler, not repeat.
    word = next(i for i in range(knot["cut"], s.prompt_len, -1) if s.texts[i].strip().isalpha() and len(s.texts[i].strip()) > 4)
    _, intent, strand = tie(word, word)
    assert s.texts[word].strip() in strand
    _, intent, strand = tie(word, word)
    assert intent == "simpler" and "more simply" in strand, "same knot twice should go simpler"
    _, intent, strand = tie(word, word, intent="example")
    assert intent == "example" and strand.startswith(INTENTS["example"][1].split("{}")[0]), "a chosen intent is used, even on a repeat"
    s.knot({"start": word + 1, "end": word + 1, "epoch": s.epoch})
    assert s.out.empty() or s.texts[word + 1].strip(), "a knot on a space or punctuation does nothing"

    before = len(s.texts)
    s.knot({"start": word, "end": word, "epoch": s.epoch - 1})
    assert len(s.texts) == before and s.out.empty(), "a stale knot must be ignored"

    # An equation knot: the strand must keep the LaTeX whole (the bug: a stripped "\)" left it open).
    s.ask("Derive the quadratic formula.")
    while not any("\\)" in t or "\\]" in t for t in s.texts[s.prompt_len :]) or s.shown < len(s.texts) - 1:
        s.tick()
    drain(s.out)
    close = next(i for i in range(s.prompt_len, len(s.texts)) if "\\)" in s.texts[i] or "\\]" in s.texts[i])
    open_ = next(i for i in range(close, s.prompt_len - 1, -1) if "\\(" in s.texts[i] or "\\[" in s.texts[i])
    _, _, strand = tie(open_, close)
    assert strand.strip().endswith((".", "!", "?", "\\]", "$$", ":")) or "\n" in strand.rstrip(" "), "strand should say something"
    assert len(strand) > len(INTENTS["how"][1]) + 10, "strand should say something"

    s.pause(True)
    shown = s.shown
    for _ in range(50):
        s.tick()
    assert s.shown == shown, "paused, yet tokens were revealed"
    s.stop()
    assert s.finished and not s.buffer and len(s.ctx.ids) == len(s.texts) == s.shown + 1 == s.ctx.cache.get_seq_length()
    assert drain(s.out)[-1]["type"] == "done"
    print("ok")


def drain(q):
    items = []
    while not q.empty():
        items.append(q.get())
    return items


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
        sys.exit()
    session = Session()
    threading.Thread(target=session.run, daemon=True).start()
    print(f"rewind on http://127.0.0.1:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
