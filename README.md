# rewind

Steer an LLM's answer **while it is being written**, so you understand every line before the next one builds on it.

When you learn from a model, one line you didn't follow makes everything after it hard to follow. You'd normally ask about it afterwards, and the model explains, then repeats the rest. In rewind, you **tie a knot** on whatever lost you, mid-answer. The model stops, drops the text it wrote past that point (you hadn't really read it), explains the knot in a **strand**, and carries on from there.

rewind runs an open-weights model locally and works inside it, not on top of an API:
- **Rewinding is a cut of the model's KV cache**, so nothing before the knot is recomputed.
- **The model itself decides what kind of explanation a knot needs**, through an off-the-record probe of its own output scores.

## v1: what this version does

- **Streams an answer at your reading speed.** Set words per minute, or calibrate by reading a sample. The model writes only a small buffer ahead of what you have read.
- **Knots:**
  - click a word to knot it
  - shift-click to knot a line
  - left-drag to knot a phrase
  - click an equation to knot all of it
  - right-click, or right-drag across a phrase, to choose what kind of explanation you want

  Knots always cover whole words. A knot on only spaces or punctuation is ignored.
- **Five kinds of explanation:** meaning, how, why, example, simpler.
  - **auto**: the model picks, by answering a multiple-choice question about your knot off the record. The question is fed in, the scores for A–E are read, and the cache is rewound, so it never enters the answer.
  - **choose**: you pick (right-click always does this).
  - **fixed**: always "meaning", the plain baseline.
  - Knotting the same thing again goes simpler instead of repeating.
- **Strands** are labelled with their depth, kind and words, e.g. `strand 2 · how · equation`. A strand can be knotted too. Strands show under the knotted line, or replace it.
- **Pause / resume / stop.** While paused, the text written ahead shows faded ("peek"), so you can check whether the next lines would have explained it anyway.
- **Readable output:** markdown (headings, bold, italics, code) and LaTeX equations rendered with KaTeX, painted onto the token stream so every token stays clickable.
- **Spaceship's look and UI sounds**, with a mute toggle.
- **Counters** in the tray: knots, **unread** (tokens written but never shown) and **dropped** (tokens shown, then cut by a knot).

## Run it

Needs an NVIDIA GPU with ~4 GB free, and Python with `torch` (a CUDA build) and `transformers` ≥ 5.21.

```
pip install -r requirements.txt
python server.py
```

Open http://127.0.0.1:8137. The first run downloads Qwen2.5-1.5B-Instruct (about 3 GB). The server listens on this machine only.

## Using it

| You do | It does |
|---|---|
| Type a question, Enter | The answer streams at your reading speed |
| Click a word | Knot it; the model picks what to explain |
| Right-click a word, or right-drag a phrase | Knot it; you pick: 1 meaning · 2 how · 3 why · 4 example · 5 simpler |
| Shift-click | Knot the whole line |
| Left-drag | Knot a phrase (knot mode decides what to explain) |
| Click an equation | Knot the whole equation |
| Space / Esc | Pause or resume / stop the answer here |

Tray: `wpm` · `calibrate` · `ahead` (0 / 20 / 80 tokens written ahead) · `knot` (auto / choose / fixed) · `strand` (under / replace) · `pause` · `stop` · `♪` (sound on/off) · live counters.

## How it works

| File | Role |
|---|---|
| `engine.py` | The model and its KV cache. `Context` keeps token ids and cache in sync: `feed`, `next` (greedy, with surprisal), `rewind` (cut the cache: costs one token whatever is dropped), `probe` (ask something off the record, then rewind). |
| `server.py` | One worker thread owns the model: paces the reveal, generates the look-ahead buffer, ties knots (cut at the knotted sentence's end, probe for the kind of explanation, feed a short cue, generate the strand), pause/stop. Standard-library HTTP; events stream to the page over SSE. |
| `index.html` | The page: one `<span>` per token, strands as nested boxes, gestures, chooser, tray. No framework, no build step. |
| `markdown.js` | Paints markdown and math onto the token spans (markers hidden, classes applied). |
| `sound.js` | Synthesized UI sounds (Web Audio). |
| `log.md` | Design log: every decision, finding and planned ablation so far. |

Checks: `python engine.py` (our loop matches `model.generate`; rewind reproduces the same tokens), `python server.py check` (knots, cues, the word checker, pause/stop), `node markdown.js` (the painter).

## Limits of v1

- **Explanations from a 1.5B model are thin.** The mechanism is right, the content is often shallow. The next lever is a larger model: 3B costs about the same speed here.
- **Cues still name the knotted words in a few tokens** ("Here, "abdominal" means"). Steering through attention and activations instead is the next research step (see `log.md`).
- **One question at a time, no history across reloads, one viewer per server.**
- **Speed is limited by CPU overhead, not the GPU:** about 9 tokens/s, still faster than reading.

## Credits

The visual style and the UI sounds are adapted from [Spaceship IDE](https://github.com/chuanqisun/spaceship) by Chuanqi Sun (MIT License); the notice is kept in `index.html` and `sound.js`. Math by [KaTeX](https://katex.org), loaded from a CDN, as is the JetBrains Mono font.
