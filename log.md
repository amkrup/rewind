# rewind: design log

## Problem
Learning from an LLM, the reader misses one line and everything after it builds on that line. Asking about it
afterwards wastes what the model already wrote past it: the reader didn't follow it, and the model must explain
and then repeat it. Goal: steer the answer **while it is being written**, so the reader understands more and fewer
tokens are wasted.

"Steering" here means steering the conversation flow, not only activation steering, but we use the model's
internals (attention, KV cache, activations) wherever we can, instead of adding prompt text.

## Lingo
- **knot**: a line or a selection of words the reader flags as not understood. You *tie* a knot; the model *unties* it.
- **untie**: the act of explaining a knot.
- **strand**: the explanation an untie produces. **Strand 2** explains something inside strand 1. Shown under the line, or replacing it (both are modes to compare); each strand is labelled with its depth and knotted words.
- **peek**: while paused, the look-ahead buffer shown faded after the cursor. It can be read but not knotted.
- **look-ahead buffer**: generated tokens not yet shown to the reader.

## Design choices
| Choice | Why |
|---|---|
| Open-weights model, run locally (Qwen2.5-1.5B-Instruct for development) | Internals (KV cache, attention, activations) are only reachable locally. 12 GB VRAM fits ≤4B fp16. |
| Own token-by-token loop, not `model.generate()` | Rewind = truncate the KV cache. Nothing before the knot is recomputed or re-sent. |
| Python stdlib HTTP server + SSE, one `index.html`, no framework or build step | One page, one user. Frameworks solve problems we don't have yet. |
| Spaceship's look (monospace, black/white, high contrast) | Its UI is the inspiration. It's MIT-licensed: keep its notice if we copy CSS. |
| Server paces the reveal | The server then knows exactly what the reader has seen, which is what rewind and the look-ahead check need. |
| Look-ahead buffer size is a knob (0 = generate just in time) | 0 wastes nothing; a few sentences enables the look-ahead check. |
| Speed knob: manual / calibrated / auto | Calibrated: read a sample, press space, we measure words per minute. Auto: per-token surprisal slows the reveal on hard parts (surprisal predicts human reading time). |
| v1 untie cues: line knot `In other words,`; word knot `Here, "<words>" means`; still stuck (same words again, or a knot on an untie's line) `Put even more simply, …` | With zero added tokens the model has no cue to explain. "In other words," alone paraphrases the whole line and repeats itself on nested knots. Naming the words costs a few tokens; phase 5 (attention boost) aims to drop them. |
| Five knot types: **meaning, how, why, example, simpler** | "Why" and "example" are different needs from "what it means". "Why" on a bare noun produces nonsense; the model rarely picks it there. |
| Knot mode (tray): **auto** (the model picks), **choose** (a 1–5 chooser opens at the knot), **fixed** (always meaning: the old baseline) | All variants live side by side in the UI, so ablations are a toggle, not a branch. Still stuck → "Put even more simply" unless the reader explicitly asks how/why/example. |
| Right-click a knot target → always the chooser; left-click → the knot mode (auto by default) | Choosing is one gesture away without a mode switch. The knot toggle stays for ablations. A right-drag lights whole words live and opens the chooser on release (browsers don't select with the right button, so the page tracks it). |
| Gestures: click a word → word knot; shift-click → line knot; drag → phrase; click an equation → the whole equation | Hover lights the whole word, never a sub-token ("Rewriting", not "Rew"). |
| Deterministic knot checker (`word_span`) on the server, the same rule mirrored on the page | Knots grow to whole words (`\w+(['’-]\w+)*` over the nearby text); a knot that touches no word (space, comma, bullet) is ignored. |
| UI sounds ported from Spaceship (`sound.js`, MIT), with a mute toggle | Only the ones that map to our moments: hover a word, tie a knot, a strand arrives (higher per level), chooser open/pick/cancel, pause/resume, stop, done, error, tray toggles. Generation itself stays silent. |
| A knot's mark skips the leading space of its first token; a dragged phrase stays lit until its knot is tied | Each token is painted as runs, and its leading whitespace is its own `gap` run. The browser's selection dies on the next repaint of its block, so it's copied to a class. |
| A strand can't end right after a colon | "A concrete example:" announces code or an equation that belongs inside the strand. Strands keep line breaks (code, derivations), trimmed at both ends. |
| The cue is chosen by **intent**, asked of the model itself off the record | A knot is one bit ("lost here"); what the reader needs depends on what they knotted. Before untying, `Context.probe` feeds a short multiple-choice question (A meaning / B derivation / C reason / D simpler), reads the four letters' logits, then rewinds: one forward call (~1 token of cost here), and nothing enters the answer. Each intent maps to a cue in the answer's own voice. Still stuck → "Put even more simply". |
| Strands stop at a sentence end or blank line, never inside an equation or on a "2." list marker, and may open with a blank line | Derivations put display math on its own lines. |
| Decoding stays greedy (deterministic) | Same context, same output: reproducible ablations. Variety for a repeated knot comes from the "simpler" cue, not from randomness. Sampling becomes a knob if we want it. |
| Markdown + math painted onto the token spans (`markdown.js`), not rendered by a library | Every token must stay its own clickable span for knots. The current block is repainted per token: markers hidden, classes applied; KaTeX typesets closed `\( \)`, `\[ \]`, `$$ $$`. Clicking an equation knots all of it. Lists and tables stay as source. |
| Sampling (temperature) as a knob | Later. Greedy until then. |
| Word-knot unties always hang under the line | A word's explanation can't stand in for its line, so replace mode only applies to line knots. |
| Explanations nest at most 1–2 levels | Avoid over-branching. |
| Generalization | Methods (cache truncation, attention bias, look-ahead, surprisal) carry over to any open decoder-only transformer. Steering vectors are per-model: re-derive them (minutes). |
| Closed models later via a "sidecar" | Claude writes; a local model reads along for surprisal and look-ahead. Steering falls back to prompting there. |

## Ideas
| Idea | Status |
|---|---|
| KV-cache rewind at the knot | phase 1–2 |
| Reading-speed calibration + knob, auto speed from surprisal | phase 2–3 |
| **Look-ahead check**: if unread buffered text attends strongly to the knot, it is about to be explained. Highlight it instead of rewinding. Turns "it gets explained later anyway" into a feature. | phase 4 (favourite) |
| **Attention boost** on knot tokens (bias on their attention scores), the "where" signal with zero prompt tokens | phase 5 |
| **Steering vector** "explain simply", contrastive activations (CAA-style), the "what" signal | phase 6 |
| **Erase the untie from the main cache** after it's understood; continue with only a "reader now knows X" vector, so the answer doesn't stay biased toward the knot | phase 6 |
| Predict knots before they're tied (from surprisal or attention) and pre-generate unties | later |
| Dependency-aware reuse: keep later text that didn't depend on the knot, recompute selectively | deprioritized: hard to tell which later text depends on the knot |
| Activation steering as a research angle on its own | later |
| Distribution via llama.cpp (C++) | later, for reach |

## Ablations
- Untie placement: **under the line** vs **replacing the line**.
- Knot granularity: **whole line** vs **selected words**.
- Untie trigger: connective only / attention boost only / steering only / boost + steering / boost + steering + connective / plain prompt ("user didn't understand X"), the baseline we want to beat.
- Attention boost: bias strength, which layers or heads, all heads vs a subset (PASTA-style head selection).
- Steering vector: layer, strength, how many tokens it stays on after an untie.
- After an untie: keep it in the main cache vs erase it + steering vector. Measure bias toward the knot topic.
- Look-ahead check: threshold, buffer size (0 / 1 sentence / 1 paragraph), attention-mass vs similarity score. Measure precision: was it really explained ahead?
- Speed: manual vs calibrated vs auto (surprisal); surprisal-to-delay mapping (linear vs clipped).
- Token waste: tokens generated but never shown, per knot, at each buffer size.
- Model size: 1.5B vs ~4B vs 8B (4-bit). Do the same vectors and thresholds hold up?

## Prior work (Lacuna search, 2026-11-29; keyword search, not exhaustive)
- Prompt highlighting via attention: PASTA (ICLR 2024), Spectral Attention Steering (ICLR 2026), Prism-Δ (COLM 2026).
- Context erasing without recompute: KVEraser (MemFM @ ICML 2026).
- Activation steering: Activation Engineering (2023), Contrastive Activation Addition (ACL 2024), conditional steering (ICLR 2025).
- Personalized steering vectors: SteerX, Steerable Chatbots, bi-directional preference optimization.
- KV reuse: KVLink, ProphetKV, RelaxKV, CacheBlend-style selective recomputation.
- HCI: TraceMind (predicting user uptake during co-generation), HIPPO (interactive chain-of-thought), "Modeling Cognitive Load in Interactive Text Generation" (a research direction on Lacuna).
- Reading: "Text difficulty modulates the surprisal effect in self-paced reading" (2026).

**Gap:** reader-triggered, mid-generation intervention on model internals (where + what + look-ahead). Each piece exists; the combination doesn't seem to.

## Findings
- **2026-11-29, speed:** a 1.5B fp16 model runs at about 13 tok/s raw on the RTX 5070 Ti laptop, about 9 tok/s through the session loop. The GPU does about 9 ms of work per token; the remaining ~70 ms is CPU kernel-launch overhead (~1,500 launches at ~20 µs on Windows). That's still above reading speed (250 wpm ≈ 6–7 tok/s). Consequences:
  - a 3B model should cost about the same, so try Qwen2.5-3B-Instruct for better answers;
  - CUDA graphs (`torch.compile` + static cache, needs Triton) is the speed fix if we need it.
- **Windows:** `queue.get(timeout=0.002)` waits ~15 ms; `time.sleep` is accurate. The worker loop uses `get_nowait` + `sleep`.
- **Decoding:** per-token decode broke characters that span tokens (’ became �). Fix: decode the unfinished run of tokens and show "" until the character completes.
- **Untie stop rule (v1):** the first sentence end, a bare line break, or 80 tokens. "In other words," produces a readable one-sentence paraphrase on Qwen 1.5B.
- **2026-11-29, cues (Qwen 1.5B, "explain ascites", knot "abdominal" → "abdomen" → "abdomen"):**
  - `In other words,` gave the same sentence three times ("it's excess fluid buildup in the abdomen").
  - `Here, "X" means` explained each word properly.
  - With `Put even more simply,` on the repeat: "the belly, while 'abdominal' refers to something related to the belly."
  - A `("X":` gloss format made the model switch to Chinese: avoid it.
- **2026-11-29, intent probe (Qwen 1.5B, 7 hand-made knots):**
  - (b/2a)² in a derivation → derivation, 0.99.
  - "abdominal" → meaning, 0.69.
  - A whole sentence → simpler, 0.79.
  - A proof step → reason, 0.52.
  - Short phrases mostly → simpler.
  - Sensible, but needs a labelled set to measure properly (ablation: probe vs fixed cue vs character-count rule).
- **2026-11-29, (b/2a)² knot in the browser:** gave "Here is how we get (b/2a)²:" and then (b/2a)² = b²/4a². The mechanism is right, the content is thin: the 1.5B model shows the squaring, not "half of b/a". Model size is the next lever.
- **Bug (fixed):** cleaning up knotted words stripped the `)` of `\)` and left an open equation in the strand.
- **Replace mode:** the untie starts lowercase after the hidden cue ("it's like…"). Cosmetic, left for now.

## Phases
1. Core loop + rewind (`engine.py`): done
2. End-to-end app: streaming, speed knob + calibration, tie knots, both untie modes: done, needs a hands-on try in the browser
3. Auto speed (surprisal)
4. Look-ahead check
5. Attention boost
6. Steering vector + erase-after-untie
7. Closed-model mode (Claude + local sidecar)
