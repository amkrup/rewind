import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REPETITION_PENALTY = 1.1  # Qwen's own default; greedy decoding loops without it


def load(name=MODEL):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map="cuda")
    return tok, model.eval()


def encode_chat(tok, question):
    return tok.apply_chat_template(
        [{"role": "user", "content": question}], add_generation_prompt=True, return_dict=True
    )["input_ids"]


class Context:
    """A token sequence and its KV cache, kept in sync.
    Invariant: the cache holds every id in self.ids, and self.logits predict the next one."""

    def __init__(self, model, ids):
        self.model, self.cache, self.ids = model, DynamicCache(), []
        self.feed(ids)

    @torch.no_grad()
    def feed(self, ids):
        out = self.model(input_ids=torch.tensor([ids], device=self.model.device), past_key_values=self.cache, use_cache=True)
        self.logits = out.logits[0, -1].float()
        self.ids += ids

    def next(self):
        """Greedy-pick the next token, feed it, return (token, surprisal in nats under the raw distribution)."""
        log_probs = torch.log_softmax(self.logits, -1)
        logits = self.logits.clone()
        seen = torch.tensor(self.ids, device=logits.device)
        logits[seen] = torch.where(logits[seen] > 0, logits[seen] / REPETITION_PENALTY, logits[seen] * REPETITION_PENALTY)
        token = int(logits.argmax())
        self.feed([token])
        return token, float(-log_probs[token])

    def probe(self, ids):
        """Logits after `ids`, then forget them: a question asked off the record.
        One forward call, whatever the length, so on this machine it costs about one token."""
        length = len(self.ids)
        self.feed(ids)
        logits = self.logits
        self.rewind(length)
        return logits

    def rewind(self, length):
        """Keep only the first `length` tokens. Costs one token of compute, whatever is dropped."""
        last = self.ids[length - 1]
        self.cache.crop(length - 1 - self.cache.get_seq_length())  # this transformers version: negative = tokens to remove
        self.ids = self.ids[: length - 1]
        self.feed([last])


if __name__ == "__main__":
    tok, model = load()
    prompt = encode_chat(tok, "Explain what a KV cache is in two sentences.")
    P = len(prompt)

    ctx = Context(model, prompt)
    ours = [ctx.next()[0] for _ in range(40)]
    ref = model.generate(torch.tensor([prompt], device=model.device), max_new_tokens=40, do_sample=False)[0, P:].tolist()
    assert ours == ref, f"\nours: {ours}\nref:  {ref}"
    print("1. matches model.generate:", repr(tok.decode(ours)))

    ctx.rewind(P + 20)
    assert ctx.cache.get_seq_length() == len(ctx.ids) == P + 20
    resumed = [ctx.next()[0] for _ in range(20)]
    assert resumed == ours[20:], f"\nresumed: {resumed}\nexpected: {ours[20:]}"
    print("2. rewind + resume reproduces the same tokens")
