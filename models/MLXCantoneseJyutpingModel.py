"""Text-only CantoneseLLM transcription with constrained greedy decoding on MLX."""
import os
import unicodedata

from .G2PModel import G2PModel


# Spelling inventory from the Linguistic Society of Hong Kong:
# https://lshk.org/jyutping-scheme/
ONSETS = [""] + "b p m f d t n l g k ng h gw kw w z c s j".split()
FINALS = """
i ip it ik im in ing iu yu yut yun u up ut uk um un ung ui e ep et ek em en eng ei eu
eot eon eoi oe oet oek oeng o ot ok on ong oi ou a ap at ak am an ang ai au
aa aap aat aak aam aan aang aai aau
""".split()


def syllable_trie(tokenizer, prefix):
    bodies = {initial + final for initial in ONSETS for final in FINALS}
    bodies.update(["m", "ng", "hm", "hng"])
    trie = {}
    for body in sorted(bodies):
        for tone in "123456":
            syllable = body + tone
            node = trie
            for token in tokenizer.encode(prefix + syllable, add_special_tokens=False):
                node = node.setdefault(token, {})
            node[None] = syllable
    return trie


class MLXCantoneseJyutpingModel(G2PModel):
    def __init__(self, path=None):
        from mlx_lm import load
        self.model, self.tokenizer = load(path or os.environ["YUE_G2P_MLX_MODEL"])
        self.first = syllable_trie(self.tokenizer, "")
        self.following = syllable_trie(self.tokenizer, " ")

    def get_name(self):
        return "CantoneseLLMChat-v1.0-7B (MLX 4-bit, constrained)"

    def _decode(self, prompts, lengths):
        import mlx.core as mx
        from mlx_lm.models.cache import BatchKVCache

        width = max(map(len, prompts))
        padding = [width - len(prompt) for prompt in prompts]
        tokens = mx.array([[self.tokenizer.pad_token_id] * p + seq for seq, p in zip(prompts, padding)])
        cache = [BatchKVCache(padding) for _ in self.model.layers]
        nodes = [self.first] * len(prompts)
        results = [[] for _ in prompts]

        while any(node is not None for node in nodes):
            # This checkpoint has a separate output head. Project only the last state.
            hidden = self.model.model(tokens, cache=cache)[:, -1, :]
            logits = self.model.lm_head(hidden)
            choices = [list(node) if node is not None else [self.tokenizer.eos_token_id] for node in nodes]
            width = max(map(len, choices))
            allowed = mx.array([ids + [ids[0]] * (width - len(ids)) for ids in choices])
            offsets = mx.argmax(mx.take_along_axis(logits, allowed, axis=1), axis=1).tolist()
            chosen = [ids[j] for ids, j in zip(choices, offsets)]
            for i, token in enumerate(chosen):
                if nodes[i] is None:
                    continue
                nodes[i] = nodes[i][token]
                if None in nodes[i]:
                    results[i].append(nodes[i][None])
                    nodes[i] = self.following if len(results[i]) < lengths[i] else None
            tokens = mx.array(chosen)[:, None]
        return results

    def _predict(self, texts):
        predictions = [[None] * len(text) for text in texts]
        pending = []
        for i, text in enumerate(texts):
            positions = [
                j for j, char in enumerate(text) if unicodedata.name(char, "").startswith(
                    ("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH")
                )
            ]
            if not positions:
                continue
            message = "請將以下文字轉寫成香港粵拼（Jyutping）。每個漢字寫一個音節同聲調數字，用空格分隔，略過標點同英文。只寫粵拼。\n" + text
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": message}], tokenize=True, add_generation_prompt=True
            )
            pending.append((i, positions, prompt))

        pending.sort(key=lambda item: len(item[1]))
        for start in range(0, len(pending), 32):
            group = pending[start:start + 32]
            rows = self._decode([item[2] for item in group], [len(item[1]) for item in group])
            for (i, positions, _), readings in zip(group, rows):
                for j, reading in zip(positions, readings):
                    predictions[i][j] = reading
        return predictions
