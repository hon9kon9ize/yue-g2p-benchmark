"""Contextual Jyutping transcription using the Codex CLI and text input only."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import tempfile

from .G2PModel import G2PModel


PROMPT = """Transcribe each input into standard Hong Kong Cantonese using Jyutping with tones 1-6.
Return exactly one whitespace-separated token per Unicode character, in order. Use - for
punctuation, whitespace, Latin letters and other characters with no Cantonese reading.
Choose one reading in context, including colloquial or classical usage where appropriate.
Each input is an independent text. Preserve every character position. The readings array
must contain one line per input in the same order. Work from the supplied text only.
Do not use tools, files, dictionaries or search. Return only the requested JSON."""
SCHEMA = {
    "type": "object",
    "properties": {"readings": {"type": "array", "items": {"type": "string"}}},
    "required": ["readings"],
    "additionalProperties": False,
}


class CodexJyutpingModel(G2PModel):
    def __init__(self, model="gpt-6.2-astra", effort="high", workers=None):
        self.model = model
        self.effort = effort
        self.workers = int(os.environ.get("YUE_G2P_CODEX_WORKERS", "1")) if workers is None else workers
        status = subprocess.run(["codex", "login", "status"], capture_output=True, text=True, check=True)
        if "Logged in using ChatGPT" not in status.stdout + status.stderr:
            raise RuntimeError("This adapter requires a Codex CLI ChatGPT login.")

    def get_name(self):
        return f"Codex {self.model} ({self.effort})"

    @staticmethod
    def batches(texts):
        batch, characters = [], 0
        for text in texts:
            if batch and (len(batch) >= 28 or characters + len(text) > 320):
                yield batch
                batch, characters = [], 0
            batch.append(text)
            characters += len(text)
        if batch:
            yield batch

    def request(self, texts):
        # A fresh non-project working directory contains no benchmark or reference files.
        payload = [{"text": text, "characters": list(text)} for text in texts]
        prompt = PROMPT + "\n\n" + json.dumps(payload, ensure_ascii=False)
        env = os.environ.copy()
        env.pop("OPENAI_API_KEY", None)
        env.pop("CODEX_API_KEY", None)
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            work = root / "empty"
            work.mkdir()
            schema = root / "schema.json"
            schema.write_text(json.dumps(SCHEMA), encoding="utf-8")
            args = [
                "codex", "exec", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
                "--sandbox", "read-only", "--disable", "apps", "--disable", "plugins",
                "--disable", "shell_tool", "--disable", "unified_exec",
                "-c", "agents.enabled=false", "-c", 'web_search="disabled"',
                "-c", f'model_reasoning_effort="{self.effort}"', "--model", self.model,
                "--output-schema", str(schema), "--json", "--cd", str(work), "-",
            ]
            run = subprocess.run(args, input=prompt, text=True, encoding="utf-8", cwd=work,
                                 env=env, capture_output=True, timeout=600, check=True)
        events = [json.loads(line) for line in run.stdout.splitlines() if line.strip()]
        for event in events:
            if event.get("type") not in {"item.started", "item.completed"}:
                continue
            item = event.get("item", {})
            if item.get("type") in {"agent_message", "reasoning", "plan"}:
                continue
            if item.get("type") == "error" and item.get("message", "").startswith(
                    "Falling back from WebSockets to HTTPS transport."):
                continue
            raise RuntimeError(f"Unexpected Codex item: {item.get('type')}")
        messages = [e["item"]["text"] for e in events if e.get("type") == "item.completed"
                    and e.get("item", {}).get("type") == "agent_message"]
        if not messages or not any(e.get("type") == "turn.completed" for e in events):
            raise RuntimeError("Codex did not complete the turn")
        lines = json.loads(messages[-1])["readings"]
        return lines, events

    def transcribe_batch(self, texts):
        lines, _ = self.request(texts)
        rows = []
        for i, text in enumerate(texts):
            tokens = lines[i].split() if len(lines) == len(texts) else []
            # Retry only unaligned rows. The input and instructions stay identical.
            for _ in range(2):
                if len(tokens) == len(text):
                    break
                candidate, _ = self.request([text])
                tokens = candidate[0].split() if len(candidate) == 1 else []
            if len(tokens) != len(text):
                raise ValueError("A transcription lost character alignment")
            rows.append(tokens)
        return rows

    def _clean_jyutpings(self, tokens):
        from data import jyutping_to_phonemes
        readings = super()._clean_jyutpings(tokens)
        for i, reading in enumerate(readings):
            if reading is not None:
                try:
                    jyutping_to_phonemes(reading)
                except ValueError:
                    readings[i] = None
        return readings

    def _predict(self, texts):
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return [row for batch in pool.map(self.transcribe_batch, self.batches(texts)) for row in batch]
