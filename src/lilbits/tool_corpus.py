"""Open tool-calling conversations for pretraining, in lilbits' chat bytes.

Source: NousResearch/hermes-function-calling-v1 (Apache-2.0), downloaded to $LILBITS_CACHE/hermes_fc_v1
(default ~/.cache/lilbits/hermes_fc_v1): func-calling.json (multi-turn function calling), glaive-function-calling-5k
.json, json-mode-agentic.json and json-mode-singleturn.json (func-calling-singleturn.json repeats the first turns of
func-calling.json and is skipped).

Each conversation becomes the chat bytes of `lilbits.agent_world`: USER 0x01 + (system prompt, blank line) + user
text + END 0x05; an assistant tool call ASSISTANT 0x02 + CALL 0x03 + {"name", "arguments"} JSON + END; the tool's
reply RESULT 0x04 + JSON + END (several calls in one turn are interleaved with their replies, one call per turn as in
agent_world); a plain assistant turn ASSISTANT + text + END. Conversations are joined with a newline; every 20th
conversation (by position, fixed) is held out as the test stream.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

USER, ASSISTANT, CALL, RESULT, END = "\x01", "\x02", "\x03", "\x04", "\x05"
FILES = ("func-calling.json", "glaive-function-calling-5k.json", "json-mode-agentic.json", "json-mode-singleturn.json")
SHA256 = {
    "func-calling.json": "769478035a886678d525d057ea66e3fd1e247f43e35c8d6d7cc866e080b6742b",
    "glaive-function-calling-5k.json": "b98eb3f160359f27ad15018e974ce6db444f566eb5be4aa9e4aa690b34d50832",
    "json-mode-agentic.json": "7343a1ce0b3c1e894978fc15bb79c695a925f835c91a81786bf59e7379eb5da2",
    "json-mode-singleturn.json": "c07b20b7e88afc9cde0cf8c92e50ad150861ba2e35f4c82eb85999aba7182f4a",
}
_TAG = re.compile(r"<(tool_call|tool_response)>\s*(.*?)\s*</\1>", re.S)


def cache_dir() -> Path:
    return Path(os.environ.get("LILBITS_CACHE", Path.home() / ".cache" / "lilbits")) / "hermes_fc_v1"


def _compact(s: str) -> str:
    try:
        return json.dumps(json.loads(s), separators=(",", ":"), ensure_ascii=False)
    except ValueError:
        return s.strip()


def conversation(turns: list[dict]) -> str:
    out, system, pending = [], "", []
    for t in turns:
        role, text = t["from"], t["value"]
        if role == "system":
            system = text.strip() + "\n\n"
        elif role == "human":
            out.append(USER + system + text.strip() + END)
            system = ""
        elif role == "gpt":
            calls = [_compact(m.group(2)) for m in _TAG.finditer(text) if m.group(1) == "tool_call"]
            rest = _TAG.sub("", text).strip()
            if calls:
                pending = [ASSISTANT + (rest if i == 0 else "") + CALL + c + END for i, c in enumerate(calls)]
            else:
                out.append(ASSISTANT + text.strip() + END)
        elif role == "tool":
            replies = [RESULT + _compact(m.group(2)) + END for m in _TAG.finditer(text)] or [RESULT + text + END]
            if len(replies) == len(pending):
                out += [x for pair in zip(pending, replies, strict=True) for x in pair]
            else:
                out += pending + replies
            pending = []
    out += pending
    return "".join(out)


def conversations() -> list[str]:
    import hashlib

    d, convs = cache_dir(), []
    for f in FILES:
        raw = (d / f).read_bytes()
        if hashlib.sha256(raw).hexdigest() != SHA256[f]:
            raise ValueError(f"{d / f}: unexpected SHA-256; re-download from NousResearch/hermes-function-calling-v1")
        convs += [conversation(r["conversations"]) for r in json.loads(raw)]
    return convs


def splits() -> tuple[str, str]:
    """(train text, test text): every 20th conversation is test."""
    convs = conversations()
    train = "\n".join(c for i, c in enumerate(convs) if i % 20)
    return train, "\n".join(c for i, c in enumerate(convs) if not i % 20)
