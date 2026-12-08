"""Streaming filter that pulls <<CONTROL>> tags out of an LLM token stream.

The suspect model can prefix its reply with tags such as <<P1>> or <<CONFESS>>.
Tags must never reach text-to-speech, but the stream must not stall either. The
filter passes plain text straight through and only holds back characters while a
possible tag is still open.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

TAG_RE = re.compile(r"<<([A-Z0-9_:]{1,24})>>")
MAX_TAG_LEN = 30


@dataclass
class TagFilter:
    tags: list[str] = field(default_factory=list)
    _buf: str = ""

    def feed(self, chunk: str) -> str:
        """Add a chunk; return the text that is safe to speak now."""
        self._buf += chunk
        out: list[str] = []
        while self._buf:
            start = self._buf.find("<")
            if start == -1:
                out.append(self._buf)
                self._buf = ""
                break
            out.append(self._buf[:start])
            self._buf = self._buf[start:]
            m = TAG_RE.match(self._buf)
            if m:
                self.tags.append(m.group(1))
                self._buf = self._buf[m.end():]
                continue
            # Could this still become a tag? Hold it back until we know.
            if self._could_be_tag(self._buf):
                break
            out.append(self._buf[0])
            self._buf = self._buf[1:]
        return "".join(out)

    def flush(self) -> str:
        rest, self._buf = self._buf, ""
        return rest

    @staticmethod
    def _could_be_tag(s: str) -> bool:
        if len(s) > MAX_TAG_LEN:
            return False
        if s == "<":
            return True
        if not s.startswith("<<"):
            return False
        body = s[2:]
        closing = body.find(">")
        if closing == -1:
            return all(c.isupper() or c.isdigit() or c in "_:" for c in body)
        return body[closing:] == ">"  # waiting for the second '>'

