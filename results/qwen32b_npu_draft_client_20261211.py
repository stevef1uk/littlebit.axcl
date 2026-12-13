#!/usr/bin/env python3
"""Draft interface backed by the isolated AXCL draft line protocol."""

import json


class DraftProxy:
    def __init__(self, probe, proc):
        self.probe = probe
        self.proc = proc
        self._position = 0

    def call(self, text):
        self.probe.send(self.proc, text)
        line = self.probe.until(self.proc, "DRAFT_OK ")
        result = json.loads(line[len("DRAFT_OK "):])
        self._position = result["position"]
        return result["token"]

    def reset(self):
        self.call("RESET")

    def prefill(self, tokens):
        return self.call("PREFILL " + " ".join(map(str, tokens)))

    def decode(self, token):
        return self.call(f"DECODE {token}")

    def select_token(self, token):
        return token

    @property
    def position(self):
        return self._position

    @position.setter
    def position(self, value):
        self.call(f"POSITION {value}")
