"""
models.py - the AI models of the chat page's menu, and a call to one of them.

The menu is the short list CHATBOT "menu" of config.py. Models.refresh (at the start and with the page's Refresh button)
asks each company with a key in .env for its model list; a name that is not in that list is not shown, and a company
without a key is hidden. If a list cannot be read, only the CHATBOT model stays.
Another company: a Provider below, its models in CHATBOT "menu" and its key's name in AI_BRAIN key_env.
Settings: Claude gets no temperature (Sonnet 5.6 answers 400 to it, the Haiku 5.5 guide says to leave it out) and
CHATBOT claude_effort where its list says that the model has effort levels; its thinking counts toward max_tokens.
Which model answers changes nothing in the tools, the approval or the limits (chatbot/server.py).

python -m chatbot.models    self-test of the menu's choice (the lists and calls: python -m chatbot.server --test)
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import threading
from typing import Callable, NamedTuple

from pydantic import BaseModel

from agents.core import brain
from config import AI_BRAIN
from config import CHATBOT as SETTINGS
from env import load_env

TEST_PROMPT = 'This is a short connection test. Answer with JSON {"answer": "ok", "tool": "", "args_json": "{}"}.'


class Step(BaseModel):
    """One model answer: a reply (tool empty) or one tool call (args as a JSON object text)."""
    answer: str = ""
    tool: str = ""
    args_json: str = "{}"


def gemini_models(key: str) -> dict[str, bool]:
    """The models of this key that answer with text: name -> False (no effort levels)."""
    from google import genai
    client = genai.Client(api_key=key, http_options={"timeout": int(1000 * SETTINGS["list_timeout_s"])})
    return {m.name.removeprefix("models/"): False for m in client.models.list(config={"page_size": 1000})
            if "generateContent" in (m.supported_actions or [])}


def gemini_llm(key: str, name: str, effort: bool):
    """The LangChain model."""
    return brain.chat_model("gemini", key, SETTINGS["max_tokens"], SETTINGS["timeout_s"], name, SETTINGS["temperature"])


def claude_models(key: str) -> dict[str, bool]:
    """The models of this key that can answer with structured JSON: name -> has effort levels."""
    import anthropic
    client = anthropic.Anthropic(api_key=key, timeout=SETTINGS["list_timeout_s"], max_retries=0)
    can = lambda model, what: bool(model.capabilities and getattr(model.capabilities, what).supported)
    return {m.id: can(m, "effort") for m in client.models.list(limit=1000)
            if m.capabilities is None or can(m, "structured_outputs")}


def claude_llm(key: str, name: str, effort: bool):
    """The LangChain model; effort: with CHATBOT claude_effort."""
    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic(model=name, anthropic_api_key=key, max_tokens=SETTINGS["max_tokens"], max_retries=0,
                         default_request_timeout=SETTINGS["timeout_s"],
                         output_config={"effort": SETTINGS["claude_effort"]} if effort else None)


class Provider(NamedTuple):
    """One company of the menu."""
    label: str
    company: str            # who did not answer, in the page's messages
    limit: str              # what "too many requests" (429) means there
    models: Callable        # key -> {model name: has effort levels}, from the company's own list
    llm: Callable           # (key, model name, has effort levels) -> LangChain chat model with structured output


PROVIDERS = {"gemini": Provider("Gemini", "Google", "free request limit", gemini_models, gemini_llm),
             "claude": Provider("Claude", "Anthropic", "request limit", claude_models, claude_llm)}


def keys() -> dict[str, str]:
    """provider -> its key from .env / the environment (providers without a key are left out)."""
    load_env()
    found = {provider: (os.environ.get(AI_BRAIN["key_env"][provider]) or "").strip() for provider in PROVIDERS}
    return {provider: key for provider, key in found.items() if key}


def model_function(provider: str, key: str, name: str, effort: bool = False):
    """The model as a function prompt text -> {"answer", "tool", "args"}."""
    llm = PROVIDERS[provider].llm(key, name, effort).with_structured_output(Step, method="json_schema")

    def ask(text: str) -> dict:
        step = llm.invoke(text)
        if step is None:
            raise RuntimeError("the model gave no answer in the asked form")
        return {"answer": step.answer, "tool": step.tool, "args": json.loads(step.args_json or "{}")}
    return ask


def newest(names) -> str | None:
    """The name with the highest version (a date in a name is no version)."""
    version = lambda n: [float(v) for v in re.findall(r"\d+(?:\.\d+)?", n) if float(v) < 1000]
    return max(sorted(names), key=version, default=None)


def choice(wanted: list, available: dict[str, bool]) -> list[dict]:
    """The menu entries [{"name", "note", "effort"}] of one company: wanted (CHATBOT "menu") without what is not available."""
    found = [(newest(fnmatch.filter(available, name)), note) for name, note in wanted]
    return [{"name": name, "note": note, "effort": available[name]} for name, note in found if name]


class Models:
    """The menu: per company with a key, the models of CHATBOT "menu" that its list has."""

    def __init__(self, given: dict | None = None, listers: dict | None = None, make=model_function):
        """given: provider -> key (None: from .env); listers (provider -> Provider.models), make: stand-ins in the self-test."""
        self.keys = keys() if given is None else given
        self.listers = listers or {name: provider.models for name, provider in PROVIDERS.items()}
        self.make, self.default = make, (SETTINGS["provider"], SETTINGS["model"])
        self.found, self.unread, self._lock = {}, set(), threading.Lock()

    def refresh(self) -> None:
        """Ask every company with a key for its models. An unreadable list leaves only the config.py model."""
        with self._lock:
            for provider, key in self.keys.items():
                try:
                    self.found[provider] = choice(SETTINGS["menu"].get(provider, []), self.listers[provider](key))
                    self.unread.discard(provider)
                except Exception:                       # the reason may hold the key: it is not kept
                    self.found.pop(provider, None)
                    self.unread.add(provider)

    def shown(self, provider: str) -> list[dict]:
        """The menu entries of a company; the CHATBOT model alone while its list is not read."""
        if provider not in self.found and provider == self.default[0]:
            notes = dict(SETTINGS["menu"].get(provider, []))
            return [{"name": self.default[1], "note": notes.get(self.default[1], ""), "effort": False}]
        return self.found.get(provider, [])

    def find(self, provider: str, name: str) -> dict | None:
        """The menu's entry of a model (also the CHATBOT model if it is not shown), None if there is none."""
        if provider not in self.keys:
            return None
        found = next((m for m in self.shown(provider) if m["name"] == name), None)
        return found or ({"name": name, "note": "", "effort": False} if (provider, name) == self.default else None)

    def function(self, provider: str, name: str):
        """The model as a function (see model_function); None without its key or if it is not in the menu."""
        model = self.find(provider, name)
        return model and self.make(provider, self.keys[provider], name, model["effort"])

    def menu(self) -> list[dict]:
        """[{"provider", "label", "models": [{"name", "note"}], "problem"}], only companies with a key; problem: a grey line."""
        return [{"provider": name, "label": provider.label,
                 "models": [{"name": m["name"], "note": m["note"]} for m in self.shown(name)],
                 "problem": f"{provider.label}: the model list could not be read" if name in self.unread else ""}
                for name, provider in PROVIDERS.items() if name in self.keys]


if __name__ == "__main__":
    listed = dict.fromkeys(["claude-sonnet-4-20250514", "claude-sonnet-5-6", "claude-haiku-4-5-20251001", "claude-sonnet-4-5",
                            "claude-haiku-5-5", "claude-opus-5-6"], True)
    chosen = [m["name"] for m in choice([("claude-haiku-*", "fast"), ("claude-sonnet-*", "stronger")], listed)]
    print(f"newest Haiku and Sonnet: {chosen}")
    assert chosen == ["claude-haiku-5-5", "claude-sonnet-5-6"] and newest([]) is None
    assert choice([("a-2", "x"), ("a-1", "y")], {"a-1": False, "a-3": False}) == [{"name": "a-1", "note": "y", "effort": False}]
    assert (SETTINGS["provider"] in PROVIDERS and SETTINGS["model"] in dict(SETTINGS["menu"][SETTINGS["provider"]])
            and set(SETTINGS["menu"]) <= set(PROVIDERS)), "the default model must be in the menu of config.py"
    print("models.py self-test passed")
