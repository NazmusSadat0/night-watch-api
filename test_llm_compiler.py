"""The LLM path of the rule compiler.

The compiler calls an LLM when a key is set and falls back to the local compiler when
there is none or when every attempt fails (§1.1, §1.8). These checks mock the API, so they
run without a key and without a network.

Standalone script — no pytest:

    ./.venv/Scripts/python.exe test_llm_compiler.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import compiler  # noqa: E402

RULE_TEXT = (
    "If the customer's SIM was swapped 60 minutes ago or less, then decline it as "
    "an account takeover, freeze the account, and don't check any further rules."
)


def check(suite: "Suite", name: str, condition: bool, detail: str = "") -> None:
    if condition:
        suite.passed += 1
        print(f"PASS  {name}")
    else:
        suite.failed += 1
        suite.failures.append(f"{name}: {detail}")
        print(f"FAIL  {name}")
        if detail:
            print(f"      {detail}")


class Suite:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.failures: list[str] = []

    def report(self) -> int:
        print()
        print("=" * 57)
        print(f"PASS: {self.passed}   FAIL: {self.failed}")
        for failure in self.failures:
            print(f"  - {failure}")
        print("=" * 57)
        return 1 if self.failed else 0


def main() -> int:
    suite = Suite()

    # --- The prompt carries the whole keyword table and the §1.7 conventions.
    prompt = compiler.build_prompt(RULE_TEXT)
    needles = (
        # The keyword table.
        "event.amount",
        "event.customer.home_geo",
        "counterparty.is_new",
        "f.out_count_10m",
        "f.failed_logins_45m",
        "f.mins_since_sim_swap",
        # The operators.
        "is_missing",
        "contains_any",
        "not_in",
        # The conventions.
        "account takeover",
        "freeze the account",
        "don't check any further rules",
        "at least X",
        "X or more",
    )
    missing = [needle for needle in needles if needle not in prompt]
    check(
        suite,
        "the prompt carries the keyword table and the conventions",
        not missing,
        f"missing from the prompt: {missing}",
    )
    check(suite, "the prompt carries the rule text", RULE_TEXT in prompt)

    # --- The LLM answer is used when a key is set.
    original_call = compiler._call_gemini
    original_key = compiler._api_key
    original_cache = compiler._CACHE
    original_env = {
        name: os.environ.get(name)
        for name in ("GEMINI_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY")
    }
    captured: dict[str, object] = {}

    async def fake_gemini(api_key: str, prompt: str, model: str | None = None) -> str:
        captured["key"] = api_key
        captured["prompt"] = prompt
        captured["model"] = model
        return json.dumps(
            {
                "when": {"all": [{"fact": "event.amount", "op": "gte", "value": 50000}]},
                "then": {
                    "decision": "DECLINE",
                    "reason": "ACCOUNT_TAKEOVER",
                    "freeze": True,
                },
                "stop": True,
            }
        )

    def use_only_gemini() -> None:
        os.environ["GEMINI_API_KEY"] = "test-key"
        os.environ.pop("OPENROUTER_API_KEY", None)
        os.environ.pop("GROQ_API_KEY", None)

    try:
        compiler._call_gemini = fake_gemini
        compiler._api_key = lambda: ("gemini", "test-key")
        compiler._CACHE = {}
        use_only_gemini()

        out = asyncio.run(compiler.compile_rule(RULE_TEXT, "R-X"))
        check(
            suite,
            "the LLM answer is used when a key is set",
            out["when"]
            == {"all": [{"fact": "event.amount", "op": "gte", "value": 50000}]},
            repr(out),
        )
        check(suite, "the key is sent", captured.get("key") == "test-key")
        check(suite, "the prompt is sent", captured.get("prompt") == prompt)

        # --- The answer is cached by the text of the rule.
        # The chain races its models, so one compilation may call several of them;
        # what must not happen is a second compilation of the same text.
        calls = {"n": 0}

        async def counting_gemini(api_key: str, prompt: str, model: str | None = None) -> str:
            calls["n"] += 1
            return await fake_gemini(api_key, prompt, model)

        compiler._call_gemini = counting_gemini
        compiler._CACHE = {}
        asyncio.run(compiler.compile_rule(RULE_TEXT, "R-X"))
        after_first = calls["n"]
        asyncio.run(compiler.compile_rule(RULE_TEXT, "R-X"))
        check(
            suite,
            "the answer is cached",
            calls["n"] == after_first,
            f"{after_first} calls, then {calls['n']}",
        )

        # --- An unknown fact is mapped, never a failure.
        async def unknown_fact_gemini(
            api_key: str, prompt: str, model: str | None = None
        ) -> str:
            return json.dumps(
                {
                    "when": {"all": [{"fact": "f.risk_score", "op": "gte", "value": 7}]},
                    "then": {
                        "decision": "HOLD",
                        "reason": "MULE_ACTIVITY",
                        "freeze": False,
                    },
                    "stop": False,
                }
            )

        compiler._call_gemini = unknown_fact_gemini
        compiler._CACHE = {}
        out = asyncio.run(compiler.compile_rule(RULE_TEXT, "R-Y"))
        check(
            suite,
            "an unknown fact becomes the unknown keyword",
            out["when"]["all"][0]["fact"] == compiler.UNKNOWN_FACT,
            repr(out["when"]),
        )

        # --- The chain falls through to the next model when one fails.
        tried: list[str] = []

        async def flaky_gemini(api_key: str, prompt: str, model: str | None = None) -> str:
            tried.append(model or "")
            if len(tried) == 1:
                raise compiler.httpx.HTTPStatusError(
                    "out of capacity",
                    request=compiler.httpx.Request("POST", "https://example.invalid"),
                    response=compiler.httpx.Response(503),
                )
            return await unknown_fact_gemini(api_key, prompt, model)

        compiler._call_gemini = flaky_gemini
        compiler._CACHE = {}
        os.environ.pop("GEMINI_MODEL", None)
        out = asyncio.run(compiler.compile_rule(RULE_TEXT, "R-Z"))
        check(
            suite,
            "a failing model falls through to the next one",
            len(tried) >= 2 and out["when"]["all"][0]["fact"] == compiler.UNKNOWN_FACT,
            f"tried={tried}",
        )

        # --- A failing call falls back to the local compiler.
        async def failing_gemini(api_key: str, prompt: str, model: str | None = None) -> str:
            raise compiler.httpx.HTTPError("the network is down")

        compiler._call_gemini = failing_gemini
        compiler._CACHE = {}
        out = asyncio.run(compiler.compile_rule(RULE_TEXT, "R-Z"))
        check(
            suite,
            "a failing call falls back to the local compiler",
            out["when"] == {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
            repr(out["when"]),
        )

        # --- Without a key the local compiler is used.
        compiler._api_key = lambda: None
        os.environ.pop("GEMINI_API_KEY", None)
        compiler._CACHE = {}
        out = asyncio.run(compiler.compile_rule(RULE_TEXT, "R-W"))
        check(
            suite,
            "without a key the local compiler is used",
            out["when"] == {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
            repr(out["when"]),
        )

        # --- The rules of a ruleset are compiled at the same time.
        calls.clear()

        async def slow_gemini(api_key: str, prompt: str, model: str | None = None) -> str:
            calls["n"] += 1
            await asyncio.sleep(0.2)
            return await unknown_fact_gemini(api_key, prompt, model)

        compiler._call_gemini = slow_gemini
        compiler._api_key = lambda: ("gemini", "test-key")
        use_only_gemini()
        compiler._CACHE = {}

        ruleset = {
            "version": "R-P",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [
                {"id": f"R-{n}", "priority": n, "enabled": True, "text": f"rule number {n}"}
                for n in range(5)
            ],
        }
        started = time.perf_counter()
        out = asyncio.run(compiler.compile_ruleset(ruleset))
        elapsed = time.perf_counter() - started
        check(suite, "every rule is compiled", len(out["rules"]) == 5, repr(len(out["rules"])))
        check(
            suite,
            "the rules are compiled at the same time",
            elapsed < 0.8,
            f"{elapsed:.2f}s for 5 rules of 0.2s each",
        )
    finally:
        compiler._call_gemini = original_call
        compiler._api_key = original_key
        compiler._CACHE = original_cache
        for name, value in original_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    return suite.report()


if __name__ == "__main__":
    sys.exit(main())
