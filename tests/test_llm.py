from types import SimpleNamespace as NS

import rag.llm as llm_mod
from rag.llm import llm


class FakeClient:
    def __init__(self, content, finish="stop"):
        self.n, self.content, self.finish = 0, content, finish
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        self.n += 1
        assert kw["response_format"]["json_schema"]["strict"] is True
        return NS(usage=NS(prompt_tokens=10, completion_tokens=5),
                  choices=[NS(finish_reason=self.finish, message=NS(content=self.content))])


def test_cache_hit_skips_api(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_mod, "ROOT", tmp_path)
    c = FakeClient('{"a": 1}')
    assert llm("judge", "s", "u", {}, client=c) == ({"a": 1}, {"model": "openai/gpt-oss-120b", "input_tokens": 10,
                                                               "output_tokens": 5, "cached": False})
    out, usage = llm("judge", "s", "u", {}, client=c)
    assert out == {"a": 1} and usage["cached"] and c.n == 1
    llm("judge", "s", "other prompt", {}, client=c)
    assert c.n == 2


def test_truncated_or_bad_json_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_mod, "ROOT", tmp_path)
    c = FakeClient('{"a": ', finish="length")
    assert llm("generator", "s", "u", {}, client=c)[0] is None
    assert llm("generator", "s", "u", {}, client=c)[0] is None and c.n == 2
    assert llm("generator", "s", "u2", {}, client=FakeClient("not json"))[0] is None
