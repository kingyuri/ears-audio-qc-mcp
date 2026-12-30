"""The MCP server starts over stdio and exposes its tools (tested with a real client session)."""
import json
import sys

import anyio
import pytest
from conftest import needs_ffmpeg
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

EXPECTED = {"check_setup", "list_profiles", "measure_audio", "analyze_media", "read_report", "apply_fixes",
            "listen_to_media", "find_sound", "compare_voices", "checklist_check", "before_after_check", "find_recording"}


async def _session_run(fn):
    params = StdioServerParameters(command=sys.executable, args=["-m", "ears_audio_qc"])
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            return await fn(s)


def _payload(res):
    sc = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
    if sc:
        return sc.get("result", sc) if set(sc) == {"result"} else sc
    return json.loads(res.content[0].text)


def test_tools_listed():
    async def fn(s):
        return await s.list_tools()
    tools = anyio.run(_session_run, fn)
    names = {t.name for t in tools.tools}
    assert EXPECTED <= names
    ann = {t.name: t.annotations for t in tools.tools}
    def ro(a):
        return getattr(a, "read_only_hint", None) if hasattr(a, "read_only_hint") else getattr(a, "readOnlyHint")
    assert ro(ann["measure_audio"]) is True and ro(ann["find_recording"]) is True
    assert ro(ann["apply_fixes"]) is False


@needs_ffmpeg
def test_measure_tool(clean_wav):
    async def fn(s):
        return await s.call_tool("measure_audio", {"media_path": clean_wav})
    out = _payload(anyio.run(_session_run, fn))
    assert out["ok"] is True and out["status"] == "PASS"


def test_bad_path_is_a_clean_error():
    async def fn(s):
        return await s.call_tool("measure_audio", {"media_path": "/no/such/file.mp4"})
    out = _payload(anyio.run(_session_run, fn))
    assert out["ok"] is False and "not found" in out["error"].lower()


def test_the_new_checks_answer_cleanly_on_a_bad_path():
    async def fn(s):
        return (await s.call_tool("checklist_check", {"media_path": "/no/such/file.mp4", "needs": [{"sound": "a knock"}]}),
                await s.call_tool("before_after_check", {"before_path": "/no/such/a.mp4", "after_path": "/no/such/b.mp4"}),
                await s.call_tool("find_recording", {"media_path": "/no/such/file.mp4",
                                                     "recordings": ["/no/such/click.wav", {"recording": "/no/such/hen.wav",
                                                                                           "pitch": -2, "at": 13.6}]}))
    for res in anyio.run(_session_run, fn):
        out = _payload(res)
        assert out["ok"] is False and "not found" in out["error"].lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
