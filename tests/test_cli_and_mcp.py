"""End to end through the CLI, and the stdio MCP server as a client would spawn it."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"


def _cli(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "priorsearch", "--root", str(root), *args],
        capture_output=True,
        encoding="utf-8",
        timeout=120,
        check=False,
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
    )


def test_cli_flow(repo: Path, tmp_path: Path) -> None:
    assert _cli(repo, "init").returncode == 1  # settings file exists: never overwritten
    indexed = _cli(repo, "index")
    assert indexed.returncode == 0, indexed.stderr
    found = _cli(repo, "search", "soil moisture sensor", "--json")
    assert found.returncode == 0, found.stderr
    assert json.loads(found.stdout)["topics"][0]["topic"] == "soil_moisture"
    proposal = tmp_path / "p.json"
    assert (
        _cli(repo, "new", "soil-retry", "--hypothesis", "soil moisture sensor", "--output", str(proposal)).returncode
        == 0
    )
    checked = _cli(repo, "check", "--proposal", str(proposal), "--offline")
    assert checked.returncode == 0, checked.stderr
    folder = Path(json.loads(checked.stdout)["report_directory"])
    assert (folder / "report.md").read_text(encoding="utf-8").startswith("# Prior-work check: soil-retry")
    claims_in = tmp_path / "c.json"
    claims_in.write_text(json.dumps({"claims": [{"claim": "a 1.5", "source_id": "s", "source_text": "1.4"}]}))
    out = tmp_path / "out.json"
    assert _cli(repo, "claims", "--input", str(claims_in), "--output", str(out)).returncode == 0
    assert json.loads(out.read_text())["summary"]["figure_missing"] == 1
    assert _cli(repo, "claims", "--input", str(claims_in), "--output", str(out)).returncode == 1


def test_init_writes_the_example(tmp_path: Path) -> None:
    assert _cli(tmp_path, "init").returncode == 0
    assert "[index]" in (tmp_path / "priorsearch.toml").read_text(encoding="utf-8")


def test_stdio_mcp_server(repo: Path) -> None:
    mcp = pytest.importorskip("mcp")
    from mcp.client.stdio import StdioServerParameters, stdio_client

    assert _cli(repo, "index").returncode == 0
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "priorsearch", "--root", str(repo), "serve", "--stdio"],
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
    )

    async def call():
        async with stdio_client(params) as (read, write), mcp.ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            result = await session.call_tool("prior_search", {"query": "caffeine reaction time"})
            empty = await session.call_tool("prior_search", {"query": "   "})
            too_many = await session.call_tool("prior_search", {"query": "x", "k_files": 999})
            return tools, result, empty, too_many

    tools, result, empty, too_many = asyncio.run(asyncio.wait_for(call(), timeout=60))
    assert [t.name for t in tools] == ["prior_search"]
    tool = tools[0]
    assert tool.annotations.read_only_hint and tool.annotations.open_world_hint is False
    assert {"topics", "files", "keyword"} <= set(tool.output_schema["properties"])
    assert tool.input_schema["properties"]["k_files"]["maximum"] == 50
    assert not result.is_error
    assert result.structured_content["topics"][0]["topic"] == "reaction_time"
    assert json.loads(result.content[0].text) == result.structured_content  # text for clients without schemas
    assert empty.is_error and "characters" in empty.content[0].text  # the model sees why, not a bare crash
    assert too_many.is_error
