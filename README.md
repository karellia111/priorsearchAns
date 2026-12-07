# priorsearch

<!-- mcp-name: io.github.karellia111/priorsearch -->

A Model Context Protocol server and command-line tool that searches a repository's research records
(notes, experiment logs, result write-ups and code) for earlier work that overlaps a new idea. Use it
before starting an experiment to check whether the same thing was already tried.

The index and the embedding model run locally. The only network access is the model download on
first use and, in the optional review workflow, Crossref queries that you supply.

Results are a reading list, not a verdict: the research folders and files most likely to overlap,
ranked by similarity. Scores are not calibrated, so open the originals before deciding.

Requires Python 3.11 or newer and MCP Python SDK 2.x (`mcp>=2.3,<3`).

## Example

```
$ priorsearch search "비 온 뒤 토양 수분 센서 보정"
## topics
  0.669  soil_moisture  (research/soil_moisture)
  0.408  research  (research)

## files
  0.709  research/soil_moisture/NOTES.md:1-2  [doc]
         # Soil moisture Sensor drift after rain; recalibrate with a dry reference.
  0.574  logs/attempts.jsonl:1-1  [attempt]
         {"topic": "soil_moisture", "note": "dry reference recalibration tried"}
```

The query is Korean ("soil moisture sensor calibration after rain"). The matches are an English note
and a JSONL log line. Output is from a small sample repository with the default model.

## How results are ranked

Each search returns three lists:

- `topics`: research folders. Each folder is embedded as one document built from its README, notes,
  result files and module docstrings. Which folders count as topics is set by `[topics] roots`.
- `files`: the best-matching chunk of each file, by embedding cosine similarity.
- `keyword`: SQLite FTS5 (BM25) matches, for exact names such as function or dataset names.

Files listed under `[index] lines`, such as JSONL experiment logs, are indexed one line per record.
The default model, BAAI/bge-m3, is multilingual, so a query in one language can match notes written
in another.

### Tools

- `prior_search` - Finds prior work in the repository that may already cover a hypothesis.
    - `query` (string, required): The idea or hypothesis in plain words, in any language. 1 to 4,000 characters.
    - `k_topics` (integer, optional): Number of research folders to return, 0 to 50 (default: 10)
    - `k_files` (integer, optional): Number of files to return, 0 to 50 (default: 10)
    - `k_keyword` (integer, optional): Number of keyword hits to return, 0 to 50 (default: 10)
    - Returns: an object with `query`, `topics`, `files`, `keyword` and `note`. Each topic has `topic`,
      `dirs` and `score`. Each file or keyword hit has `path`, `lines`, `kind`, `score` and `excerpt`.
      The tool declares an output schema, and results are sent both as structured content and as JSON text.
    - Annotations: `readOnlyHint: true`, `idempotentHint: true`, `openWorldHint: false`

Input outside these limits is returned as a tool result with `isError: true` and a message that
describes the problem.

### Transports

- **Streamable HTTP** (default): `priorsearch --root /path/to/repo serve` listens on
  `http://127.0.0.1:8790/mcp`. The process keeps the model in memory. It also serves
  `GET /search?q=...`, which returns the same JSON as the tool, and `GET /health`, which reports the
  indexed root, chunk and topic counts, and the last sync.
- **stdio**: `priorsearch --root /path/to/repo serve --stdio`, started by the client. Logs go to stderr.
  Without `--root`, `serve` searches `$CLAUDE_PROJECT_DIR` when Claude Code sets it, and the current
  folder otherwise.

In both modes the server re-indexes changed files in the background every 15 minutes
(`[service] reindex_seconds`).

If an HTTP service is running on the configured port, `priorsearch search` sends the query to it
instead of loading the model. A service that reports a different repository root is not used.

## Installation

```bash
pip install "priorsearch[model]"
```

From a clone, use `pip install -e ".[model]"`.

The `model` extra installs PyTorch and sentence-transformers. The first `priorsearch index` downloads
the model (4.3 GB for BAAI/bge-m3) and prints the cache location. Set `[model] cache` to change it.

In the repository you want to search:

```bash
priorsearch init                  # writes priorsearch.toml; every key is optional
echo ".priorsearch/" >> .gitignore
priorsearch index                 # embeds new and changed files; safe to re-run, resumes after interruption
priorsearch search "your hypothesis"
```

On an Apple silicon Mac mini using the GPU, the first index of about 32,000 chunks took 36 minutes,
and the running service used about 1.2 GB of memory. Later runs embed only changed files. Indexing
is slower without a GPU; searches remain fast once the model is loaded.

## Configuration

### Claude Code

As a plugin, which starts the server over stdio for the current project (see
[plugin/README.md](https://github.com/karellia111/priorsearchAns/blob/main/plugin/README.md) for first-run setup):

```
/plugin install priorsearch --marketplace karellia111/priorsearchAns
```

Or add the server yourself:

```bash
# HTTP service
claude mcp add --transport http priorsearch http://127.0.0.1:8790/mcp

# stdio
claude mcp add priorsearch -- priorsearch --root /path/to/repo serve --stdio
```

### Codex

In `.codex/config.toml` in the repository (loaded for trusted projects) or `~/.codex/config.toml`:

```toml
[mcp_servers.priorsearch]
command = "priorsearch"
args = ["--root", "/path/to/repo", "serve", "--stdio"]
# or: url = "http://127.0.0.1:8790/mcp"
```

### Antigravity CLI

```bash
agy mcp add priorsearch http://127.0.0.1:8790/mcp
```

Headless runs (`agy -p`) also need the allow rule `mcp(priorsearch/prior_search)`.

### OpenCode

In `opencode.json` (v2 config):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "servers": {
      "priorsearch": {
        "type": "local",
        "command": ["priorsearch", "--root", "/path/to/repo", "serve", "--stdio"]
      }
    }
  }
}
```

### Tested clients

Claude Code (HTTP), Codex CLI (stdio), Antigravity CLI (stdio and HTTP) and the MCP Python SDK
client (stdio). Codex ran the tool without an approval prompt because the tool is marked read-only.
The OpenCode configuration follows the OpenCode documentation and has not been tested.

### priorsearch.toml

Every key is optional. See [`src/priorsearch/example.toml`](https://github.com/karellia111/priorsearchAns/blob/main/src/priorsearch/example.toml) for the
full file with comments.

| Section | Key | Default | Description |
|---|---|---|---|
| `[index]` | `include` | `**/*.md` as `doc`, `**/*.py` as `code` | Files to index. The first matching rule sets the file's kind. |
| | `lines` | none | Files indexed one line per record, such as JSONL logs |
| | `exclude` | `**/*holdout*` | Paths that are never indexed. The default keeps holdout data out of search results. |
| `[topics]` | `roots` | `["*"]` | Folders ranked as topics, for example `["research/*"]` |
| | `spec_glob` | off | Extra documents per topic, for example `docs/{name}_*.md` |
| `[registry]` | `dir` | `experiments` | Where `finish` and `record` write the registry. Commit this folder. |
| `[model]` | `name` | `BAAI/bge-m3` | Any sentence-transformers model. `hash` is a word-hashing encoder for tests only. |
| `[service]` | `port` | `8790` | HTTP service port |

Dot paths (`.git`, `.env`, `.venv`), symlinks, files over 2 MB, and folders such as `node_modules`
are always skipped.

## Review workflow

These commands are optional. They turn a search into a recorded decision.

```bash
priorsearch new my-idea --hypothesis "..." --output proposal.json
priorsearch check --proposal proposal.json --query "other wording" --web-query "english search terms"
# writes .priorsearch/reports/<id>-<hash>/report.md, report.json and review.json
# read the candidates in order (the first five are marked read-first), then fill in review.json
priorsearch finish --report .../report.json --review .../review.json   # writes experiments/<id>/<hash>.json
priorsearch record --previous experiments/<id>/<hash>.json --outcome outcome.json
priorsearch list
```

`check` adds Crossref literature candidates for each `--web-query`. Use `--offline` to skip them.

The registry enforces these rules:

- Every candidate needs a written finding.
- If a cited file changed after the search, the review is stale and is rejected.
- Code alone is not accepted as evidence that a run happened.
- Records are never overwritten. `record` adds a new revision.

`priorsearch claims` checks figures in a write-up against the sources they quote. The input is
`{"claims": [{"claim", "source_id", "source_text"}]}`, and each claim gets one of three results:

- `figure_missing`: a number in the claim does not appear in the source.
- `read`: the claim has no numbers, so the source has to be read.
- `figures_found`: the numbers appear in the source. Their meaning is not checked.

On 2,446 claims from real handoff notes, 5% were marked `figure_missing`.

## Benchmark

`priorsearch bench` measures recall on pairs that you already know overlap. Write one label per line:

```jsonl
{"query": "the idea as you would phrase it", "targets": ["folder_that_already_covers_it"], "exclude": ["notes/where-i-wrote-the-label/"]}
```

```bash
priorsearch bench labels.jsonl    # recall@1,3,5,10,20 for topics, files and keyword
```

On one research repository (about 34,000 chunks, 156 ideas labelled as overlapping earlier work),
the known overlap was in the top 10 topics plus top 10 files for 60% of the ideas. The SQLite FTS
keyword search that priorsearch replaced found 29% in its top 24 results. The labels were made by
the author of this tool on a single repository, so results on other repositories will differ.

## Debugging

Use the [MCP Inspector](https://github.com/modelcontextprotocol/inspector) to call the tool directly:

```bash
npx @modelcontextprotocol/inspector priorsearch --root /path/to/repo serve --stdio
```

## Development

```bash
pip install -e ".[dev]"
ruff check src
```

## License

MIT. See [LICENSE](https://github.com/karellia111/priorsearchAns/blob/main/LICENSE). The default model, BAAI/bge-m3, is MIT-licensed. It is downloaded from
Hugging Face and is not included in this repository.
