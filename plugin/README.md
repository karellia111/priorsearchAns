# priorsearch plugin for Claude Code

This plugin adds the priorsearch MCP server to Claude Code. The server searches the research records
in your project (notes, experiment logs, result write-ups and code) for earlier work that overlaps a
new idea, so Claude can check whether an experiment was already tried before you run it again.

Results are a reading list, not a verdict: the research folders and files most likely to overlap,
ranked by similarity. Open the originals before deciding.

## Install

In Claude Code:

```
/plugin install priorsearch --marketplace karellia111/priorsearchAns
```

## Requirements

- [uv](https://docs.astral.sh/uv/), which provides the `uvx` command
- Python 3.11 or newer (uv can install it)
- About 6 GB of free disk space for PyTorch and the default embedding model

## Before first use

The first run downloads PyTorch, sentence-transformers and the embedding model (BAAI/bge-m3, about
4.3 GB), then indexes the project. This takes longer than Claude Code waits for a server to start,
so run it once in a terminal from your project folder:

```bash
uvx --with "priorsearch[model]==0.1.1" priorsearch==0.1.1 init
uvx --with "priorsearch[model]==0.1.1" priorsearch==0.1.1 index
```

`init` writes `priorsearch.toml`, where you choose which files are indexed. The index is stored in
`.priorsearch/` in the project; add that folder to `.gitignore`.

## What it adds

One MCP tool, `prior_search(query, k_topics, k_files, k_keyword)`. It is read-only. It returns the
research folders, files and exact keyword matches that best match the query. The server searches
the current Claude Code project, which Claude Code passes in `CLAUDE_PROJECT_DIR`, and re-indexes
changed files every 15 minutes.

## What it runs, downloads and sends

- Claude Code starts the server with `uvx --with "priorsearch[model]==0.1.1" priorsearch==0.1.1 serve --stdio`.
  uvx downloads the pinned `priorsearch` package and its dependencies from PyPI (`pypi.org`,
  `files.pythonhosted.org`).
- On first use the server downloads the embedding model from Hugging Face (`huggingface.co`). Once
  the model is cached, the server makes no network requests.
- The server reads files in the project folder and writes its index to `.priorsearch/` in that
  folder. It does not modify other files.
- Searches, file contents and the index stay on your machine. The plugin collects no telemetry and
  sends no data to the author or any other service.

## Privacy

priorsearch processes your files locally and does not collect, store or transmit personal data.
The only network requests are the package and model downloads listed above.

## More information

Full documentation, configuration options and the source code:
https://github.com/karellia111/priorsearchAns

## License

MIT
