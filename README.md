llama-copilot
=============

Simple Python wrapper around `llama-server --fim-qwen-1.5b-default` that makes the
fine-tuned fill-in-the-middle Qwen models from [llama.vim](https://github.com/ggml-org/llama.vim)
easy to run as a local Copilot substitute for Vim or any LSP-capable editor.

## Project goals

- ship a single `llama-copilot` CLI that speaks only in built-in Python libraries;
- manage a self-contained workspace at `~/.llama-copilot` for config, logs, and lock files;
- streamline switching between the 1.5B, 7B, and 30B FIM Qwen models provided by `llama-server`;
- expose lifecycle commands (`start`, `status`, `stop`, `restart`) plus a `-d/--daemonize` flag to run in the background.

## Getting started

1. **Install llama.cpp** with the `llama-server` build artifact available on your `PATH`.
2. **Clone this repository** and install the wrapper once packaging is ready:

   ```bash
   git clone https://github.com/cr8ivecodesmith/llama.cpp-vim-copilot.git
   cd llama.cpp-vim-copilot
   python -m pip install .
   ```

3. **Ensure models are available** under the directory expected by `llama-server`. By default the wrapper launches:

   ```bash
   llama-server --fim-qwen-1.5b-default
   ```

   but you can switch to `--fim-qwen-7b-default` or `--fim-qwen-30b-default` through configuration.

## Command overview

All interaction goes through the `llama-copilot` CLI:

- `llama-copilot start [-d]`: boot the server in foreground (default) or background (`-d`).
- `llama-copilot status`: check whether the managed server process is healthy and listening.
- `llama-copilot stop`: terminate the running server gracefully.
- `llama-copilot restart [-d]`: convenience wrapper around `stop` + `start`.

The CLI keeps a PID/lock file inside the workspace so repeated commands can detect the active process.

## Configuration

On first run the wrapper creates a TOML configuration at `~/.llama-copilot/config.toml`.
Everything is designed to work out-of-the-box, but you can tweak defaults as needed:

```toml
# ~/.llama-copilot/config.toml
[server]
model = "fim-qwen-1.5b-default"
host = "127.0.0.1"
port = 8012

[logging]
level = "info"
```

- `model`: interchangeable among `"fim-qwen-1.5b-default"`, `"fim-qwen-7b-default"`, and `"fim-qwen-30b-default"`.
- `host` / `port`: where the `llama-server` process binds. Editors should target the same endpoint.
- `logging.level`: adjustable verbosity for the wrapper itself; runtime logs live in `~/.llama-copilot/logs/`.

## Workspace layout

```
~/.llama-copilot/
├── config.toml          # persisted settings
├── logs/
│   ├── server.log       # stdout/stderr from llama-server
│   └── wrapper.log      # CLI lifecycle logs
└── run/
    └── llama-vim.pid    # process tracking
```

All files are created with user-only permissions so multiple projects can safely share the same machine.

