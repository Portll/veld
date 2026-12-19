<!-- GENERATED FILE — do not edit by hand.
     Source: `veld --help` (runtime)
     Generator: docs/generators/src/bin/gen-cli-ref.rs
     Regenerate: bash docs/regenerate.sh
     (or, inside docs/generators/, run `cargo run --bin gen-cli-ref`) -->

# CLI reference

Generated from the live output of `veld --help` and `veld <subcommand> --help`. Binary used: `/home/runner/work/veld/veld/target/release/veld`.

## `veld --help`

```text
Veld - Agentic Memory.

One binary for everything: run the server, launch the TUI, serve MCP tools,
manage configuration, and diagnose issues.

Getting started:
  veld init        Set up storage directory, API key, and ONNX runtime
  veld server      Start the HTTP API server on localhost:3030
  veld tui         Launch the terminal dashboard
  veld status      Check if the server is running

Usage: veld <COMMAND>

Commands:
  server          Start the HTTP API server
  tui             Launch the TUI dashboard
  serve           Run as MCP server (stdio transport)
  init            First-time setup — create config, generate API key, download models
  status          Check server health and status
  doctor          Diagnose common issues (storage, ONNX, port, server health)
  spaces          Embedding spaces of one user's corpus, through the running server
  commits         Version-control history as memories, through the running server
  stop            Stop a running veld server by its port
  restart         Restart a veld server the way the monitor does: stop it gracefully, then let its launchd job or supervisor bring it back, else relaunch it from its recipe
  hook            Output Claude Code hook JSON
  claude          Launch Claude Code with the Veld proxy
  version         Print version and build information
  export          Export one user's stores, or every store, to a directory of verified dumps
  import          Import a dump file or export directory into empty targets, verifying each against its trailer
  reseal-journal  One-off: seal intent-log frames and slow-store payloads written before they were encrypted. Stop the server first
  keys            Manage the keyring: recovery codes, device factors, passphrase and key rotation
  migrate         Copy stores from one backend to the other in the same data directory, verified; the source is never modified
  help            Print this message or the help of the given subcommand(s)

Options:
  -h, --help
          Print help (see a summary with '-h')

  -V, --version
          Print version
```

## `veld server`

```text
Start the HTTP API server

Usage: veld server [OPTIONS]

Options:
  -H, --host <HOST>
          Bind address (use 0.0.0.0 for network access) [env: VELD_HOST=] [default: 127.0.0.1]
  -p, --port <PORT>
          Port number to listen on [env: VELD_PORT=] [default: 3030]
  -s, --storage <STORAGE_PATH>
          Storage directory for the selected backend data [env: VELD_MEMORY_PATH=] [default: /home/runner/.local/share/veld]
      --storage-backend <STORAGE_BACKEND>
          Storage engine: `rocksdb` (the default when built in) or `redb` [env: VELD_STORAGE_BACKEND=] [default: rocksdb]
      --production
          Production mode: deny-all CORS fallback, backup auto-enable, and startup safety warnings [env: VELD_ENV=]
      --rate-limit <RATE_LIMIT>
          Rate limit: max requests per second per client (0 = disabled) [env: VELD_RATE_LIMIT=] [default: 4000]
      --max-concurrent <MAX_CONCURRENT>
          Maximum concurrent requests before load shedding [env: VELD_MAX_CONCURRENT=] [default: 200]
      --tls-cert <TLS_CERT>
          PEM certificate chain for the HTTPS listener (with --tls-key and --tls-port) [env: VELD_TLS_CERT=]
      --tls-key <TLS_KEY>
          PEM private key for the HTTPS listener: PKCS#8, RSA or SEC1 [env: VELD_TLS_KEY=]
      --tls-port <TLS_PORT>
          Port of an HTTPS listener serving the same API beside the plain one [env: VELD_TLS_PORT=]
      --tls-host <TLS_HOST>
          Bind address of the HTTPS listener [default: 0.0.0.0] [env: VELD_TLS_HOST=]
      --tls-client-ca <TLS_CLIENT_CA>
          CA a client certificate must chain to on the HTTPS listener (mTLS) [env: VELD_TLS_CLIENT_CA=]
  -h, --help
          Print help
```

## `veld tui`

```text
Launch the TUI dashboard

Usage: veld tui [OPTIONS]

Options:
      --api-url <API_URL>  API URL for the Veld server [env: VELD_SERVER_URL=] [default: http://127.0.0.1:3030]
      --api-key <API_KEY>  API key for authentication [env: VELD_API_KEY] [default: sk-veld-dev-local-testing-key]
  -h, --help               Print help
```

## `veld serve`

```text
Run as MCP server (stdio transport)

Usage: veld serve [OPTIONS]

Options:
      --api-url <API_URL>          API URL for the Veld server [env: VELD_API_URL=] [default: http://127.0.0.1:3030]
      --api-key <API_KEY>          API key for authentication [env: VELD_API_KEY] [default: sk-veld-dev-local-testing-key]
      --user-id <USER_ID>          User ID for Veld operations [env: VELD_USER_ID=] [default: claude-code]
      --mcp-enabled <MCP_ENABLED>  Whether the MCP component is enabled. Set to false to disable `veld serve` centrally (config.toml `mcp = false`, or VELD_MCP_ENABLED=false) [env: VELD_MCP_ENABLED=] [default: true] [possible values: true, false]
  -h, --help                       Print help
```

## `veld init`

```text
First-time setup — create config, generate API key, download models

Usage: veld init

Options:
  -h, --help  Print help
```

## `veld status`

```text
Check server health and status

Usage: veld status [OPTIONS]

Options:
      --api-url <API_URL>  API URL for the Veld server [env: VELD_API_URL=] [default: http://127.0.0.1:3030]
      --api-key <API_KEY>  API key for authentication [env: VELD_API_KEY] [default: sk-veld-dev-local-testing-key]
  -h, --help               Print help
```

## `veld doctor`

```text
Diagnose common issues (storage, ONNX, port, server health)

Usage: veld doctor

Options:
  -h, --help  Print help
```

## `veld hook`

```text
Output Claude Code hook JSON

Usage: veld hook <COMMAND>

Commands:
  session-start  Session start hook - restore context
  prompt         User prompt submit hook - inject relevant context
  commit         Git post-commit hook — store HEAD as a change record (one memory per commit)
  help           Print this message or the help of the given subcommand(s)

Options:
  -h, --help  Print help
```

## `veld claude`

```text
Launch Claude Code with the Veld proxy

Usage: veld claude [OPTIONS] [ARGS]...

Arguments:
  [ARGS]...  Additional arguments to pass to claude

Options:
      --port <PORT>  Port for the Veld server [default: 3030]
  -h, --help         Print help
```

## `veld version`

```text
Print version and build information

Usage: veld version

Options:
  -h, --help  Print help
```

