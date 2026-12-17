//! Unified veld CLI — server, TUI, MCP, hooks, and management commands.
//!
//! Usage:
//!   veld server              - Start the HTTP API server
//!   veld tui                 - Launch the TUI dashboard
//!   veld serve               - Run as MCP server (stdio transport)
//!   veld init                - First-time setup wizard
//!   veld status              - Check server health
//!   veld doctor              - Diagnose common issues
//!   veld restart [--port N]  - Restart a server the way the monitor does
//!   veld hook session-start  - Output session start hook JSON
//!   veld hook prompt <msg>   - Output prompt submit hook JSON
//!   veld hook commit         - Sync the latest git commit into Veld memory
//!   veld commits backfill    - Store a branch's git history, one memory per commit
//!   veld claude [args...]    - Launch Claude Code with Veld memory
//!   veld version             - Print version and build info
//!   veld export / import / migrate - Verified backend migration (ADR 0006)

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use anyhow::Result;
use clap::{Parser, Subcommand};
use rmcp::{
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{
        CallToolResult, ContentBlock, ErrorCode, Implementation, ProtocolVersion,
        ServerCapabilities, ServerInfo,
    },
    schemars, tool, tool_handler, tool_router, ErrorData as McpError, ServerHandler, ServiceExt,
};
use serde::{Deserialize, Serialize};
use std::{borrow::Cow, path::PathBuf, sync::Arc};
use veld::config::StorageBackend;

// =============================================================================
// CLI STRUCTURE
// =============================================================================

const LONG_ABOUT: &str = "\
Veld - Agentic Memory.

One binary for everything: run the server, launch the TUI, serve MCP tools,
manage configuration, and diagnose issues.

Getting started:
  veld init        Set up storage directory, API key, and ONNX runtime
  veld server      Start the HTTP API server on localhost:3030
  veld tui         Launch the terminal dashboard
  veld status      Check if the server is running";

#[derive(Parser)]
#[command(name = "veld")]
#[command(about = "Veld - Agentic Memory")]
#[command(long_about = LONG_ABOUT)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the HTTP API server
    Server {
        /// Bind address (use 0.0.0.0 for network access)
        #[arg(short = 'H', long, env = "VELD_HOST", default_value = "127.0.0.1")]
        host: String,

        /// Port number to listen on
        #[arg(short, long, env = "VELD_PORT", default_value_t = 3030)]
        port: u16,

        /// Storage directory for the selected backend data
        #[arg(
            short,
            long = "storage",
            env = "VELD_MEMORY_PATH",
            default_value_os_t = veld::config::default_storage_path()
        )]
        storage_path: PathBuf,

        /// Storage engine: `rocksdb` (the default when built in) or `redb`
        #[arg(long, env = "VELD_STORAGE_BACKEND", default_value_t = veld::config::default_requested_storage_backend())]
        storage_backend: StorageBackend,

        /// Production mode: deny-all CORS fallback, backup auto-enable, and startup safety warnings
        #[arg(long, env = "VELD_ENV")]
        production: bool,

        /// Rate limit: max requests per second per client (0 = disabled)
        #[arg(long, env = "VELD_RATE_LIMIT", default_value_t = veld::config::RATE_LIMIT_DEFAULT)]
        rate_limit: u64,

        /// Maximum concurrent requests before load shedding
        #[arg(long, env = "VELD_MAX_CONCURRENT", default_value_t = 200)]
        max_concurrent: usize,

        // The --tls-* values are text, not u16 or paths: clap refuses a blank or padded
        // VELD_TLS_* value as either and exits, and a supervisor then respawns it every
        // few seconds. TlsSettings trims them, treats blank as unset and names a bad port.
        /// PEM certificate chain for the HTTPS listener (with --tls-key and --tls-port)
        #[arg(long, env = "VELD_TLS_CERT")]
        tls_cert: Option<String>,

        /// PEM private key for the HTTPS listener: PKCS#8, RSA or SEC1
        #[arg(long, env = "VELD_TLS_KEY")]
        tls_key: Option<String>,

        /// Port of an HTTPS listener serving the same API beside the plain one
        #[arg(long, env = "VELD_TLS_PORT")]
        tls_port: Option<String>,

        /// Bind address of the HTTPS listener [default: 0.0.0.0]
        #[arg(long, env = "VELD_TLS_HOST")]
        tls_host: Option<String>,

        /// CA a client certificate must chain to on the HTTPS listener (mTLS)
        #[arg(long, env = "VELD_TLS_CLIENT_CA")]
        tls_client_ca: Option<String>,
    },

    /// Launch the TUI dashboard
    Tui {
        /// API URL for the Veld server
        #[arg(long, env = "VELD_SERVER_URL", default_value = "http://127.0.0.1:3030")]
        api_url: String,

        /// API key for authentication
        #[arg(
            long,
            env = "VELD_API_KEY",
            hide_env_values = true,
            default_value = "sk-veld-dev-local-testing-key"
        )]
        api_key: String,
    },

    /// Run as MCP server (stdio transport)
    Serve {
        /// API URL for the Veld server
        #[arg(long, env = "VELD_API_URL", default_value = "http://127.0.0.1:3030")]
        api_url: String,

        /// API key for authentication
        #[arg(
            long,
            env = "VELD_API_KEY",
            hide_env_values = true,
            default_value = "sk-veld-dev-local-testing-key"
        )]
        api_key: String,

        /// User ID for Veld operations
        #[arg(long, env = "VELD_USER_ID", default_value = "claude-code")]
        user_id: String,

        /// Whether the MCP component is enabled. Set to false to disable
        /// `veld serve` centrally (config.toml `mcp = false`, or VELD_MCP_ENABLED=false).
        #[arg(
            long = "mcp-enabled",
            env = "VELD_MCP_ENABLED",
            default_value_t = true,
            action = clap::ArgAction::Set
        )]
        mcp_enabled: bool,
    },

    /// First-time setup — create config, generate API key, download models
    Init,

    /// Check server health and status
    Status {
        /// API URL for the Veld server
        #[arg(long, env = "VELD_API_URL", default_value = "http://127.0.0.1:3030")]
        api_url: String,

        /// API key for authentication
        #[arg(
            long,
            env = "VELD_API_KEY",
            hide_env_values = true,
            default_value = "sk-veld-dev-local-testing-key"
        )]
        api_key: String,
    },

    /// Diagnose common issues (storage, ONNX, port, server health)
    Doctor,

    /// Embedding spaces of one user's corpus, through the running server
    Spaces {
        #[command(subcommand)]
        action: SpacesAction,

        /// API URL for the Veld server
        #[arg(long, env = "VELD_API_URL", default_value = "http://127.0.0.1:3030")]
        api_url: String,

        /// API key for authentication
        #[arg(
            long,
            env = "VELD_API_KEY",
            hide_env_values = true,
            default_value = "sk-veld-dev-local-testing-key"
        )]
        api_key: String,

        /// User whose corpus to act on
        #[arg(long, env = "VELD_USER_ID", default_value = "claude-code")]
        user_id: String,
    },

    /// Version-control history as memories, through the running server
    Commits {
        #[command(subcommand)]
        action: CommitsAction,

        /// API URL for the Veld server
        #[arg(
            long,
            global = true,
            env = "VELD_API_URL",
            default_value = "http://127.0.0.1:3030"
        )]
        api_url: String,

        /// API key for authentication
        #[arg(
            long,
            global = true,
            env = "VELD_API_KEY",
            hide_env_values = true,
            default_value = "sk-veld-dev-local-testing-key"
        )]
        api_key: String,

        /// User whose memories receive the commits
        #[arg(
            long,
            global = true,
            env = "VELD_USER_ID",
            default_value = "claude-code"
        )]
        user_id: String,
    },

    /// Stop a running veld server by its port
    Stop {
        /// Port the target server is listening on (e.g. --port 3032)
        #[arg(long)]
        port: u16,
    },

    /// Restart a veld server the way the monitor does: stop it gracefully, then let
    /// its launchd job or supervisor bring it back, else relaunch it from its recipe
    Restart {
        /// Port the server listens on (defaults to the configured port)
        #[arg(
            long,
            env = "VELD_PORT",
            default_value_t = 3030,
            value_parser = clap::value_parser!(u16).range(1..)
        )]
        port: u16,
    },

    /// Output Claude Code hook JSON
    Hook {
        #[command(subcommand)]
        hook_type: HookType,
    },

    /// Launch Claude Code with the Veld proxy
    Claude {
        /// Port for the Veld server
        #[arg(long, default_value = "3030")]
        port: u16,

        /// Additional arguments to pass to claude
        #[arg(trailing_var_arg = true)]
        args: Vec<String>,
    },

    /// Print version and build information
    Version,

    /// Export one user's stores, or every store, to a directory of verified dumps
    Export {
        /// User id, or `all` for every user plus the shared stores
        #[arg(long)]
        user: String,

        /// Directory to write into; must be absent or empty
        #[arg(long)]
        out: PathBuf,

        /// Backend to read (never modified)
        #[arg(long, env = "VELD_STORAGE_BACKEND")]
        backend: StorageBackend,

        /// Write records no decoder accepts, byte for byte, to this directory instead of
        /// failing. They are NOT exported and are reported as quarantined.
        #[arg(long = "quarantine-undecodable")]
        quarantine: Option<PathBuf>,

        /// Data directory
        #[arg(long = "storage", env = "VELD_MEMORY_PATH", default_value_os_t = veld::config::default_storage_path())]
        storage_path: PathBuf,
    },

    /// Import a dump file or export directory into empty targets, verifying each against its trailer
    Import {
        /// A `.veldport` dump, or a directory written by `veld export`
        #[arg(long = "in")]
        input: PathBuf,

        /// Backend to write
        #[arg(long, env = "VELD_STORAGE_BACKEND")]
        backend: StorageBackend,

        /// Data directory
        #[arg(long = "storage", env = "VELD_MEMORY_PATH", default_value_os_t = veld::config::default_storage_path())]
        storage_path: PathBuf,
    },

    /// One-off: seal intent-log frames and slow-store payloads written before they were encrypted. Stop the server first.
    ResealJournal {
        /// Storage backend the tenants use (decides where each store keystore lives)
        #[arg(long, env = "VELD_STORAGE_BACKEND", default_value_t = veld::config::default_requested_storage_backend())]
        backend: StorageBackend,

        /// User id, or `all` for every tenant with an intent log
        #[arg(long, default_value = "all")]
        user: String,

        /// Count the plaintext frames and write nothing
        #[arg(long)]
        dry_run: bool,

        /// Data directory
        #[arg(long = "storage", env = "VELD_MEMORY_PATH", default_value_os_t = veld::config::default_storage_path())]
        storage_path: PathBuf,
    },

    /// Manage the keyring: recovery codes, device factors, passphrase and key rotation
    Keys {
        #[command(subcommand)]
        action: KeysAction,

        /// Data directory
        #[arg(long = "storage", global = true, env = "VELD_MEMORY_PATH", default_value_os_t = veld::config::default_storage_path())]
        storage_path: PathBuf,
    },

    /// Copy stores from one backend to the other in the same data directory, verified; the source is never modified
    Migrate {
        #[arg(long)]
        from: StorageBackend,

        #[arg(long)]
        to: StorageBackend,

        /// User id, or `all` for every user plus the shared stores
        #[arg(long, default_value = "all")]
        user: String,

        /// Report per-unit record counts on both backends and write nothing
        #[arg(long)]
        dry_run: bool,

        /// Write records no decoder accepts, byte for byte, to this directory instead of
        /// refusing. They are NOT migrated and are reported as quarantined.
        #[arg(long = "quarantine-undecodable")]
        quarantine: Option<PathBuf>,

        /// Data directory
        #[arg(long = "storage", env = "VELD_MEMORY_PATH", default_value_os_t = veld::config::default_storage_path())]
        storage_path: PathBuf,
    },
}

/// What opens the keyring for a `veld keys` command: the passphrase by default.
#[derive(clap::Args, Clone, Default)]
struct UnlockArgs {
    /// Unlock with a recovery code (VELD_RECOVERY_CODE, or asked for)
    #[arg(long, conflicts_with_all = ["with_touch_id", "with_passkey"])]
    with_recovery_code: bool,
    /// Unlock with Touch ID: the id of an enrolled Secure Enclave factor (see `status`)
    #[arg(long, value_name = "ID", conflicts_with = "with_passkey")]
    with_touch_id: Option<String>,
    /// Unlock with an enrolled passkey, in the browser
    #[arg(long)]
    with_passkey: bool,
}

/// Secrets come from the named environment variable, or are prompted for on a terminal.
#[derive(Subcommand)]
enum KeysAction {
    /// Show the keyring and every keystore it manages, with their factors (nothing is unsealed)
    Status,
    /// Create the keyring under VELD_MASTER_PASSPHRASE, enrol every keystore in it and issue a recovery code
    Init {
        /// Write the recovery kit to this file (created 0600; never overwritten) instead of printing the code
        #[arg(long)]
        kit: Option<PathBuf>,
        #[arg(long)]
        label: Option<String>,
    },
    /// Issue another recovery code; earlier codes stay valid until revoked
    AddRecoveryCode {
        #[arg(long)]
        kit: Option<PathBuf>,
        #[arg(long)]
        label: Option<String>,
        #[command(flatten)]
        unlock: UnlockArgs,
    },
    /// Enrol Touch ID on this Mac through the veld-enclave helper
    EnrolTouchId {
        #[arg(long)]
        label: Option<String>,
        /// `biometry` (current fingerprints only) or `presence` (Touch ID or the login password)
        #[arg(long, default_value = "biometry")]
        policy: String,
        #[command(flatten)]
        unlock: UnlockArgs,
    },
    /// Enrol a passkey (Touch ID, Face ID, a security key) through the browser
    EnrolPasskey {
        #[arg(long)]
        label: Option<String>,
        #[command(flatten)]
        unlock: UnlockArgs,
    },
    /// Revoke a recovery code or device factor by id (see `status`)
    Revoke {
        id: String,
        #[command(flatten)]
        unlock: UnlockArgs,
    },
    /// Re-wrap the keyring and every keystore under VELD_NEW_MASTER_PASSPHRASE
    RotatePassphrase,
    /// Start a new data-key epoch in every keystore; earlier records stay readable
    RotateDataKeys {
        #[command(flatten)]
        unlock: UnlockArgs,
    },
    /// Replace every master key; recovery codes and device factors are dropped and a new code issued
    RotateMasterKeys {
        #[arg(long)]
        kit: Option<PathBuf>,
        #[arg(long)]
        label: Option<String>,
    },
    /// Lost passphrase: open the keyring with a recovery code, Touch ID or a passkey and re-seal everything under VELD_NEW_MASTER_PASSPHRASE
    Recover {
        /// Where to write the replacement recovery kit when a recovery code was used
        #[arg(long)]
        kit: Option<PathBuf>,
        /// Recover with Touch ID: the id of an enrolled Secure Enclave factor
        #[arg(long, value_name = "ID", conflicts_with = "passkey")]
        touch_id: Option<String>,
        /// Recover with an enrolled passkey, in the browser
        #[arg(long)]
        passkey: bool,
    },
}

#[derive(Subcommand)]
enum SpacesAction {
    /// The spaces the corpus holds, the maps between them, and any migration
    List,
    /// Fit and install the map from one space into another
    Align {
        /// The space queries arrive in, `<model>@<dimension>`
        from: String,
        /// The space they are searched in
        to: String,
    },
    /// Drop a space's kept vectors, index and maps; refused while any memory has only that space
    Retire {
        /// The space to retire, `<model>@<dimension>`
        space: String,
    },
}

const BACKFILL_LONG_ABOUT: &str = "\
Store the git history of a revision as memories, one per commit, oldest first.

Run it inside the repository. Each commit is written through POST /api/upsert
keyed git:<owner/name>:<sha>, the same record `veld hook commit` writes, with
the repository resolved from the origin remote as the Claude Code hook does.

The whole history of the revision is walked unless --since or --max-count
bound it. Merge commits are skipped; the commits a merge brought in are stored.

Git does not record the branch a commit was made on, so every commit is filed
under the branch whose history is being walked: the branch --ref names (the
current branch by default), or the one --branch gives. A tag, a commit id or a
detached HEAD names no branch, so its commits are filed under none unless
--branch is given.

Running it again changes nothing: a commit whose stored content is identical
is skipped. Requests that hit a rate limit or a transient failure are retried
with backoff; a commit that still fails is reported and the run continues.
Progress goes to stderr every 100 commits, then a summary line. The exit
status is non-zero when any commit failed.";

#[derive(Subcommand)]
enum CommitsAction {
    /// Store the history of a revision, one memory per commit, oldest first
    #[command(long_about = BACKFILL_LONG_ABOUT)]
    Backfill {
        /// Revision whose history is walked [default: HEAD, the current branch]
        #[arg(long = "ref", value_name = "REV")]
        reference: Option<String>,

        /// Branch to file every commit under, instead of the branch --ref names
        #[arg(long)]
        branch: Option<String>,

        /// Only commits newer than this date, in any form `git log --since` accepts
        #[arg(long, value_name = "DATE")]
        since: Option<String>,

        /// At most this many commits: the newest N, still sent oldest first
        #[arg(long, value_name = "N")]
        max_count: Option<usize>,

        /// Print each upsert request as one JSON line on stdout and send nothing
        #[arg(long)]
        dry_run: bool,
    },
}

#[derive(Subcommand)]
enum HookType {
    /// Session start hook - restore context
    SessionStart {
        /// API URL for the Veld server
        #[arg(long, env = "VELD_API_URL", default_value = "http://127.0.0.1:3030")]
        api_url: String,

        /// API key for authentication
        #[arg(
            long,
            env = "VELD_API_KEY",
            hide_env_values = true,
            default_value = "sk-veld-dev-local-testing-key"
        )]
        api_key: String,

        /// User ID for Veld operations
        #[arg(long, env = "VELD_USER_ID", default_value = "claude-code")]
        user_id: String,

        /// Project directory (from CLAUDE_PROJECT_DIR)
        #[arg(long, env = "CLAUDE_PROJECT_DIR")]
        project_dir: Option<String>,
    },

    /// User prompt submit hook - inject relevant context
    Prompt {
        /// The user's message
        message: String,

        /// API URL for the Veld server
        #[arg(long, env = "VELD_API_URL", default_value = "http://127.0.0.1:3030")]
        api_url: String,

        /// API key for authentication
        #[arg(
            long,
            env = "VELD_API_KEY",
            hide_env_values = true,
            default_value = "sk-veld-dev-local-testing-key"
        )]
        api_key: String,

        /// User ID for Veld operations
        #[arg(long, env = "VELD_USER_ID", default_value = "claude-code")]
        user_id: String,
    },

    /// Git post-commit hook — store HEAD as a change record (one memory per commit)
    Commit {
        /// API URL for the Veld server
        #[arg(long, env = "VELD_API_URL", default_value = "http://127.0.0.1:3030")]
        api_url: String,

        /// API key for authentication
        #[arg(
            long,
            env = "VELD_API_KEY",
            hide_env_values = true,
            default_value = "sk-veld-dev-local-testing-key"
        )]
        api_key: String,

        /// User ID for Veld operations
        #[arg(long, env = "VELD_USER_ID", default_value = "claude-code")]
        user_id: String,
    },
}

// =============================================================================
// MAIN
// =============================================================================

#[tokio::main]
async fn main() -> Result<()> {
    #[cfg(feature = "fortress")]
    veld::fortress::init();

    // Bridge config.toml (written by `veld init`) into the environment before clap
    // parses `env = ...` args and before ServerConfig/auth read the environment.
    veld::config::load_config_file_into_env();

    let cli = Cli::parse();

    match cli.command {
        // =====================================================================
        // NEW: veld server — start the HTTP API server in-process
        // =====================================================================
        Commands::Server {
            host,
            port,
            storage_path,
            storage_backend,
            production,
            rate_limit,
            max_concurrent,
            tls_cert,
            tls_key,
            tls_port,
            tls_host,
            tls_client_ca,
        } => {
            // server::run() builds its own tokio runtime, so we need to exit
            // the current one first. Drop the async context and call synchronously.
            // Since server::run() is blocking and builds its own runtime, we
            // spawn it in a blocking task and await.
            let result = tokio::task::spawn_blocking(move || {
                veld::server::run(veld::server::ServerRunConfig {
                    host,
                    port,
                    storage_path,
                    storage_backend,
                    production,
                    rate_limit,
                    max_concurrent,
                    tls: veld::config::TlsSettings {
                        cert: tls_cert.map(PathBuf::from),
                        key: tls_key.map(PathBuf::from),
                        port: tls_port,
                        host: tls_host,
                        client_ca: tls_client_ca.map(PathBuf::from),
                    },
                })
            })
            .await?;
            result?;
        }

        // =====================================================================
        // NEW: veld tui — launch the TUI dashboard
        // =====================================================================
        Commands::Tui { api_url, api_key } => {
            handle_tui(&api_url, &api_key)?;
        }

        // =====================================================================
        // EXISTING: veld serve — MCP server
        // =====================================================================
        Commands::Serve {
            api_url,
            api_key,
            user_id,
            mcp_enabled,
        } => {
            if !mcp_enabled {
                eprintln!("Veld MCP component is disabled — not starting `veld serve`.");
                eprintln!("  Enable it with `mcp = true` in config.toml or VELD_MCP_ENABLED=true.");
                return Ok(());
            }

            eprintln!("Starting veld MCP server...");
            eprintln!("  API URL: {}", api_url);
            eprintln!("  User ID: {}", user_id);

            let server = VeldMcpServer::new(api_url, api_key, user_id);
            let service = server.serve(rmcp::transport::stdio()).await?;
            service.waiting().await?;
        }

        // =====================================================================
        // NEW: veld init — first-time setup
        // =====================================================================
        Commands::Init => {
            handle_init()?;
        }

        // =====================================================================
        // NEW: veld status — health check
        // =====================================================================
        Commands::Status { api_url, api_key } => {
            handle_status(&api_url, &api_key)?;
        }

        // The blocking client builds its own runtime, which must not be dropped inside this
        // async context, so the request runs on its own thread (as the hooks do).
        Commands::Spaces {
            action,
            api_url,
            api_key,
            user_id,
        } => {
            std::thread::spawn(move || handle_spaces(action, &api_url, &api_key, &user_id))
                .join()
                .map_err(|_| anyhow::anyhow!("the spaces request panicked"))??;
        }

        // The blocking client must not be dropped inside this async context (see Spaces).
        Commands::Commits {
            action,
            api_url,
            api_key,
            user_id,
        } => {
            std::thread::spawn(move || handle_commits(action, &api_url, &api_key, &user_id))
                .join()
                .map_err(|_| anyhow::anyhow!("the commits command panicked"))??;
        }

        // =====================================================================
        // NEW: veld doctor — diagnostics
        // =====================================================================
        Commands::Doctor => {
            handle_doctor()?;
        }

        // =====================================================================
        // NEW: veld stop — stop a running server by port
        // =====================================================================
        Commands::Stop { port } => {
            handle_stop(port)?;
        }

        // =====================================================================
        // NEW: veld restart — stop a server and bring it back as the monitor does
        // =====================================================================
        Commands::Restart { port } => {
            handle_restart(port).await?;
        }

        // =====================================================================
        // EXISTING: veld hook — Claude Code hooks
        // =====================================================================
        // The hook handlers use reqwest::blocking, which builds its own runtime. Dropping that
        // runtime inside this #[tokio::main] context panics with "Cannot drop a runtime in a
        // context where blocking is not allowed", so each handler runs on its own thread.
        Commands::Hook { hook_type } => match hook_type {
            HookType::SessionStart {
                api_url,
                api_key,
                user_id,
                project_dir,
            } => {
                run_off_runtime(move || {
                    handle_session_start(&api_url, &api_key, &user_id, project_dir.as_deref())
                });
            }

            HookType::Prompt {
                message,
                api_url,
                api_key,
                user_id,
            } => {
                run_off_runtime(move || {
                    handle_prompt_submit(&api_url, &api_key, &user_id, &message)
                });
            }

            HookType::Commit {
                api_url,
                api_key,
                user_id,
            } => {
                run_off_runtime(move || handle_commit(&api_url, &api_key, &user_id));
            }
        },

        // =====================================================================
        // EXISTING: veld claude — launch Claude Code
        // =====================================================================
        Commands::Claude { port, args } => {
            handle_claude_launch(port, args).await?;
        }

        // =====================================================================
        // NEW: veld version — version and build info
        // =====================================================================
        Commands::Version => {
            handle_version();
        }

        Commands::Export {
            user,
            out,
            backend,
            quarantine,
            storage_path,
        } => {
            let scope = veld::storage::migrate::Scope::parse(&user)?;
            let reports = tokio::task::spawn_blocking(move || {
                veld::keyring::install(&storage_path)?;
                veld::storage::migrate::export(
                    &storage_path,
                    backend,
                    &scope,
                    &out,
                    quarantine.as_deref(),
                )
            })
            .await??;
            println!("{}", serde_json::to_string_pretty(&reports)?);
            for r in reports.iter().filter_map(|r| r.quarantine.as_ref()) {
                warn_quarantined(r);
            }
        }

        Commands::Import {
            input,
            backend,
            storage_path,
        } => {
            let reports = tokio::task::spawn_blocking(move || {
                veld::keyring::install(&storage_path)?;
                veld::storage::migrate::import(&storage_path, backend, &input)
            })
            .await??;
            println!("{}", serde_json::to_string_pretty(&reports)?);
        }

        Commands::Keys {
            action,
            storage_path,
        } => {
            let report = tokio::task::spawn_blocking(move || keys(&storage_path, action)).await??;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }

        Commands::ResealJournal {
            backend,
            user,
            dry_run,
            storage_path,
        } => {
            let reports = tokio::task::spawn_blocking(move || {
                veld::keyring::install(&storage_path)?;
                reseal_journals(&storage_path, backend, &user, dry_run)
            })
            .await??;
            println!("{}", serde_json::to_string_pretty(&reports)?);
        }

        Commands::Migrate {
            from,
            to,
            user,
            dry_run,
            quarantine,
            storage_path,
        } => {
            let scope = veld::storage::migrate::Scope::parse(&user)?;
            let report = tokio::task::spawn_blocking(move || {
                veld::keyring::install(&storage_path)?;
                veld::storage::migrate::migrate(
                    &storage_path,
                    from,
                    to,
                    &scope,
                    dry_run,
                    quarantine.as_deref(),
                )
            })
            .await??;
            println!("{}", serde_json::to_string_pretty(&report)?);
            for r in &report.quarantined {
                warn_quarantined(r);
            }
            if dry_run && report.quarantine_requested {
                for u in &report.units {
                    if let Some(n) = u
                        .source
                        .as_ref()
                        .map(|s| s.decode_failures)
                        .filter(|n| *n > 0)
                    {
                        eprintln!("WARNING: {}: {n} undecodable record(s) would be QUARANTINED, not migrated", u.unit);
                    }
                }
            }
            if report.blocked() {
                anyhow::bail!(
                    "dry run: at least one unit is blocked; a real migration would refuse"
                );
            }
        }
    }

    Ok(())
}

fn warn_quarantined(r: &veld::storage::migrate::QuarantineReport) {
    eprintln!(
        "WARNING: {}: {} undecodable record(s) QUARANTINED, not exported: {} (raw bytes in {}, sha256 listing in {})",
        r.unit,
        r.records,
        r.ids.join(", "),
        r.dump.display(),
        r.listing.display()
    );
}

// =============================================================================
// NEW COMMAND HANDLERS
// =============================================================================

fn handle_tui(api_url: &str, api_key: &str) -> Result<()> {
    let exe_path = std::env::current_exe()?;
    let exe_dir = exe_path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("Cannot determine executable directory"))?;

    let tui_name = if cfg!(windows) {
        "veld-tui.exe"
    } else {
        "veld-tui"
    };

    let tui_binary = exe_dir.join(tui_name);

    if !tui_binary.exists() {
        // Try PATH lookup
        let from_path = which_binary(tui_name);
        if let Some(path) = from_path {
            return exec_tui(&path, api_url, api_key);
        }

        eprintln!("Error: veld-tui not found");
        eprintln!();
        eprintln!("  Looked in: {}", exe_dir.display());
        eprintln!("  Also checked: PATH");
        eprintln!();
        eprintln!("  If you intentionally installed the last public Homebrew release:");
        eprintln!("    brew reinstall veld");
        eprintln!("    (Homebrew tracks the public release line, not this unstable branch tip)");
        eprintln!();
        eprintln!("  If installed from GitHub releases:");
        eprintln!("    Download the release archive — it includes veld-tui");
        eprintln!("    Place veld-tui alongside the veld binary");
        std::process::exit(1);
    }

    exec_tui(&tui_binary, api_url, api_key)
}

fn exec_tui(tui_binary: &std::path::Path, api_url: &str, api_key: &str) -> Result<()> {
    let status = std::process::Command::new(tui_binary)
        .env("VELD_SERVER_URL", api_url)
        .env("VELD_API_KEY", api_key)
        .status()?;

    std::process::exit(status.code().unwrap_or(1));
}

fn which_binary(name: &str) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths).find_map(|dir| {
            let full = dir.join(name);
            if full.is_file() {
                Some(full)
            } else {
                None
            }
        })
    })
}

fn handle_init() -> Result<()> {
    eprintln!();
    eprintln!("  Veld Setup");
    eprintln!("  ══════════════════");
    eprintln!();

    // 1. Create storage directory
    let storage = veld::config::default_storage_path();
    std::fs::create_dir_all(&storage)?;
    eprintln!("  ✓ Storage directory: {}", storage.display());

    // 2. Create config directory + generate API key
    let config_dir = config_directory();
    std::fs::create_dir_all(&config_dir)?;

    let config_path = config_dir.join("config.toml");
    if config_path.exists() {
        eprintln!("  ✓ Config exists: {}", config_path.display());
    } else {
        let api_key = generate_api_key();
        let config_content = format!(
            "# Veld Configuration\n\
             # Generated by `veld init`\n\
             \n\
             api_key = \"{api_key}\"\n\
             host = \"127.0.0.1\"\n\
             port = 3030\n\
             # storage = \"{}\"  # Uncomment to override default\n\
             # storage_backend = \"rocksdb\"  # or \"redb\"; the backend the next start serves\n\
             # mcp = true  # Set to false to disable the Veld MCP component (`veld serve`)\n",
            storage.display()
        );
        std::fs::write(&config_path, config_content)?;
        restrict_config_permissions(&config_path);
        eprintln!("  ✓ Config created: {}", config_path.display());
        // The full key was just written to the config file with restricted permissions — that is
        // where the user retrieves it. Printing it here lands it in every captured stderr, shell
        // transcript and CI log this command runs under, so only a recognisable prefix is shown.
        eprintln!(
            "  ✓ API key generated: {}… (full key stored in {})",
            &api_key[..api_key.len().min(8)],
            config_path.display()
        );
    }

    // 3. Pre-download ONNX runtime + embedding model
    eprintln!();
    eprintln!("  Downloading ONNX runtime and embedding model...");
    eprintln!("  (this only happens once, ~40MB total)");
    eprintln!();
    veld::embeddings::minilm::pre_init_ort_runtime(false);
    eprintln!("  ✓ ONNX runtime ready");

    // 4. Print next steps
    eprintln!();
    eprintln!("  ╔═══════════════════════════════════════════╗");
    eprintln!("  ║           Setup complete!                  ║");
    eprintln!("  ╚═══════════════════════════════════════════╝");
    eprintln!();
    eprintln!("  Next steps:");
    eprintln!();
    eprintln!("    veld server        Start the Veld server");
    eprintln!("    veld tui           Launch the TUI dashboard");
    eprintln!("    veld status        Check server health");
    eprintln!();
    eprintln!("  For Claude Code / Cursor:");
    eprintln!();
    eprintln!("    claude mcp add veld -- npx -y @veld/memory-mcp");
    eprintln!();
    eprintln!("  Documentation: https://github.com/Portll/veld");
    eprintln!();

    Ok(())
}

fn handle_spaces(action: SpacesAction, api_url: &str, api_key: &str, user_id: &str) -> Result<()> {
    let client = veld::tls::blocking_http_client_builder()
        .timeout(std::time::Duration::from_secs(600))
        .build()?;
    let response = match &action {
        SpacesAction::List => client
            .get(format!("{api_url}/api/spaces"))
            .query(&[("user_id", user_id)])
            .header("X-API-Key", api_key)
            .send()?,
        SpacesAction::Align { from, to } => client
            .post(format!("{api_url}/api/spaces/align"))
            .header("X-API-Key", api_key)
            .json(&serde_json::json!({"user_id": user_id, "from": from, "to": to}))
            .send()?,
        SpacesAction::Retire { space } => client
            .post(format!("{api_url}/api/spaces/retire"))
            .header("X-API-Key", api_key)
            .json(&serde_json::json!({"user_id": user_id, "space": space}))
            .send()?,
    };
    let status = response.status();
    let body: serde_json::Value = response.json().unwrap_or(serde_json::Value::Null);
    if !status.is_success() {
        anyhow::bail!(
            "{status}: {}",
            body.get("error")
                .and_then(|e| e.get("message").or(Some(e)))
                .map(|e| e.to_string())
                .unwrap_or_else(|| body.to_string())
        );
    }
    println!("{}", serde_json::to_string_pretty(&body)?);
    Ok(())
}

fn handle_status(api_url: &str, api_key: &str) -> Result<()> {
    let client = veld::tls::blocking_http_client_builder()
        .timeout(std::time::Duration::from_secs(3))
        .build()?;

    let resp = client
        .get(format!("{api_url}/health"))
        .header("X-API-Key", api_key)
        .send();

    match resp {
        Ok(r) if r.status().is_success() => {
            let body: serde_json::Value = r.json()?;

            eprintln!();
            eprintln!("  Veld Server: RUNNING");
            eprintln!("  ════════════════════════════");
            eprintln!();

            if let Some(version) = body.get("version").and_then(|v| v.as_str()) {
                eprintln!("  Version:  {}", version);
            }
            if let Some(backend) = body
                .get("effective_storage_backend")
                .and_then(|v| v.as_str())
            {
                eprintln!("  Backend:  {}", backend);
            }
            if let Some(requested) = body
                .get("requested_storage_backend")
                .and_then(|v| v.as_str())
            {
                if body
                    .get("effective_storage_backend")
                    .and_then(|v| v.as_str())
                    != Some(requested)
                {
                    eprintln!("  Requested: {}", requested);
                }
            }
            if let Some(users) = body.get("users_count").and_then(|v| v.as_u64()) {
                eprintln!("  Users:    {}", users);
            }
            if let Some(cache_size) = body.get("users_in_cache").and_then(|v| v.as_u64()) {
                eprintln!("  Cached:   {}", cache_size);
            }

            eprintln!("  URL:      {}", api_url);
            eprintln!();
        }
        Ok(r) => {
            eprintln!("  Server returned: {}", r.status());
            std::process::exit(1);
        }
        Err(_) => {
            eprintln!();
            eprintln!("  Veld Server: NOT RUNNING");
            eprintln!("  ════════════════════════════════");
            eprintln!();
            eprintln!("  Could not connect to {}", api_url);
            eprintln!();
            eprintln!("  Start it with:");
            eprintln!("    veld server");
            eprintln!();
            eprintln!("  Or diagnose with:");
            eprintln!("    veld doctor");
            eprintln!();
            std::process::exit(1);
        }
    }

    Ok(())
}

/// Stop a running veld server listening on `port`.
///
/// Resolves the pid from the instance registry first (and removes that registry
/// file), falling back to an OS port→pid lookup for servers that predate the
/// registry. Termination is graceful on Unix (SIGTERM → the server's shutdown
/// handler deregisters cleanly) and forced on Windows.
fn handle_stop(port: u16) -> Result<()> {
    use std::process::Command;

    // 1) Registry lookup — also lets us clean up the stale registry file.
    let mut pid: Option<u32> = None;
    let dir = veld::instance_registry::instances_dir();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(text) = std::fs::read_to_string(&path) {
                if let Ok(info) =
                    serde_json::from_str::<veld::instance_registry::InstanceInfo>(&text)
                {
                    if info.port == port {
                        pid = Some(info.pid);
                        let _ = std::fs::remove_file(&path); // best-effort cleanup
                        break;
                    }
                }
            }
        }
    }

    // 2) Fallback: ask the OS which pid is listening on the port (covers servers
    //    that predate the registry, e.g. an older :3030 build).
    if pid.is_none() {
        pid = pid_listening_on_port(port);
    }

    let Some(pid) = pid else {
        anyhow::bail!("no veld server found on port {port} (not in the registry, and nothing is listening there)");
    };

    println!("Stopping veld server on port {port} (pid {pid})…");
    let stopped = if cfg!(windows) {
        Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    } else {
        Command::new("kill")
            .arg(pid.to_string())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    };

    if stopped {
        println!("✓ stopped veld on port {port} (pid {pid})");
        Ok(())
    } else {
        anyhow::bail!(
            "failed to terminate pid {pid} (port {port}) — it may need elevated permissions"
        )
    }
}

/// Best-effort: find the pid of the process listening on `127.0.0.1:port`.
#[cfg(windows)]
fn pid_listening_on_port(port: u16) -> Option<u32> {
    let out = std::process::Command::new("netstat")
        .args(["-ano", "-p", "tcp"])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let needle = format!(":{port}");
    for line in text.lines() {
        if !line.contains("LISTENING") {
            continue;
        }
        let cols: Vec<&str> = line.split_whitespace().collect();
        // PROTO  Local-Address  Foreign-Address  State  PID
        if cols.len() >= 5 && cols[1].ends_with(&needle) {
            if let Ok(pid) = cols[cols.len() - 1].parse::<u32>() {
                return Some(pid);
            }
        }
    }
    None
}

#[cfg(not(windows))]
fn pid_listening_on_port(port: u16) -> Option<u32> {
    let out = std::process::Command::new("lsof")
        .args(["-ti", &format!("tcp:{port}"), "-sTCP:LISTEN"])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines()
        .next()
        .and_then(|l| l.trim().parse::<u32>().ok())
}

/// Restart the server on `port` through status-core's `restart_instance`, with the
/// saved launch recipes, `server.env` layer and log path the monitor's Restart uses.
async fn handle_restart(port: u16) -> Result<()> {
    use anyhow::Context as _;

    let instance = veld_status_core::discover_instances()
        .into_iter()
        .find(|i| i.port == port);
    let recipes = veld_status_core::load_launch_recipes()?;
    let base_url = restart_base_url(port, instance.as_ref(), &recipes);
    let mut request = veld_status_core::restart_request(&base_url, instance, &recipes, Vec::new());
    // The new process inherits this one's environment, which now holds config.toml's
    // values: carried over, they would beat the file at every later start.
    if let Some(at_start) = veld::config::veld_env_names_at_start() {
        request.env_remove = bridged_from_config(
            std::env::vars_os().filter_map(|(k, _)| k.into_string().ok()),
            at_start,
        );
    }

    match (&request.instance, &request.recipe) {
        (Some(inst), _) => eprintln!(
            "Stopping veld on port {port} (pid {}) and waiting for it to come back…",
            inst.pid
        ),
        (None, Some(_)) => eprintln!(
            "No veld is registered on port {port}; starting it from the launch recipe saved for {base_url}…"
        ),
        (None, None) => {}
    }

    let outcome = veld_status_core::restart_instance(request)
        .await
        .with_context(|| format!("could not restart veld on port {port}"))?;
    println!("{}", describe_restart(port, &outcome));
    Ok(())
}

/// The base URL a restart of the server on `port` probes: the registry's when one
/// is registered there, else the one a launch recipe for that port was saved under,
/// else loopback.
fn restart_base_url(
    port: u16,
    instance: Option<&veld_status_core::DiscoveredInstance>,
    recipes: &std::collections::BTreeMap<String, veld_status_core::LaunchSpec>,
) -> String {
    if let Some(inst) = instance {
        return inst.base_url.trim_end_matches('/').to_string();
    }
    let loopback = format!("http://127.0.0.1:{port}");
    if recipes.contains_key(&loopback) {
        return loopback;
    }
    let suffix = format!(":{port}");
    recipes
        .keys()
        .find(|k| k.ends_with(&suffix))
        .cloned()
        .unwrap_or(loopback)
}

/// The `VELD_*` names in `current` that the `config.toml` bridge set, i.e. that
/// the process was not started with.
fn bridged_from_config(
    current: impl IntoIterator<Item = String>,
    at_start: &[String],
) -> Vec<String> {
    current
        .into_iter()
        .filter(|k| k.starts_with("VELD_") && !at_start.contains(k))
        .collect()
}

/// One paragraph on how a restart went: what brought the server back, where its
/// output goes, and which of the old process's variables the new one lacks.
fn describe_restart(port: u16, outcome: &veld_status_core::RestartOutcome) -> String {
    let mut text = match (outcome.supervisor.as_deref(), outcome.pid) {
        (Some(job), _) => format!(
            "veld on port {port} is back: launchd started its job {job} again after the graceful stop, with the environment and log its plist sets."
        ),
        (None, None) => format!(
            "veld on port {port} is back: its supervisor (Veld Desktop or another process manager) started it again after the graceful stop, with its own environment and log."
        ),
        (None, Some(pid)) => {
            let recipe = if outcome.recipe_source == "recipe" {
                "the launch recipe saved in the monitor"
            } else {
                "the launch recipe in the instance registry"
            };
            let log = outcome
                .log_path
                .as_deref()
                .map(|p| format!("; its output is appended to {p}"))
                .unwrap_or_default();
            format!("veld on port {port} is back as pid {pid}, relaunched from {recipe}{log}.")
        }
    };
    if !outcome.missing_env.is_empty() {
        text.push_str(&format!(
            " Not carried, so the new process runs without them: {}. Add them to {} to keep them across restarts.",
            outcome.missing_env.join(", "),
            veld_status_core::server_env_path().display()
        ));
    }
    text
}

fn handle_doctor() -> Result<()> {
    eprintln!();
    eprintln!("  Veld Doctor");
    eprintln!("  ═══════════════════");
    eprintln!();

    let mut all_ok = true;

    // 1. Storage directory
    let storage = veld::config::default_storage_path();
    let config = veld::config::ServerConfig::from_env();
    if storage.exists() {
        eprintln!("  ✓ Storage directory exists: {}", storage.display());
    } else {
        match std::fs::create_dir_all(&storage) {
            Ok(()) => {
                eprintln!("  ✓ Storage directory created: {}", storage.display());
                // Clean up — we just tested writability
                let _ = std::fs::remove_dir(&storage);
            }
            Err(e) => {
                eprintln!(
                    "  ✗ Storage directory NOT writable: {} ({})",
                    storage.display(),
                    e
                );
                all_ok = false;
            }
        }
    }

    eprintln!(
        "  ✓ Backend target: {} (runtime: {})",
        config.requested_storage_backend, config.effective_storage_backend
    );

    // 1b. Per-tenant storage sizes
    if storage.is_dir() {
        all_ok &= report_tenant_storage(&storage);
    }

    // 2. Config
    let config_dir = config_directory();
    let config_path = config_dir.join("config.toml");
    if config_path.exists() {
        eprintln!("  ✓ Config file exists: {}", config_path.display());
    } else {
        eprintln!("  ⚠ No config file (run `veld init` to create one)");
    }

    // 3. ONNX runtime
    eprintln!("  … Checking ONNX runtime");
    veld::embeddings::minilm::pre_init_ort_runtime(false);
    eprintln!("  ✓ ONNX runtime loads OK");

    // 4. Port availability
    let port: u16 = std::env::var("VELD_PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3030);

    let addr = format!("127.0.0.1:{port}");
    match std::net::TcpListener::bind(&addr) {
        Ok(_listener) => {
            eprintln!("  ✓ Port {port} is available");
        }
        Err(_) => {
            // Port in use — could be our server or something else
            eprintln!("  ⚠ Port {port} is in use");
        }
    }

    // 5. Embedding spaces, from each tenant's registry: the store is not opened to ask.
    if !doctor_embedding_spaces(&storage) {
        all_ok = false;
    }

    // 6. Server health (if running)
    let client = veld::tls::blocking_http_client_builder()
        .timeout(std::time::Duration::from_secs(2))
        .build()?;

    match client.get(format!("http://127.0.0.1:{port}/health")).send() {
        Ok(r) if r.status().is_success() => {
            let body: serde_json::Value = r.json().unwrap_or_default();
            let version = body
                .get("version")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            eprintln!("  ✓ Server is running (v{version})");
        }
        Ok(r) => {
            eprintln!("  ⚠ Port {port} responds but returned {}", r.status());
            all_ok = false;
        }
        Err(_) => {
            eprintln!("  ⚠ Server is not running on port {port}");
        }
    }

    // Summary
    eprintln!();
    if all_ok {
        eprintln!("  All checks passed.");
    } else {
        eprintln!("  Some issues found. Run `veld init` to fix setup issues.");
    }
    eprintln!();

    Ok(())
}

/// One line per tenant whose corpus holds a vector no index here can serve: stored in a space an
/// index refused, or waiting in the backlog. False when any tenant's registry does not parse.
fn doctor_embedding_spaces(storage: &std::path::Path) -> bool {
    use veld::embeddings::space::SpaceRegistry;
    let Ok(entries) = std::fs::read_dir(storage) else {
        return true;
    };
    let mut tenants = 0usize;
    let mut ok = true;
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    for dir in dirs {
        let tenant = dir
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        match SpaceRegistry::read(&dir) {
            Ok(Some(registry)) => {
                tenants += 1;
                let waiting: usize = registry.spaces.iter().map(|s| s.backlog).sum();
                let stranded: Vec<String> = registry
                    .spaces
                    .iter()
                    .filter(|s| s.stranded > 0)
                    .map(|s| format!("{} in {}", s.stranded, s.id))
                    .collect();
                if waiting > 0 || !stranded.is_empty() {
                    eprintln!(
                        "  ⚠ {tenant}: index {} — {waiting} waiting for a vector{}",
                        registry.index_space,
                        if stranded.is_empty() {
                            String::new()
                        } else {
                            format!("; stored in a refused space: {}", stranded.join(", "))
                        }
                    );
                }
            }
            Ok(None) => {}
            Err(e) => {
                eprintln!("  ✗ {tenant}: {e}");
                ok = false;
            }
        }
    }
    if tenants > 0 {
        eprintln!("  ✓ Embedding space registries read for {tenants} tenant(s)");
    }
    ok
}

/// Tenant entries `veld doctor` sizes, in report order.
const TENANT_DOCTOR_ENTRIES: [&str; 6] = [
    "projection_checkpoints.bin.sidedata",
    "intent.log",
    "slow_store.db-wal",
    "graph",
    "storage",
    "slow_store.db",
];

/// Remedy line when `entry` at `bytes` is past its warning threshold.
fn tenant_size_warning(entry: &str, bytes: u64) -> Option<&'static str> {
    const MIB: u64 = 1024 * 1024;
    match entry {
        "projection_checkpoints.bin.sidedata" if bytes > 256 * MIB => {
            Some("restart the server so the new side-data compaction runs")
        }
        "slow_store.db-wal" if bytes > 128 * MIB => {
            Some("a passive checkpoint runs after the next slow-store mirror rebuild")
        }
        "intent.log" if bytes > 1024 * MIB => Some(
            "the head should seal into segments at VELD_INTENT_LOG_SEGMENT_MB (256 MiB unless set); \
             check it is not 0, and restart so a build that rotates opens the log",
        ),
        _ => None,
    }
}

fn format_bytes(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KiB", "MiB", "GiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

/// Size of a file, or of a directory tree. Symlinks are not followed and
/// unreadable entries count as zero: this is a diagnostic, not an audit.
fn path_size_bytes(path: &std::path::Path) -> Option<u64> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    if meta.is_file() {
        return Some(meta.len());
    }
    if !meta.is_dir() {
        return Some(0);
    }
    let mut total = 0;
    for entry in std::fs::read_dir(path).ok()?.flatten() {
        total += path_size_bytes(&entry.path()).unwrap_or(0);
    }
    Some(total)
}

/// Print per-tenant store sizes. Returns false when any threshold is exceeded.
fn report_tenant_storage(storage: &std::path::Path) -> bool {
    let Ok(read_dir) = std::fs::read_dir(storage) else {
        return true;
    };
    let mut tenants: Vec<std::path::PathBuf> = read_dir
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    tenants.sort();

    let mut ok = true;
    for tenant in tenants {
        let sizes: Vec<(&str, u64)> = TENANT_DOCTOR_ENTRIES
            .iter()
            .filter_map(|name| path_size_bytes(&tenant.join(name)).map(|b| (*name, b)))
            .collect();
        if sizes.is_empty() {
            continue;
        }
        let label = tenant
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        eprintln!("  … Tenant {label}");
        for (name, bytes) in sizes {
            match tenant_size_warning(name, bytes) {
                Some(remedy) => {
                    eprintln!("    ⚠ {name}: {} — {remedy}", format_bytes(bytes));
                    ok = false;
                }
                None => eprintln!("    ✓ {name}: {}", format_bytes(bytes)),
            }
        }
        if let Ok(segments) = veld::intent_log::sealed_segments(&tenant.join("intent.log")) {
            if !segments.is_empty() {
                let bytes: u64 = segments
                    .iter()
                    .filter_map(|s| std::fs::metadata(&s.path).ok())
                    .map(|m| m.len())
                    .sum();
                eprintln!(
                    "    ✓ intent.log sealed segments: {} ({})",
                    segments.len(),
                    format_bytes(bytes)
                );
            }
        }
    }
    ok
}

fn handle_version() {
    eprintln!("veld {}", env!("VELD_VERSION_FULL"));
    eprintln!("  Platform: {}", std::env::consts::OS);
    eprintln!("  Arch:     {}", std::env::consts::ARCH);
    eprintln!(
        "  Target backend: {}",
        veld::config::default_requested_storage_backend()
    );
    eprintln!(
        "  Runtime backend: {}",
        veld::config::effective_storage_backend_for_current_build(
            veld::config::default_requested_storage_backend()
        )
    );
    eprintln!("  License:  Veld Evaluation Licence (see LICENSING.md)");
    eprintln!("  Repo:     https://github.com/Portll/veld");
}

// =============================================================================
// UTILITY HELPERS
// =============================================================================

fn config_directory() -> PathBuf {
    dirs::config_dir()
        .map(|d| d.join("veld"))
        .unwrap_or_else(|| PathBuf::from(".veld"))
}

fn generate_api_key() -> String {
    // Random 128-bit key. A timestamp-derived key is guessable within the window
    // the user ran `veld init`; this matches auth::default_dev_api_key().
    format!("sk-veld-{}", uuid::Uuid::new_v4().simple())
}

/// Restrict the config file to owner-only access on Unix.
///
/// `config.toml` holds the API key in plaintext; world-readable permissions would
/// expose it to other local users. On Windows the per-user `%APPDATA%` directory is
/// already ACL-scoped to the user, so no action is needed there.
fn restrict_config_permissions(path: &std::path::Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Err(err) = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)) {
            eprintln!(
                "  ⚠ Could not restrict permissions on {}: {err}",
                path.display()
            );
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

// =============================================================================
// API CLIENT
// =============================================================================

/// HTTP client for the veld API (async version for MCP tools)
#[derive(Clone, Debug)]
struct AsyncApiClient {
    client: reqwest::Client,
    base_url: String,
    api_key: String,
    user_id: String,
}

impl AsyncApiClient {
    fn new(base_url: String, api_key: String, user_id: String) -> Self {
        Self {
            client: veld::tls::http_client(),
            base_url,
            api_key,
            user_id,
        }
    }

    async fn post<T: Serialize, R: for<'de> Deserialize<'de>>(
        &self,
        endpoint: &str,
        body: &T,
    ) -> Result<R> {
        let url = format!("{}{endpoint}", self.base_url);
        let resp = self
            .client
            .post(&url)
            .header("Content-Type", "application/json")
            .header("X-API-Key", &self.api_key)
            .json(body)
            .send()
            .await?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!("API error {status}: {text}");
        }

        Ok(resp.json().await?)
    }
}

/// HTTP client for the veld API (blocking version for hooks)
#[derive(Clone, Debug)]
struct BlockingApiClient {
    client: reqwest::blocking::Client,
    base_url: String,
    api_key: String,
}

impl BlockingApiClient {
    fn new(base_url: String, api_key: String) -> Self {
        Self::with_timeout(base_url, api_key, None)
    }

    /// Construct a client with an optional request timeout. Hooks that must not
    /// hang a developer's workflow (e.g. the git post-commit hook) set a timeout.
    fn with_timeout(
        base_url: String,
        api_key: String,
        timeout: Option<std::time::Duration>,
    ) -> Self {
        let mut builder = veld::tls::blocking_http_client_builder();
        if let Some(timeout) = timeout {
            builder = builder.timeout(timeout);
        }
        let client = builder
            .build()
            .unwrap_or_else(|_| veld::tls::blocking_http_client());
        Self {
            client,
            base_url,
            api_key,
        }
    }

    fn post<T: Serialize, R: for<'de> Deserialize<'de>>(
        &self,
        endpoint: &str,
        body: &T,
    ) -> Result<R> {
        let url = format!("{}{endpoint}", self.base_url);
        let resp = self
            .client
            .post(&url)
            .header("Content-Type", "application/json")
            .header("X-API-Key", &self.api_key)
            .json(body)
            .send()?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().unwrap_or_default();
            anyhow::bail!("API error {status}: {text}");
        }

        Ok(resp.json()?)
    }
}

// =============================================================================
// API REQUEST/RESPONSE TYPES
// =============================================================================

#[derive(Serialize)]
struct ProactiveContextRequest {
    user_id: String,
    context: String,
    max_results: u32,
    auto_ingest: bool,
}

#[derive(Deserialize)]
struct ProactiveContextResponse {
    memories: Vec<SurfacedMemory>,
}

// /api/proactive_context names the score `score`; the old `relevance_score` mirror failed to
// deserialise, and the session-start hook discards the error, so it restored no memories at all.
#[derive(Deserialize)]
struct SurfacedMemory {
    id: String,
    #[serde(default)]
    content: String,
    #[serde(default)]
    memory_type: String,
    #[serde(default, alias = "relevance_score")]
    score: f32,
}

#[derive(Serialize)]
struct ListTodosRequest {
    user_id: String,
    status: Vec<String>,
}

#[derive(Deserialize)]
struct ListTodosResponse {
    todos: Vec<Todo>,
}

#[derive(Deserialize)]
struct Todo {
    #[allow(dead_code)]
    id: String,
    content: String,
    status: String,
    priority: Option<String>,
    #[allow(dead_code)]
    project: Option<String>,
}

// The server fills absent fields from serde defaults but rejects an explicit null for a
// non-Option field (RecallRequest.mode and limit, RememberRequest.tags), so None is omitted.
#[derive(Serialize)]
struct RememberRequest {
    user_id: String,
    content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    memory_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tags: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct RememberResponse {
    id: String,
}

#[derive(Serialize)]
struct RecallRequest {
    user_id: String,
    query: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    limit: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mode: Option<String>,
}

#[derive(Deserialize)]
struct RecallResponse {
    memories: Vec<RecalledMemory>,
}

// /api/recall nests the experience and names the score `score`; a flat {content, memory_type,
// similarity} mirror deserialised nothing and the tool reported "error decoding response body".
#[derive(Deserialize)]
struct RecalledMemory {
    id: String,
    experience: RecalledExperience,
    #[serde(default)]
    score: f32,
}

#[derive(Deserialize)]
struct RecalledExperience {
    #[serde(default)]
    content: String,
    #[serde(default)]
    memory_type: String,
    #[serde(default)]
    #[allow(dead_code)]
    tags: Vec<String>,
}

// =============================================================================
// HOOK OUTPUT
// =============================================================================

#[derive(Serialize)]
struct HookOutput {
    #[serde(rename = "hookSpecificOutput")]
    hook_specific_output: HookSpecificOutput,
}

#[derive(Serialize)]
struct HookSpecificOutput {
    #[serde(rename = "hookEventName")]
    hook_event_name: String,
    #[serde(rename = "additionalContext")]
    additional_context: String,
}

/// Run a blocking hook handler on its own thread, off the tokio runtime.
fn run_off_runtime<F: FnOnce() + Send + 'static>(f: F) {
    match std::thread::spawn(f).join() {
        Ok(()) => {}
        Err(e) => std::panic::resume_unwind(e),
    }
}

fn output_hook(event_name: &str, context: &str) {
    let output = HookOutput {
        hook_specific_output: HookSpecificOutput {
            hook_event_name: event_name.to_string(),
            additional_context: context.to_string(),
        },
    };
    println!("{}", serde_json::to_string(&output).unwrap());
}

// =============================================================================
// HOOK HANDLERS
// =============================================================================

fn handle_session_start(api_url: &str, api_key: &str, user_id: &str, project_dir: Option<&str>) {
    let client = BlockingApiClient::new(api_url.to_string(), api_key.to_string());

    let dir_name = project_dir
        .and_then(|p| std::path::Path::new(p).file_name())
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "unknown".to_string());

    // Get proactive context
    let context_result: Result<ProactiveContextResponse> = client.post(
        "/api/proactive_context",
        &ProactiveContextRequest {
            user_id: user_id.to_string(),
            context: format!("Starting session in {dir_name}"),
            max_results: 3,
            auto_ingest: false,
        },
    );

    // Get pending todos
    let todos_result: Result<ListTodosResponse> = client.post(
        "/api/todos",
        &ListTodosRequest {
            user_id: user_id.to_string(),
            status: vec!["todo".to_string(), "in_progress".to_string()],
        },
    );

    // Build context string
    let mut context_parts = vec!["## Veld Memory Context Restored\n".to_string()];

    if let Ok(ctx) = context_result {
        if !ctx.memories.is_empty() {
            context_parts.push("### Relevant Memories:".to_string());
            for mem in ctx.memories.iter().take(3) {
                context_parts.push(format!(
                    "- [{}] {}: {}",
                    mem.memory_type,
                    &mem.id[..8.min(mem.id.len())],
                    mem.content.chars().take(200).collect::<String>()
                ));
            }
            context_parts.push(String::new());
        }
    }

    if let Ok(todos) = todos_result {
        let in_progress: Vec<_> = todos
            .todos
            .iter()
            .filter(|t| t.status == "in_progress")
            .collect();
        let pending: Vec<_> = todos.todos.iter().filter(|t| t.status == "todo").collect();

        if !in_progress.is_empty() || !pending.is_empty() {
            context_parts.push("### Pending Todos:".to_string());

            if !in_progress.is_empty() {
                context_parts.push("**In Progress:**".to_string());
                for todo in in_progress.iter().take(5) {
                    context_parts.push(format!("- ⏳ {}", todo.content));
                }
            }

            if !pending.is_empty() {
                context_parts.push("**Todo:**".to_string());
                for todo in pending.iter().take(5) {
                    let priority = todo.priority.as_deref().unwrap_or("");
                    let prefix = match priority {
                        "urgent" => "🔴",
                        "high" => "🟠",
                        "medium" => "🟡",
                        _ => "⚪",
                    };
                    context_parts.push(format!("- {} {}", prefix, todo.content));
                }
            }
        }
    }

    output_hook("SessionStart", &context_parts.join("\n"));
}

fn handle_prompt_submit(api_url: &str, api_key: &str, user_id: &str, message: &str) {
    let client = BlockingApiClient::new(api_url.to_string(), api_key.to_string());

    // Get proactive context based on user message
    let context_result: Result<ProactiveContextResponse> = client.post(
        "/api/proactive_context",
        &ProactiveContextRequest {
            user_id: user_id.to_string(),
            context: message.to_string(),
            max_results: 5,
            auto_ingest: true,
        },
    );

    let mut context_parts = Vec::new();

    if let Ok(ctx) = context_result {
        if !ctx.memories.is_empty() {
            context_parts.push("## Relevant Memories (auto-surfaced)\n".to_string());
            for mem in ctx.memories.iter() {
                let relevance = (mem.score * 100.0) as u32;
                context_parts.push(format!(
                    "- [{}%] **{}**: {}",
                    relevance,
                    mem.memory_type,
                    mem.content.chars().take(300).collect::<String>()
                ));
            }
        }
    }

    if !context_parts.is_empty() {
        output_hook("UserPromptSubmit", &context_parts.join("\n"));
    } else {
        output_hook("UserPromptSubmit", "");
    }
}

/// Git post-commit hook: store HEAD as a change record through `POST /api/upsert`.
///
/// The commit is keyed `git:<owner/name>:<sha>`, so a hook that fires twice for one commit
/// updates the same memory, and a commit whose stored content is already identical is not
/// written again. A merge commit is skipped, as `veld commits backfill` skips it: the commits
/// it merges are recorded on their own. Never fails the surrounding commit: outside a
/// repository it does nothing and says nothing, and a missing server is reported to stderr
/// and swallowed. Requests use a short timeout and are not retried, so a slow or unreachable
/// server cannot hang the developer's `git commit`.
fn handle_commit(api_url: &str, api_key: &str, user_id: &str) {
    use veld::change_record as cr;

    let dir = std::path::Path::new(".");
    let Ok(commit) = cr::read_commit(dir, "HEAD") else {
        return;
    };
    if commit.is_merge() {
        eprintln!(
            "[veld] Merge commit {} not stored; the commits it merges are stored on their own",
            commit
                .sha
                .get(..cr::SHORT_ID_LEN)
                .unwrap_or(commit.sha.as_str())
        );
        return;
    }
    let Some(repo) = cr::detect_repo(dir) else {
        return;
    };
    let branch = cr::resolve_branch(dir, "HEAD");
    let record = commit.to_change_record(&repo, branch.as_deref());
    let request = cr::build_upsert_request(&record, user_id);

    let client = BlockingApiClient::with_timeout(
        api_url.to_string(),
        api_key.to_string(),
        Some(std::time::Duration::from_secs(10)),
    );
    match sync_change(&client, &request, 1) {
        Ok(outcome) => eprintln!(
            "[veld] Commit {} {} ({})",
            record.short_id(),
            outcome.describe(),
            request.external_id
        ),
        Err(err) => eprintln!(
            "[veld] Commit {} not synced; is the Veld server running? ({err})",
            record.short_id()
        ),
    }
}

// =============================================================================
// CHANGE RECORD SYNC (hook commit, commits backfill)
// =============================================================================

/// How many attempts the backfill gives one request before counting it failed.
const BACKFILL_ATTEMPTS: u32 = 5;
/// Backfill progress is reported to stderr after every this many commits.
const BACKFILL_PROGRESS_EVERY: usize = 100;
/// Per-request timeout for the backfill. An upsert runs NER and keyword extraction before it
/// answers, so it is longer than the hook's.
const BACKFILL_REQUEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// One request attempt that did not succeed.
enum AttemptError {
    /// Worth trying again: no response arrived, or the server said it was busy or briefly
    /// unavailable. `retry_after` is the server's `Retry-After`, when it sent one.
    Retryable {
        reason: String,
        retry_after: Option<std::time::Duration>,
    },
    /// Trying again would fail the same way.
    Fatal(String),
}

/// `POST /api/upsert` acknowledgement (`handlers::remember::UpsertResponse`).
#[derive(Deserialize)]
struct UpsertAck {
    #[serde(default)]
    was_update: bool,
}

/// `GET /api/memory/by-external-id` answer (`handlers::crud::ExternalIdRecord`).
#[derive(Deserialize)]
struct StoredExternalRecord {
    #[serde(default)]
    content_sha256: Option<String>,
    #[serde(default)]
    forgotten: bool,
}

/// What syncing one change record did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SyncOutcome {
    Created,
    Updated,
    /// The stored memory already has these exact bytes, so nothing was sent.
    Unchanged,
    /// The stored memory was forgotten; it is left forgotten rather than written again.
    Forgotten,
}

impl SyncOutcome {
    fn describe(self) -> &'static str {
        match self {
            Self::Created => "stored",
            Self::Updated => "updated",
            Self::Unchanged => "already stored",
            Self::Forgotten => "skipped: its memory was forgotten",
        }
    }
}

impl BlockingApiClient {
    fn health(&self) -> std::result::Result<(), AttemptError> {
        let resp = self
            .client
            .get(format!("{}/health", self.base_url))
            .header("X-API-Key", &self.api_key)
            .send()
            .map_err(transport_failure)?;
        if resp.status().is_success() {
            Ok(())
        } else {
            Err(failure_from_response(resp))
        }
    }

    fn lookup_external_id(
        &self,
        user_id: &str,
        external_id: &str,
    ) -> std::result::Result<Option<StoredExternalRecord>, AttemptError> {
        let resp = self
            .client
            .get(format!("{}/api/memory/by-external-id", self.base_url))
            .query(&[("user_id", user_id), ("external_id", external_id)])
            .header("X-API-Key", &self.api_key)
            .send()
            .map_err(transport_failure)?;
        decode_optional(resp)
    }

    fn upsert_change(
        &self,
        request: &veld::change_record::ChangeUpsertRequest,
    ) -> std::result::Result<UpsertAck, AttemptError> {
        let resp = self
            .client
            .post(format!("{}/api/upsert", self.base_url))
            .header("X-API-Key", &self.api_key)
            .json(request)
            .send()
            .map_err(transport_failure)?;
        decode_optional(resp)?.ok_or_else(|| {
            AttemptError::Fatal("404 Not Found: the server has no /api/upsert route".to_string())
        })
    }
}

/// A request that never got a response. Every such failure (refused connection, timeout,
/// reset) may pass, except a request reqwest could not even build.
fn transport_failure(err: reqwest::Error) -> AttemptError {
    if err.is_builder() {
        AttemptError::Fatal(err.to_string())
    } else {
        AttemptError::Retryable {
            reason: err.to_string(),
            retry_after: None,
        }
    }
}

/// Statuses that mean "not now" rather than "never": request timeout, rate limit, and a
/// gateway or server that is briefly unavailable.
fn is_retryable_status(status: u16) -> bool {
    matches!(status, 408 | 429 | 502 | 503 | 504)
}

fn failure_from_response(resp: reqwest::blocking::Response) -> AttemptError {
    let status = resp.status();
    let retry_after = resp
        .headers()
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok())
        .map(std::time::Duration::from_secs);
    let text: String = resp
        .text()
        .unwrap_or_default()
        .trim()
        .chars()
        .take(300)
        .collect();
    let reason = format!("{status}: {text}");
    if is_retryable_status(status.as_u16()) {
        AttemptError::Retryable {
            reason,
            retry_after,
        }
    } else {
        AttemptError::Fatal(reason)
    }
}

/// A success decoded as `R`, a 404 as `None`, anything else as a classified failure.
fn decode_optional<R: for<'de> Deserialize<'de>>(
    resp: reqwest::blocking::Response,
) -> std::result::Result<Option<R>, AttemptError> {
    let status = resp.status();
    if status == reqwest::StatusCode::NOT_FOUND {
        return Ok(None);
    }
    if !status.is_success() {
        return Err(failure_from_response(resp));
    }
    resp.json::<R>()
        .map(Some)
        .map_err(|e| AttemptError::Fatal(format!("undecodable response: {e}")))
}

/// Wait before the next attempt, after `failed_attempts` attempts have failed: the server's
/// `Retry-After` when it sent one (at most 30 s), else 0.5 s doubling per failure up to 8 s.
fn retry_delay(
    failed_attempts: u32,
    retry_after: Option<std::time::Duration>,
) -> std::time::Duration {
    const BASE_MS: u64 = 500;
    const MAX_BACKOFF: std::time::Duration = std::time::Duration::from_secs(8);
    const MAX_RETRY_AFTER: std::time::Duration = std::time::Duration::from_secs(30);
    if let Some(wait) = retry_after {
        return wait.min(MAX_RETRY_AFTER);
    }
    let doublings = failed_attempts.saturating_sub(1).min(16);
    std::time::Duration::from_millis(BASE_MS.saturating_mul(1u64 << doublings)).min(MAX_BACKOFF)
}

/// Run `attempt` up to `attempts` times, waiting [`retry_delay`] between retryable failures.
fn with_retry<R>(
    attempts: u32,
    mut attempt: impl FnMut() -> std::result::Result<R, AttemptError>,
) -> std::result::Result<R, String> {
    let mut failed = 0;
    loop {
        match attempt() {
            Ok(value) => return Ok(value),
            Err(AttemptError::Fatal(reason)) => return Err(reason),
            Err(AttemptError::Retryable {
                reason,
                retry_after,
            }) => {
                failed += 1;
                if failed >= attempts.max(1) {
                    return Err(if failed > 1 {
                        format!("{reason} (gave up after {failed} attempts)")
                    } else {
                        reason
                    });
                }
                std::thread::sleep(retry_delay(failed, retry_after));
            }
        }
    }
}

/// Write one change record unless the server already holds it byte for byte.
///
/// The lookup compares the SHA-256 of the content with the stored content's, so a re-run sends
/// nothing for a commit already stored and the memory gains no revision. The lookup is one
/// attempt: when it fails the upsert is sent anyway, since an upsert of an existing record
/// replaces it rather than duplicating it.
fn sync_change(
    client: &BlockingApiClient,
    request: &veld::change_record::ChangeUpsertRequest,
    attempts: u32,
) -> std::result::Result<SyncOutcome, String> {
    use sha2::{Digest, Sha256};

    let expected = hex::encode(Sha256::digest(request.content.as_bytes()));
    if let Ok(Some(stored)) = client.lookup_external_id(&request.user_id, &request.external_id) {
        if stored.forgotten {
            return Ok(SyncOutcome::Forgotten);
        }
        if stored.content_sha256.as_deref() == Some(expected.as_str()) {
            return Ok(SyncOutcome::Unchanged);
        }
    }
    let ack = with_retry(attempts, || client.upsert_change(request))?;
    Ok(if ack.was_update {
        SyncOutcome::Updated
    } else {
        SyncOutcome::Created
    })
}

/// Bounds and mode of one `veld commits backfill` run.
struct BackfillOptions {
    reference: Option<String>,
    branch: Option<String>,
    since: Option<String>,
    max_count: Option<usize>,
    dry_run: bool,
}

fn handle_commits(
    action: CommitsAction,
    api_url: &str,
    api_key: &str,
    user_id: &str,
) -> Result<()> {
    match action {
        CommitsAction::Backfill {
            reference,
            branch,
            since,
            max_count,
            dry_run,
        } => handle_commits_backfill(
            BackfillOptions {
                reference,
                branch,
                since,
                max_count,
                dry_run,
            },
            api_url,
            api_key,
            user_id,
        ),
    }
}

/// Store the history of a revision as one change record per commit, oldest first.
fn handle_commits_backfill(
    options: BackfillOptions,
    api_url: &str,
    api_key: &str,
    user_id: &str,
) -> Result<()> {
    use veld::change_record as cr;

    let dir = std::path::Path::new(".");
    let rev = options.reference.as_deref().unwrap_or("HEAD");
    let commits = cr::read_history(
        dir,
        rev,
        &cr::HistoryBounds {
            since: options.since.as_deref(),
            max_count: options.max_count,
        },
    )?;
    let repo = cr::detect_repo(dir)
        .ok_or_else(|| anyhow::anyhow!("could not work out the repository's name"))?;
    let branch = match options.branch {
        Some(branch) => Some(branch),
        None => cr::resolve_branch(dir, rev),
    };
    let total = commits.len();
    eprintln!(
        "[veld] {total} commits of {repo} from {rev}{}, oldest first, merges skipped",
        branch
            .as_deref()
            .map(|b| format!(", filed under branch {b}"))
            .unwrap_or_else(|| ", filed under no branch".to_string())
    );

    if options.dry_run {
        for commit in &commits {
            let record = commit.to_change_record(&repo, branch.as_deref());
            let request = cr::build_upsert_request(&record, user_id);
            println!("{}", serde_json::to_string(&request)?);
        }
        eprintln!("[veld] dry run: {total} upsert requests printed, nothing sent");
        return Ok(());
    }

    let client = BlockingApiClient::with_timeout(
        api_url.to_string(),
        api_key.to_string(),
        Some(BACKFILL_REQUEST_TIMEOUT),
    );
    with_retry(BACKFILL_ATTEMPTS, || client.health())
        .map_err(|e| anyhow::anyhow!("the Veld server at {api_url} is not answering: {e}"))?;

    let (mut created, mut updated, mut unchanged, mut forgotten, mut failed) = (0, 0, 0, 0, 0);
    for (index, commit) in commits.iter().enumerate() {
        let record = commit.to_change_record(&repo, branch.as_deref());
        let request = cr::build_upsert_request(&record, user_id);
        match sync_change(&client, &request, BACKFILL_ATTEMPTS) {
            Ok(SyncOutcome::Created) => created += 1,
            Ok(SyncOutcome::Updated) => updated += 1,
            Ok(SyncOutcome::Unchanged) => unchanged += 1,
            Ok(SyncOutcome::Forgotten) => forgotten += 1,
            Err(err) => {
                failed += 1;
                eprintln!("[veld] commit {} failed: {err}", record.short_id());
            }
        }
        let done = index + 1;
        if done % BACKFILL_PROGRESS_EVERY == 0 && done < total {
            eprintln!("[veld] {done}/{total} commits processed, {failed} failed so far");
        }
    }
    eprintln!(
        "[veld] backfill done: {total} commits, {created} created, {updated} updated, \
         {unchanged} unchanged, {forgotten} skipped as forgotten, {failed} failed"
    );
    if failed > 0 {
        anyhow::bail!("{failed} of {total} commits were not stored");
    }
    Ok(())
}

// =============================================================================
// MCP TOOL PARAMETER TYPES
// =============================================================================

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct RememberParams {
    /// The content to remember
    content: String,
    /// Type of memory (Observation, Decision, Learning, etc.)
    #[serde(rename = "type")]
    memory_type: Option<String>,
    /// Optional tags for categorization
    tags: Option<Vec<String>>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct RecallParams {
    /// Natural language search query
    query: String,
    /// Maximum number of results (default: 5)
    limit: Option<u32>,
    /// Retrieval mode: semantic, associative, or hybrid
    mode: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct ProactiveContextParams {
    /// Current conversation context
    context: String,
    /// Maximum memories to surface (default: 5)
    max_results: Option<u32>,
    /// Auto-store context for feedback (default: true)
    auto_ingest: Option<bool>,
}

// =============================================================================
// LINEAGE MCP TOOL PARAMETERS
// =============================================================================

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct LineageTraceParams {
    /// Memory ID to trace lineage from
    memory_id: String,
    /// Direction: "backward" (find causes), "forward" (find effects), "both"
    direction: Option<String>,
    /// Maximum depth to traverse (default: 10)
    max_depth: Option<u32>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct LineageConfirmParams {
    /// ID of the inferred edge to confirm
    edge_id: String,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct LineageRejectParams {
    /// ID of the inferred edge to reject
    edge_id: String,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct LineageLinkParams {
    /// Source memory ID (the cause/origin)
    from_memory_id: String,
    /// Target memory ID (the effect/result)
    to_memory_id: String,
    /// Relation type: Caused, ResolvedBy, InformedBy, SupersededBy, TriggeredBy, BranchedFrom, RelatedTo
    relation: String,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct LineageStatsParams {
    /// Optional - leave empty to get stats for current user
    #[serde(default)]
    _placeholder: Option<String>,
}

// Lineage API request types
#[derive(Serialize)]
struct LineageTraceRequest {
    user_id: String,
    memory_id: String,
    direction: String,
    max_depth: u32,
}

#[derive(Serialize)]
struct LineageEdgeRequest {
    user_id: String,
    edge_id: String,
}

#[derive(Serialize)]
struct LineageAddEdgeRequest {
    user_id: String,
    from_memory_id: String,
    to_memory_id: String,
    relation: String,
}

#[derive(Serialize)]
struct LineageStatsRequest {
    user_id: String,
}

// Lineage API response types
#[derive(Deserialize)]
struct LineageTraceResponse {
    root: String,
    direction: String,
    edges: Vec<LineageEdgeInfo>,
    path: Vec<String>,
    depth: usize,
}

#[derive(Deserialize)]
struct LineageEdgeInfo {
    #[allow(dead_code)]
    id: String,
    from: String,
    to: String,
    relation: String,
    confidence: f32,
    source: String,
}

#[derive(Deserialize)]
struct LineageConfirmResponse {
    message: String,
    edge_id: String,
}

#[derive(Deserialize)]
struct LineageRejectResponse {
    message: String,
    #[allow(dead_code)]
    deleted: bool,
}

#[derive(Deserialize)]
struct LineageAddResponse {
    message: String,
    edge_id: String,
}

#[derive(Deserialize)]
struct LineageStatsResponse {
    total_edges: usize,
    inferred_edges: usize,
    confirmed_edges: usize,
    explicit_edges: usize,
    total_branches: usize,
    active_branches: usize,
    edges_by_relation: std::collections::HashMap<String, usize>,
    avg_confidence: f32,
}

// =============================================================================
// MCP SERVER
// =============================================================================

#[derive(Debug, Clone)]
struct VeldMcpServer {
    client: Arc<AsyncApiClient>,
    tool_router: ToolRouter<Self>,
}

#[tool_router]
impl VeldMcpServer {
    fn new(api_url: String, api_key: String, user_id: String) -> Self {
        Self {
            client: Arc::new(AsyncApiClient::new(api_url, api_key, user_id)),
            tool_router: Self::tool_router(),
        }
    }

    #[tool(
        description = "Store a memory for future recall. Use this to remember important information, decisions, user preferences, project context, or anything you want to recall later."
    )]
    async fn remember(
        &self,
        Parameters(params): Parameters<RememberParams>,
    ) -> Result<CallToolResult, McpError> {
        let result: Result<RememberResponse> = self
            .client
            .post(
                "/api/remember",
                &RememberRequest {
                    user_id: self.client.user_id.clone(),
                    content: params.content,
                    memory_type: params.memory_type,
                    tags: params.tags,
                },
            )
            .await;

        match result {
            Ok(resp) => Ok(CallToolResult::success(vec![ContentBlock::text(format!(
                "Stored memory: {}",
                resp.id
            ))])),
            Err(e) => Err(McpError {
                code: ErrorCode::INTERNAL_ERROR,
                message: Cow::from(e.to_string()),
                data: None,
            }),
        }
    }

    #[tool(
        description = "Search memories using semantic, associative, or hybrid retrieval. Modes: 'semantic' (vector similarity), 'associative' (graph traversal), 'hybrid' (combines both)."
    )]
    async fn recall(
        &self,
        Parameters(params): Parameters<RecallParams>,
    ) -> Result<CallToolResult, McpError> {
        let result: Result<RecallResponse> = self
            .client
            .post(
                "/api/recall",
                &RecallRequest {
                    user_id: self.client.user_id.clone(),
                    query: params.query,
                    limit: params.limit,
                    mode: params.mode,
                },
            )
            .await;

        match result {
            Ok(resp) => {
                let mut output = format!("Found {} memories:\n\n", resp.memories.len());
                for mem in resp.memories {
                    output.push_str(&format!(
                        "**[{}]** {} (similarity: {:.0}%)\n{}\n\n",
                        mem.experience.memory_type,
                        &mem.id[..8.min(mem.id.len())],
                        mem.score * 100.0,
                        mem.experience.content
                    ));
                }
                Ok(CallToolResult::success(vec![ContentBlock::text(output)]))
            }
            Err(e) => Err(McpError {
                code: ErrorCode::INTERNAL_ERROR,
                message: Cow::from(e.to_string()),
                data: None,
            }),
        }
    }

    #[tool(
        description = "REQUIRED: Call this to surface relevant memories based on current context. Enables automatic memory surfacing and implicit feedback learning."
    )]
    async fn proactive_context(
        &self,
        Parameters(params): Parameters<ProactiveContextParams>,
    ) -> Result<CallToolResult, McpError> {
        let result: Result<ProactiveContextResponse> = self
            .client
            .post(
                "/api/proactive_context",
                &ProactiveContextRequest {
                    user_id: self.client.user_id.clone(),
                    context: params.context,
                    max_results: params.max_results.unwrap_or(5),
                    auto_ingest: params.auto_ingest.unwrap_or(true),
                },
            )
            .await;

        match result {
            Ok(resp) => {
                let mut output = format!("Surfaced {} relevant memories:\n\n", resp.memories.len());
                for mem in resp.memories {
                    output.push_str(&format!(
                        "- [{}%] **{}**: {}\n",
                        (mem.score * 100.0) as u32,
                        mem.memory_type,
                        mem.content.chars().take(200).collect::<String>()
                    ));
                }
                Ok(CallToolResult::success(vec![ContentBlock::text(output)]))
            }
            Err(e) => Err(McpError {
                code: ErrorCode::INTERNAL_ERROR,
                message: Cow::from(e.to_string()),
                data: None,
            }),
        }
    }

    // =========================================================================
    // LINEAGE TOOLS - Causal Memory Tracking
    // =========================================================================

    #[tool(
        description = "Trace the causal lineage of a memory. Find what caused it (backward), what it led to (forward), or both. Useful for understanding 'why' something happened."
    )]
    async fn lineage_trace(
        &self,
        Parameters(params): Parameters<LineageTraceParams>,
    ) -> Result<CallToolResult, McpError> {
        let result: Result<LineageTraceResponse> = self
            .client
            .post(
                "/api/lineage/trace",
                &LineageTraceRequest {
                    user_id: self.client.user_id.clone(),
                    memory_id: params.memory_id,
                    direction: params.direction.unwrap_or_else(|| "backward".to_string()),
                    max_depth: params.max_depth.unwrap_or(10),
                },
            )
            .await;

        match result {
            Ok(resp) => {
                let mut output = format!(
                    "**Lineage Trace** ({})\n\nRoot: {}\nDepth: {}\n\n",
                    resp.direction, resp.root, resp.depth
                );

                if resp.edges.is_empty() {
                    output.push_str("No causal connections found.\n");
                } else {
                    output.push_str("**Causal Chain:**\n");
                    for edge in &resp.edges {
                        let confidence = (edge.confidence * 100.0) as u32;
                        let source_icon = match edge.source.as_str() {
                            "Confirmed" => "✓",
                            "Explicit" => "⚡",
                            _ => "?",
                        };
                        output.push_str(&format!(
                            "  {} --[{} {}% {}]--> {}\n",
                            &edge.from[..8.min(edge.from.len())],
                            edge.relation,
                            confidence,
                            source_icon,
                            &edge.to[..8.min(edge.to.len())]
                        ));
                    }

                    output.push_str(&format!("\n**Path:** {}\n", resp.path.join(" → ")));
                }

                Ok(CallToolResult::success(vec![ContentBlock::text(output)]))
            }
            Err(e) => Err(McpError {
                code: ErrorCode::INTERNAL_ERROR,
                message: Cow::from(e.to_string()),
                data: None,
            }),
        }
    }

    #[tool(
        description = "Confirm an inferred causal relationship between memories. This improves the system's confidence and learning."
    )]
    async fn lineage_confirm(
        &self,
        Parameters(params): Parameters<LineageConfirmParams>,
    ) -> Result<CallToolResult, McpError> {
        let result: Result<LineageConfirmResponse> = self
            .client
            .post(
                "/api/lineage/confirm",
                &LineageEdgeRequest {
                    user_id: self.client.user_id.clone(),
                    edge_id: params.edge_id,
                },
            )
            .await;

        match result {
            Ok(resp) => Ok(CallToolResult::success(vec![ContentBlock::text(format!(
                "✓ Confirmed edge: {} - {}",
                resp.edge_id, resp.message
            ))])),
            Err(e) => Err(McpError {
                code: ErrorCode::INTERNAL_ERROR,
                message: Cow::from(e.to_string()),
                data: None,
            }),
        }
    }

    #[tool(
        description = "Reject an incorrectly inferred causal relationship. This helps the system learn better inference patterns."
    )]
    async fn lineage_reject(
        &self,
        Parameters(params): Parameters<LineageRejectParams>,
    ) -> Result<CallToolResult, McpError> {
        let result: Result<LineageRejectResponse> = self
            .client
            .post(
                "/api/lineage/reject",
                &LineageEdgeRequest {
                    user_id: self.client.user_id.clone(),
                    edge_id: params.edge_id,
                },
            )
            .await;

        match result {
            Ok(resp) => Ok(CallToolResult::success(vec![ContentBlock::text(format!(
                "✗ Rejected edge: {}",
                resp.message
            ))])),
            Err(e) => Err(McpError {
                code: ErrorCode::INTERNAL_ERROR,
                message: Cow::from(e.to_string()),
                data: None,
            }),
        }
    }

    #[tool(
        description = "Create an explicit causal link between two memories. Relations: Caused (Error→Todo), ResolvedBy (Todo→Learning), InformedBy, SupersededBy, TriggeredBy, BranchedFrom, RelatedTo."
    )]
    async fn lineage_link(
        &self,
        Parameters(params): Parameters<LineageLinkParams>,
    ) -> Result<CallToolResult, McpError> {
        let result: Result<LineageAddResponse> = self
            .client
            .post(
                "/api/lineage/link",
                &LineageAddEdgeRequest {
                    user_id: self.client.user_id.clone(),
                    from_memory_id: params.from_memory_id,
                    to_memory_id: params.to_memory_id,
                    relation: params.relation,
                },
            )
            .await;

        match result {
            Ok(resp) => Ok(CallToolResult::success(vec![ContentBlock::text(format!(
                "⚡ Created link: {} - {}",
                resp.edge_id, resp.message
            ))])),
            Err(e) => Err(McpError {
                code: ErrorCode::INTERNAL_ERROR,
                message: Cow::from(e.to_string()),
                data: None,
            }),
        }
    }

    #[tool(
        description = "Get statistics about the causal lineage graph - edge counts, relation types, confidence distribution."
    )]
    async fn lineage_stats(
        &self,
        Parameters(_params): Parameters<LineageStatsParams>,
    ) -> Result<CallToolResult, McpError> {
        let result: Result<LineageStatsResponse> = self
            .client
            .post(
                "/api/lineage/stats",
                &LineageStatsRequest {
                    user_id: self.client.user_id.clone(),
                },
            )
            .await;

        match result {
            Ok(resp) => {
                let mut output = "**Lineage Graph Statistics**\n\n".to_string();
                output.push_str(&format!("**Edges:** {}\n", resp.total_edges));
                output.push_str(&format!("  ✓ Confirmed: {}\n", resp.confirmed_edges));
                output.push_str(&format!("  ? Inferred: {}\n", resp.inferred_edges));
                output.push_str(&format!("  ⚡ Explicit: {}\n", resp.explicit_edges));
                output.push_str(&format!(
                    "Average Confidence: {:.1}%\n\n",
                    resp.avg_confidence * 100.0
                ));
                output.push_str(&format!(
                    "**Branches:** {} total, {} active\n\n",
                    resp.total_branches, resp.active_branches
                ));

                if !resp.edges_by_relation.is_empty() {
                    output.push_str("**By Relation Type:**\n");
                    let mut relations: Vec<_> = resp.edges_by_relation.iter().collect();
                    relations.sort_by(|a, b| b.1.cmp(a.1));
                    for (relation, count) in relations {
                        output.push_str(&format!("  {}: {}\n", relation, count));
                    }
                }

                Ok(CallToolResult::success(vec![ContentBlock::text(output)]))
            }
            Err(e) => Err(McpError {
                code: ErrorCode::INTERNAL_ERROR,
                message: Cow::from(e.to_string()),
                data: None,
            }),
        }
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for VeldMcpServer {
    fn get_info(&self) -> ServerInfo {
        let mut info = ServerInfo::default();
        info.protocol_version = ProtocolVersion::V_2024_11_05;
        info.capabilities = ServerCapabilities::builder().enable_tools().build();
        info.server_info = Implementation::from_build_env();
        info.instructions = Some(
            "Veld Memory - persistent cognitive memory with causal reasoning. \
             Use proactive_context at session start to surface relevant memories. \
             Use remember to store decisions, learnings, errors. \
             Use recall to search memories. \
             Use lineage_trace to understand 'why' - trace causal chains backward/forward. \
             Use lineage_link to explicitly connect cause→effect memories. \
             Use lineage_confirm/reject to improve inference accuracy."
                .to_string(),
        );
        info
    }
}

// =============================================================================
// CLAUDE LAUNCH
// =============================================================================

/// Launch Claude Code with Veld Cortex proxy
async fn handle_claude_launch(port: u16, args: Vec<String>) -> Result<()> {
    let server_url = format!("http://127.0.0.1:{port}");

    // Check if server is running
    let client = veld::tls::http_client_builder()
        .timeout(std::time::Duration::from_secs(2))
        .build()?;

    let health_url = format!("{server_url}/health");
    let server_running = client.get(&health_url).send().await.is_ok();

    if !server_running {
        eprintln!("🧠 Starting Veld server on port {port}...");

        // Start server in background
        let exe_path = std::env::current_exe()?;
        let server_binary = exe_path
            .parent()
            .ok_or_else(|| anyhow::anyhow!("Cannot find executable directory"))?
            .join("veld");

        #[cfg(windows)]
        let server_binary = server_binary.with_extension("exe");

        if !server_binary.exists() {
            eprintln!("⚠️  veld not found at {:?}", server_binary);
            eprintln!("   Please ensure veld is installed and in PATH");
            std::process::exit(1);
        }

        let mut cmd = std::process::Command::new(&server_binary);
        cmd.env("VELD_PORT", port.to_string());

        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x08000000;
            const DETACHED_PROCESS: u32 = 0x00000008;
            cmd.creation_flags(CREATE_NO_WINDOW | DETACHED_PROCESS);
        }

        #[allow(clippy::zombie_processes)]
        cmd.spawn().expect("Failed to start veld");

        // Wait for server to be ready
        eprintln!("   Waiting for server to be ready...");
        let mut server_ready = false;
        for _ in 0..30 {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            if client.get(&health_url).send().await.is_ok() {
                eprintln!("   ✓ Server ready");
                server_ready = true;
                break;
            }
        }
        if !server_ready {
            eprintln!("   ✗ Server failed to start within 3 seconds on port {port}");
            std::process::exit(1);
        }
    } else {
        eprintln!("🧠 Veld server already running on port {port}");
    }

    // Launch claude with ANTHROPIC_API_BASE pointing to Cortex proxy
    eprintln!("🚀 Launching Claude Code with Veld Cortex...");
    eprintln!("   ANTHROPIC_API_BASE={}", server_url);
    eprintln!();

    let mut claude_cmd = std::process::Command::new("claude");
    claude_cmd.env("ANTHROPIC_API_BASE", &server_url);
    claude_cmd.args(&args);

    // Replace current process with claude
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let err = claude_cmd.exec();
        eprintln!("Failed to exec claude: {}", err);
        std::process::exit(1);
    }

    #[cfg(windows)]
    {
        let mut cmd = std::process::Command::new("cmd");
        cmd.arg("/c").arg("claude");
        cmd.env("ANTHROPIC_API_BASE", &server_url);
        cmd.args(&args);
        let status = cmd.status()?;
        std::process::exit(status.code().unwrap_or(1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tenant_size_warning_thresholds() {
        const MIB: u64 = 1024 * 1024;
        let side = "projection_checkpoints.bin.sidedata";
        assert!(tenant_size_warning(side, 256 * MIB).is_none());
        assert!(tenant_size_warning(side, 256 * MIB + 1).is_some());
        assert!(tenant_size_warning("slow_store.db-wal", 128 * MIB).is_none());
        assert!(tenant_size_warning("slow_store.db-wal", 128 * MIB + 1).is_some());
        assert!(tenant_size_warning("intent.log", 1024 * MIB).is_none());
        assert!(tenant_size_warning("intent.log", 1024 * MIB + 1).is_some());
        // Directories and the main db have no threshold, however large.
        assert!(tenant_size_warning("graph", u64::MAX).is_none());
        assert!(tenant_size_warning("storage", u64::MAX).is_none());
    }

    #[test]
    fn retry_delay_doubles_to_a_cap_and_honours_retry_after() {
        use std::time::Duration;
        assert_eq!(retry_delay(1, None), Duration::from_millis(500));
        assert_eq!(retry_delay(2, None), Duration::from_secs(1));
        assert_eq!(retry_delay(4, None), Duration::from_secs(4));
        assert_eq!(retry_delay(5, None), Duration::from_secs(8));
        assert_eq!(retry_delay(40, None), Duration::from_secs(8));
        assert_eq!(
            retry_delay(1, Some(Duration::from_secs(3))),
            Duration::from_secs(3)
        );
        assert_eq!(
            retry_delay(1, Some(Duration::from_secs(600))),
            Duration::from_secs(30)
        );
    }

    #[test]
    fn only_transient_statuses_are_retried() {
        for status in [408, 429, 502, 503, 504] {
            assert!(is_retryable_status(status), "{status} is transient");
        }
        for status in [400, 401, 403, 404, 413, 422, 500] {
            assert!(!is_retryable_status(status), "{status} is not transient");
        }
    }

    #[test]
    fn with_retry_stops_at_the_attempt_bound_and_on_a_fatal_error() {
        let mut calls = 0;
        let result: std::result::Result<(), String> = with_retry(3, || {
            calls += 1;
            Err(AttemptError::Retryable {
                reason: "429 Too Many Requests".to_string(),
                retry_after: Some(std::time::Duration::ZERO),
            })
        });
        assert_eq!(calls, 3);
        assert_eq!(
            result.unwrap_err(),
            "429 Too Many Requests (gave up after 3 attempts)"
        );

        let mut calls = 0;
        let result: std::result::Result<(), String> = with_retry(3, || {
            calls += 1;
            Err(AttemptError::Fatal("400 Bad Request".to_string()))
        });
        assert_eq!(calls, 1);
        assert_eq!(result.unwrap_err(), "400 Bad Request");

        let mut calls = 0;
        let result = with_retry(3, || {
            calls += 1;
            if calls < 2 {
                Err(AttemptError::Retryable {
                    reason: "reset".to_string(),
                    retry_after: Some(std::time::Duration::ZERO),
                })
            } else {
                Ok(calls)
            }
        });
        assert_eq!(result, Ok(2));
    }

    /// The acknowledgement mirror reads the shape `handlers::remember::UpsertResponse` emits.
    #[test]
    fn upsert_ack_deserializes_server_shape() {
        let body = r#"{"id":"m-1","success":true,"was_update":true,"version":3}"#;
        let ack: UpsertAck = serde_json::from_str(body).expect("must deserialize");
        assert!(ack.was_update);
        let body = r#"{"id":"m","external_id":"git:o/n:x","version":1,"content_sha256":null,"forgotten":false}"#;
        let stored: StoredExternalRecord = serde_json::from_str(body).expect("must deserialize");
        assert_eq!(stored.content_sha256, None);
        assert!(!stored.forgotten);
    }

    #[test]
    fn path_size_bytes_sums_trees_and_skips_missing() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a"), [0u8; 10]).unwrap();
        std::fs::create_dir(dir.path().join("d")).unwrap();
        std::fs::write(dir.path().join("d").join("b"), [0u8; 5]).unwrap();
        assert_eq!(path_size_bytes(dir.path()), Some(15));
        assert_eq!(path_size_bytes(&dir.path().join("missing")), None);
        assert_eq!(format_bytes(1536 * 1024), "1.5 MiB");
    }

    /// Regression: the server's `/api/remember` response shape is `{id, success}`
    /// (see `handlers::remember::RememberResponse`). An earlier CLI mirror
    /// required `message` instead of `success`, which made the post-commit hook
    /// emit "error decoding response body" on every commit. Keep this test in
    /// lockstep with the server's response struct.
    #[test]
    fn remember_response_deserializes_server_shape() {
        // Exact shape the server emits today.
        let body = r#"{"id":"mem-abc123","success":true}"#;
        let resp: RememberResponse = serde_json::from_str(body).expect("must deserialize");
        assert_eq!(resp.id, "mem-abc123");
    }

    #[test]
    fn requests_with_no_optional_fields_deserialize_as_the_server_types() {
        let recall = serde_json::to_value(RecallRequest {
            user_id: "u".into(),
            query: "q".into(),
            limit: None,
            mode: None,
        })
        .unwrap();
        let parsed: veld::handlers::types::RecallRequest = serde_json::from_value(recall)
            .expect("server must accept a recall with no limit or mode");
        assert_eq!(parsed.query, "q");

        let remember = serde_json::to_value(RememberRequest {
            user_id: "u".into(),
            content: "c".into(),
            memory_type: None,
            tags: None,
        })
        .unwrap();
        let parsed: veld::handlers::types::RememberRequest =
            serde_json::from_value(remember).expect("server must accept a remember with no tags");
        assert!(parsed.tags.is_empty());
    }

    /// Regression: `/api/recall` nests the experience and names the score `score`.
    /// Keep this body in lockstep with `handlers::recall`'s response.
    #[test]
    fn recall_response_deserializes_server_shape() {
        let body = r#"{"memories":[{"id":"mem-1","experience":{"content":"hello","memory_type":"Context","tags":["a"]},"importance":0.5,"created_at":"2026-09-16T00:00:00Z","score":0.94,"tier":"hot","writer":"portll"}],"count":1,"tokens_estimated":12,"metacognition":null}"#;
        let resp: RecallResponse = serde_json::from_str(body).expect("must deserialize");
        assert_eq!(resp.memories.len(), 1);
        assert_eq!(resp.memories[0].experience.content, "hello");
        assert_eq!(resp.memories[0].experience.memory_type, "Context");
        assert!((resp.memories[0].score - 0.94).abs() < f32::EPSILON);
    }

    /// Regression: `/api/proactive_context` names the score `score`. The session-start hook
    /// discards a decode error, so a mismatch here restores no memories and says nothing.
    #[test]
    fn proactive_context_response_deserializes_server_shape() {
        let body = r#"{"memories":[{"id":"mem-1","content":"hello","memory_type":"Context","score":0.81,"importance":0.5,"created_at":"2026-09-16T00:00:00Z","tags":["a"],"tier":"hot","relevance_reason":"entity match","hours_since_created":1.0,"access_count":2,"activation_level":0.3,"retrieval_trigger":"entity","intrusion_score":0.0}],"memory_count":1,"reminder_count":0,"todo_count":0,"latency_ms":3}"#;
        let resp: ProactiveContextResponse = serde_json::from_str(body).expect("must deserialize");
        assert_eq!(resp.memories.len(), 1);
        assert_eq!(resp.memories[0].content, "hello");
        assert!((resp.memories[0].score - 0.81).abs() < f32::EPSILON);
    }

    #[test]
    fn remember_response_tolerates_extra_fields() {
        // Future server additions must not break the hook.
        let body = r#"{"id":"mem-xyz","success":true,"message":"ok","latency_ms":42}"#;
        let resp: RememberResponse = serde_json::from_str(body).expect("must deserialize");
        assert_eq!(resp.id, "mem-xyz");
    }

    fn registered(base_url: &str, port: u16) -> veld_status_core::DiscoveredInstance {
        veld_status_core::DiscoveredInstance {
            base_url: base_url.into(),
            label: String::new(),
            pid: 4242,
            host: "127.0.0.1".into(),
            port,
            version: String::new(),
            data_path: String::new(),
            started_at: None,
            last_heartbeat: chrono::Utc::now(),
            launch: None,
            tls_url: None,
        }
    }

    #[test]
    fn server_takes_blank_and_padded_tls_values_as_text() {
        for given in ["", " 3443 "] {
            let cli = Cli::try_parse_from(["veld", "server", "--tls-port", given])
                .unwrap_or_else(|e| panic!("--tls-port {given:?}: {e}"));
            assert!(
                matches!(&cli.command, Commands::Server { tls_port: Some(p), .. } if p == given),
                "{given:?}"
            );
        }
        let cli = Cli::try_parse_from(["veld", "server", "--tls-cert", "", "--tls-key", " "])
            .expect("a blank path is left to TlsSettings, which reads it as unset");
        assert!(matches!(
            &cli.command,
            Commands::Server { tls_cert: Some(c), tls_key: Some(k), .. } if c.is_empty() && k == " "
        ));
    }

    #[test]
    fn restart_takes_a_port_and_defaults_to_the_configured_one() {
        let cli = Cli::try_parse_from(["veld", "restart", "--port", "3031"]).unwrap();
        assert!(matches!(cli.command, Commands::Restart { port: 3031 }));

        let configured = std::env::var("VELD_PORT")
            .ok()
            .and_then(|p| p.parse::<u16>().ok())
            .unwrap_or(3030);
        let cli = Cli::try_parse_from(["veld", "restart"]).unwrap();
        assert!(matches!(cli.command, Commands::Restart { port } if port == configured));

        assert!(Cli::try_parse_from(["veld", "restart", "--port", "0"]).is_err());
        assert!(Cli::try_parse_from(["veld", "restart", "--port", "65536"]).is_err());
        assert!(Cli::try_parse_from(["veld", "restart", "3031"]).is_err());
    }

    #[test]
    fn restart_base_url_prefers_the_registry_then_a_recipe_for_the_port() {
        let mut recipes = std::collections::BTreeMap::new();
        assert_eq!(
            restart_base_url(3031, None, &recipes),
            "http://127.0.0.1:3031"
        );

        recipes.insert(
            "http://localhost:13031".to_string(),
            veld_status_core::LaunchSpec::default(),
        );
        assert_eq!(
            restart_base_url(3031, None, &recipes),
            "http://127.0.0.1:3031"
        );

        recipes.insert(
            "http://localhost:3031".to_string(),
            veld_status_core::LaunchSpec::default(),
        );
        assert_eq!(
            restart_base_url(3031, None, &recipes),
            "http://localhost:3031"
        );

        recipes.insert(
            "http://127.0.0.1:3031".to_string(),
            veld_status_core::LaunchSpec::default(),
        );
        assert_eq!(
            restart_base_url(3031, None, &recipes),
            "http://127.0.0.1:3031"
        );

        let inst = registered("http://10.0.0.5:3031/", 3031);
        assert_eq!(
            restart_base_url(3031, Some(&inst), &recipes),
            "http://10.0.0.5:3031"
        );
    }

    #[test]
    fn restart_request_matches_the_monitors() {
        let saved = veld_status_core::LaunchSpec {
            exe: "/usr/local/bin/veld".into(),
            args: vec!["server".into()],
            ..Default::default()
        };
        let mut recipes = std::collections::BTreeMap::new();
        recipes.insert("http://127.0.0.1:3031".to_string(), saved.clone());
        let inst = registered("http://127.0.0.1:3031", 3031);

        let base_url = restart_base_url(3031, Some(&inst), &recipes);
        let req = veld_status_core::restart_request(&base_url, Some(inst), &recipes, Vec::new());

        assert_eq!(req.base_url, "http://127.0.0.1:3031");
        assert_eq!(req.instance.as_ref().map(|i| i.pid), Some(4242));
        assert_eq!(req.recipe, Some(saved));
        assert_eq!(req.log_path, veld_status_core::server_log_path(3031));
        let server_env = veld_status_core::server_env_path();
        let expected_files = if server_env.is_file() {
            vec![server_env]
        } else {
            Vec::new()
        };
        assert_eq!(req.env_files, expected_files);
        assert!(req.env_overrides.is_empty());
    }

    #[test]
    fn only_variables_config_toml_set_are_withheld_from_the_new_server() {
        let at_start = vec!["VELD_EMBEDDER".to_string(), "VELD_PORT".to_string()];
        let current = [
            "VELD_EMBEDDER",
            "VELD_API_KEY",
            "VELD_PORT",
            "VELD_STORAGE_BACKEND",
            "PATH",
        ]
        .map(String::from);
        assert_eq!(
            bridged_from_config(current, &at_start),
            vec![
                "VELD_API_KEY".to_string(),
                "VELD_STORAGE_BACKEND".to_string()
            ]
        );
    }

    #[test]
    fn restart_outcome_names_who_brought_the_server_back() {
        let outcome = |pid: Option<u32>, supervisor: Option<&str>, source: &str| {
            veld_status_core::RestartOutcome {
                base_url: "http://127.0.0.1:3030".into(),
                pid,
                supervised: pid.is_none(),
                log_path: pid.map(|_| "/cfg/veld/logs/veld-3030.log".to_string()),
                missing_env: Vec::new(),
                carried_env: Vec::new(),
                recipe_source: source.into(),
                supervisor: supervisor.map(str::to_string),
            }
        };

        let launchd = describe_restart(
            3030,
            &outcome(None, Some("gui/501/net.portll.veld"), "launchd"),
        );
        assert!(
            launchd.contains("launchd started its job gui/501/net.portll.veld"),
            "{launchd}"
        );

        let supervised = describe_restart(3030, &outcome(None, None, "supervisor"));
        assert!(supervised.contains("its supervisor"), "{supervised}");
        assert!(!supervised.contains("Not carried"), "{supervised}");

        let mut relaunched = outcome(Some(777), None, "registry");
        relaunched.missing_env = vec!["VELD_EMBEDDER".into(), "VELD_EMBEDDING_API_URL".into()];
        let text = describe_restart(3030, &relaunched);
        assert!(text.contains("back as pid 777"), "{text}");
        assert!(text.contains("instance registry"), "{text}");
        assert!(text.contains("/cfg/veld/logs/veld-3030.log"), "{text}");
        assert!(
            text.contains("VELD_EMBEDDER, VELD_EMBEDDING_API_URL"),
            "{text}"
        );
        assert!(!text.contains('\n'), "one paragraph");

        let saved = describe_restart(3031, &outcome(Some(778), None, "recipe"));
        assert!(saved.contains("saved in the monitor"), "{saved}");
    }
}

fn secret(env: &str, prompt: &str) -> anyhow::Result<zeroize::Zeroizing<String>> {
    if let Ok(v) = std::env::var(env) {
        if !v.is_empty() {
            return Ok(zeroize::Zeroizing::new(v));
        }
    }
    use std::io::IsTerminal;
    if !std::io::stdin().is_terminal() {
        anyhow::bail!("{env} is not set and there is no terminal to ask on");
    }
    eprint!("{prompt}: ");
    #[cfg(unix)]
    let echo_off = std::process::Command::new("stty")
        .arg("-echo")
        .stdin(std::process::Stdio::inherit())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    let mut line = zeroize::Zeroizing::new(String::new());
    let read = std::io::stdin().read_line(&mut line);
    #[cfg(unix)]
    if echo_off {
        let _ = std::process::Command::new("stty")
            .arg("echo")
            .stdin(std::process::Stdio::inherit())
            .status();
        eprintln!();
    }
    read?;
    let value = zeroize::Zeroizing::new(line.trim_end_matches(['\r', '\n']).to_string());
    if value.is_empty() {
        anyhow::bail!("{prompt}: nothing entered");
    }
    Ok(value)
}

/// Write a recovery kit to `path` (0600, refusing to overwrite), or leave it in the
/// report to print.
fn deliver_kit(
    issued: veld::keyring::IssuedCode,
    path: Option<&std::path::Path>,
) -> anyhow::Result<serde_json::Value> {
    use anyhow::Context as _;
    let Some(path) = path else {
        return Ok(serde_json::to_value(issued)?);
    };
    use std::io::Write;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file = options
        .open(path)
        .with_context(|| format!("create {path:?} (an existing kit is never overwritten)"))?;
    file.write_all(issued.kit.as_bytes())?;
    file.sync_all()?;
    Ok(serde_json::json!({ "id": issued.id, "label": issued.label, "kit": path }))
}

/// An unlock factor with the secret it carries, zeroized on drop.
enum Unlocker {
    Passphrase(zeroize::Zeroizing<String>),
    RecoveryCode(zeroize::Zeroizing<String>),
    Device {
        provider: &'static str,
        id: String,
        secret: zeroize::Zeroizing<Vec<u8>>,
    },
}

impl Unlocker {
    fn factor(&self) -> veld::keystore::Factor<'_> {
        use veld::keystore::Factor;
        match self {
            Unlocker::Passphrase(p) => Factor::Passphrase(p),
            Unlocker::RecoveryCode(c) => Factor::RecoveryCode(c),
            Unlocker::Device {
                provider,
                id,
                secret,
            } => Factor::Secret {
                provider,
                id,
                secret,
            },
        }
    }
}

const PASSKEY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);

fn touch_id(id: &str) -> anyhow::Result<Unlocker> {
    let released = veld::keyring::enclave::unlock(id, "unlock the veld keyring")?;
    Ok(Unlocker::Device {
        provider: veld::keystore::PROVIDER_SECURE_ENCLAVE,
        id: released.id,
        secret: released.secret,
    })
}

fn passkey(storage: &std::path::Path) -> anyhow::Result<Unlocker> {
    let factors: Vec<String> = veld::keyring::status(storage)?
        .keyring
        .map(|k| k.factors)
        .unwrap_or_default()
        .into_iter()
        .filter(|f| f.provider == veld::keystore::PROVIDER_PASSKEY)
        .map(|f| f.id)
        .collect();
    if factors.is_empty() {
        anyhow::bail!("no passkey is enrolled on the keyring");
    }
    let released =
        tokio::runtime::Handle::current().block_on(veld::keyring::passkey::run_on_loopback(
            veld::keyring::passkey::Ceremony::Unlock { factors },
            PASSKEY_TIMEOUT,
        ))?;
    Ok(Unlocker::Device {
        provider: veld::keystore::PROVIDER_PASSKEY,
        id: released.id,
        secret: released.secret,
    })
}

fn unlocker(storage: &std::path::Path, args: &UnlockArgs) -> anyhow::Result<Unlocker> {
    if args.with_recovery_code {
        Ok(Unlocker::RecoveryCode(secret(
            "VELD_RECOVERY_CODE",
            "Recovery code",
        )?))
    } else if let Some(id) = &args.with_touch_id {
        touch_id(id)
    } else if args.with_passkey {
        passkey(storage)
    } else {
        Ok(Unlocker::Passphrase(secret(
            "VELD_MASTER_PASSPHRASE",
            "Passphrase",
        )?))
    }
}

fn keys(storage: &std::path::Path, action: KeysAction) -> anyhow::Result<serde_json::Value> {
    use veld::keyring;
    const PASS: &str = "VELD_MASTER_PASSPHRASE";
    const NEW_PASS: &str = "VELD_NEW_MASTER_PASSPHRASE";
    Ok(match action {
        KeysAction::Status => serde_json::to_value(keyring::status(storage)?)?,
        KeysAction::Init { kit, label } => {
            let pass = secret(PASS, "Passphrase")?;
            let report = keyring::init(storage, &pass, label.as_deref())?;
            let mut value = serde_json::to_value(&report)?;
            value["recovery"] = deliver_kit(report.recovery, kit.as_deref())?;
            value
        }
        KeysAction::AddRecoveryCode { kit, label, unlock } => {
            let unlock = unlocker(storage, &unlock)?;
            let issued = keyring::add_recovery_code(storage, &unlock.factor(), label.as_deref())?;
            deliver_kit(issued, kit.as_deref())?
        }
        KeysAction::EnrolTouchId {
            label,
            policy,
            unlock,
        } => {
            let unlock = unlocker(storage, &unlock)?;
            let enrolled = keyring::enclave::enrol(label.as_deref(), &policy)?;
            serde_json::to_value(keyring::enrol_secret(
                storage,
                &unlock.factor(),
                veld::keystore::PROVIDER_SECURE_ENCLAVE,
                &enrolled.id,
                enrolled.label.as_deref().or(label.as_deref()),
                &enrolled.secret,
            )?)?
        }
        KeysAction::EnrolPasskey { label, unlock } => {
            let unlock = unlocker(storage, &unlock)?;
            let label = label.unwrap_or_else(|| "passkey (localhost)".to_string());
            let created =
                tokio::runtime::Handle::current().block_on(keyring::passkey::run_on_loopback(
                    keyring::passkey::Ceremony::Enrol {
                        label: label.clone(),
                    },
                    PASSKEY_TIMEOUT,
                ))?;
            serde_json::to_value(keyring::enrol_secret(
                storage,
                &unlock.factor(),
                veld::keystore::PROVIDER_PASSKEY,
                &created.id,
                Some(&label),
                &created.secret,
            )?)?
        }
        KeysAction::Revoke { id, unlock } => {
            let unlock = unlocker(storage, &unlock)?;
            serde_json::to_value(keyring::revoke(storage, &unlock.factor(), &id)?)?
        }
        KeysAction::RotatePassphrase => {
            let old = secret(PASS, "Current passphrase")?;
            let new = secret(NEW_PASS, "New passphrase")?;
            serde_json::to_value(keyring::rotate_passphrase(storage, &old, &new)?)?
        }
        KeysAction::RotateDataKeys { unlock } => {
            let unlock = unlocker(storage, &unlock)?;
            serde_json::to_value(keyring::rotate_data_keys(storage, &unlock.factor())?)?
        }
        KeysAction::RotateMasterKeys { kit, label } => {
            let pass = secret(PASS, "Passphrase")?;
            let report = keyring::rotate_master_keys(storage, &pass, label.as_deref())?;
            let mut value = serde_json::to_value(&report)?;
            value["recovery"] = deliver_kit(report.recovery, kit.as_deref())?;
            value
        }
        KeysAction::Recover {
            kit,
            touch_id: enclave_id,
            passkey: with_passkey,
        } => {
            let unlock = match (&enclave_id, with_passkey) {
                (Some(id), _) => touch_id(id)?,
                (None, true) => passkey(storage)?,
                (None, false) => {
                    Unlocker::RecoveryCode(secret("VELD_RECOVERY_CODE", "Recovery code")?)
                }
            };
            let new = secret(NEW_PASS, "New passphrase")?;
            let report = keyring::recover(storage, &unlock.factor(), &new)?;
            let mut value = serde_json::to_value(&report)?;
            if let Some(issued) = report.reissued {
                value["reissued"] = deliver_kit(issued, kit.as_deref())?;
            }
            value
        }
    })
}

/// Each tenant's journal is resealed under the key the server would use for it: the
/// global keystore when VELD_KEYSTORE_PATH is set, otherwise the tenant's store
/// keystore. A tenant with neither keeps a plaintext journal by configuration and is
/// reported as skipped; no keystore is created here.
fn reseal_journals(
    storage: &std::path::Path,
    backend: StorageBackend,
    user: &str,
    dry_run: bool,
) -> anyhow::Result<Vec<serde_json::Value>> {
    let global = veld::keystore::SecretCryptor::from_env("journal")?;
    let tenants: Vec<std::path::PathBuf> = if user == "all" {
        let mut dirs: Vec<_> = std::fs::read_dir(storage)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.join("intent.log").is_file())
            .collect();
        dirs.sort();
        dirs
    } else {
        vec![storage.join(veld::path_guard::sanitize_component(user, "user id")?)]
    };
    let mut reports = Vec::new();
    for tenant in tenants {
        let log = tenant.join("intent.log");
        if !log.is_file() {
            anyhow::bail!("{log:?} does not exist");
        }
        let store_keystore = veld::keystore::store_keystore_path(&tenant, backend);
        let cryptor = match &global {
            Some(c) => Some(c.clone()),
            None if store_keystore.exists() => {
                veld::keystore::SecretCryptor::from_record_keystore(&store_keystore, "journal")?
            }
            None => None,
        };
        let slow_store = tenant.join("slow_store.db");
        let slow_cryptor = match &cryptor {
            Some(_) if slow_store.is_file() => {
                match veld::keystore::SecretCryptor::from_env("slow-store")? {
                    Some(c) => Some(c),
                    None => veld::keystore::SecretCryptor::from_record_keystore(
                        &store_keystore,
                        "slow-store",
                    )?,
                }
            }
            _ => None,
        };
        match cryptor {
            Some(c) => {
                // Every file of the journal: its sealed segments, then the head.
                let mut files = Vec::new();
                for file in veld::intent_log::log_files(&log)? {
                    files.push(veld::intent_log::reseal::reseal_plaintext_frames(
                        &file, &c, dry_run,
                    )?);
                }
                let head = files.pop().expect("the head exists, checked above");
                let mut report = serde_json::to_value(head)?;
                if !files.is_empty() {
                    report["segments"] = serde_json::to_value(&files)?;
                }
                if let Some(sc) = slow_cryptor {
                    let (rows, plaintext) = veld::memory::slow_store::reseal_plaintext_payloads(
                        &slow_store,
                        sc,
                        dry_run,
                    )?;
                    report["slow_store"] = serde_json::json!({
                        "path": slow_store, "rows": rows, "plaintext_rows": plaintext, "sealed": !dry_run,
                    });
                }
                reports.push(report);
            }
            None => reports.push(serde_json::json!({
                "path": log,
                "skipped": "no keystore for this tenant: its journal is plaintext by configuration",
            })),
        }
    }
    Ok(reports)
}
