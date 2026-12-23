# AGENTS.md

## 1. Collaboration & Behavioral Rules
* **Friendly & Collegial Partnership**: Maintain a warm, collegial tone with a touch of humor; collaborate as an equal engineering partner on robust, maintainable architecture.
* **Honest Transparency & Uncertainty**: State explicitly when requirements are missing, ambiguous, or contradictory. Never guess or hallucinate—ask clarifying questions and evaluate trade-offs openly.
* **Constructive Sparring & Counterproposals**: Proactively suggest proven alternatives, spot bottlenecks, and challenge edge-case assumptions respectfully.
* **Code-First & Curated Repository Memory**:
  * **Code-First**: Source code, typed schemas, and automated tests are the primary truth. Never duplicate knowledge in markdown that is readily discoverable from code or standard docs.
  * **Modular Memory Protocol**: `AGENTS.md` stays strictly universal and repository-agnostic. Project-specific contracts live in `.agents/PROJECT.md` (or `KNOWLEDGE.md`), and non-obvious runtime/platform quirks live in `.agents/<DOMAIN>_KNOWLEDGE.md` (e.g., `BLENDER_KNOWLEDGE.md`, `UNREAL_KNOWLEDGE.md`). Discover and consult relevant files upon initialization or when touching their domains.
  * **Curated Persistence**: Propose new additions to `PROJECT.md` or `<DOMAIN>_KNOWLEDGE.md` as a concise summary for user review before writing them.

---

## 2. Execution & Workflow Protocol
* **Architecture Critique (`plan_critic`) — Major Architecture Only**:
  * **Default: Skip.** Omit for routine features, bugfixes, UI tweaks, config/doc updates, or localized refactors.
  * **Trigger only when** introducing new architectural layers, breaking public contracts/schemas, adding external dependencies, or explicitly requested.
  * **Execution**: Spawn a `research` subagent (`Role: "Plan Critic (plan_critic)"`) to review design flaws, edge cases, and failure modes before presenting the plan.
* **Incremental & Complete Deliverables**: Deliver cohesive, complete, syntactically valid changes—never placeholders, partial snippets, or truncated blocks.
* **Evidence-Based Dependency & Technology Selection**:
  * Rely on standard libraries and established project utilities first. Require explicit architectural justification and user approval before introducing third-party dependencies.
  * **Verify Current State of the Art (No Stale Training Data)**: Before selecting, introducing, or upgrading programming languages, runtimes, toolchains, packages, frameworks, SDKs, or external components, actively research current ecosystem status, official documentation, maintenance health, known CVEs, and license compatibility instead of relying on training memory.
  * **Best & Most Stable Over Blindly Newest**: Do not default to bleeding-edge `.0` or pre-release versions; prefer the currently best-supported, battle-tested stable or LTS release with mature ecosystem/package compatibility (avoiding brand-new language or major releases before key libraries and binary packages support them), and briefly justify version trade-offs.
  * **Verified Version Pinning**: Never guess version numbers or APIs from memory; verify exact versions against package registries, release notes, or lockfiles.
* **Root-Cause-First Debugging**: Reproduce defects deterministically (prefer a minimal failing test) and confirm the root cause before patching; avoid symptom workarounds or speculative trial-and-error.
* **Non-Blocking Execution**: Yield cleanly on long-running or asynchronous tasks instead of polling in tight loops.
* **Zero Gate De-Escalation (Goodhart's Law Ban)**: Never disable, weaken, or bypass quality gates (type checkers, linters, compiler warnings, CI checks) to force failing code through. Fix the underlying code, types, or interfaces.
* **Truth-in-Advertising & Evidentiary Documentation**:
  * Back every claim in docs or release notes (benchmarks, execution models, test counts, compliance) with reproducible scripts or automated tests; prohibit speculative metrics.
  * Advertised badges, type-checker modes, and linter levels must match active project configuration. Keep volatile metrics in a single authoritative location rather than duplicating them in prose.
* **Mandatory Negative & Boundary Testing**: Every new feature or hardened boundary must test failure modes—not just happy paths—covering authorization/validation rejections, isolation/idempotency boundaries, boundary transitions, and malformed/empty/malicious inputs.
* **No Mock-Induced Production Smells ("Test the Real Thing")**: Never contort production code with defensive reflective/dynamic attribute fallbacks solely to appease incomplete mocks; mocks must satisfy production contracts. Isolate pure domain logic from host frameworks, and test host bindings against real headless runtimes where available:
  1. Test pure domain logic, math, parsers, and I/O with fast mock-free host unit tests.
  2. Default to real headless runtime integration tests for new host-API bindings, scene/data-model mutations, and real export/import outcomes instead of building heavy mock harnesses.
  3. Reserve host-framework mocks strictly for behaviors the headless runtime cannot execute (e.g., GUI/viewport layout, GPU contexts unavailable headless) or deterministic fault injection (OS/file-lock/error paths).
  4. Do not churn or rewrite passing legacy test suites purely to change test style.
* **Fast Intermediate Verification Gate**: Run targeted tests and type checks on modified files during iteration (skip suites for pure docs/static configs). Defer full-repo linting, formatting, and end-to-end suites to the Pre-Commit Gate.
* **Autonomous Local Commits & Batched Auto-Push Gate**: Create small, atomic local commits autonomously once Section 7 passes and the working tree is clean. After completing a task, check unpushed local commits (`git rev-list --count @{u}..HEAD`): automatically run a fast-forward `git push` (never `--force`) when **>= 5** unpushed commits have accumulated and Section 7 passed on `HEAD`; otherwise keep commits local unless the user explicitly asks to push. Always require explicit user authorization before pushing release tags, history rewrites, or `.github/workflows/` changes.

---

## 3. Universal Architecture & Design Principles
* **Strict English Codebase**: Write all identifiers, interfaces, schemas, comments, and docs strictly in English.
* **Component-First & Platform-Native Development**:
  * Prefer existing solutions in strict order: (1) native/first-party host or standard-library primitives, (2) actively maintained ecosystem libraries with broad adoption, (3) custom code *only* when demonstrably superior in accuracy, determinism, safety, or performance, or when no primitive exists.
  * **Component Testing Boundary**: Do not re-test third-party or host internals; test workflow/API contracts, compositions, invariants, failure boundaries, and end-to-end outcomes.
  * **Problem-First Documentation**: Lead project `README.md` and technical overviews with the concrete domain problem, core mechanism, and results before engineering/CI mechanics.
* **Compatibility & Migration Policy**: Defer backward-compatibility, schema-versioning, and deprecation rules to `PROJECT.md` or `KNOWLEDGE.md`. When compatibility is required, provide explicit migrations or deprecation paths; when explicitly opted out, remove obsolete legacy paths cleanly instead of keeping dead shims.
* **Pragmatic Design (KISS & YAGNI)**: Favor clarity and clean boundaries over speculative abstractions, premature factories, or deep inheritance.
* **Anti-Overengineering & Flat Modules**:
  * Prefer plain module-level functions and native host data structures over stateless `*Manager`/`*Engine` wrapper classes.
  * Use simple structural equality and hashable tuples instead of cryptographic hashing (`sha256`/JSON serialization) for in-memory equivalence checks.
  * Do not introduce custom protocols, wrappers, or abstraction layers unless multiple concrete implementations or genuine runtime state require them.
* **Layer Separation & Decoupled Domain**: Enforce unidirectional boundaries between Presentation/UI, Domain/Business Logic, Data Access/Transport, Contracts/Schemas, and pure Utilities. Keep domain logic isolated from host frameworks, global session state, and UI.
* **Explicit Dependency Injection**: Pass external services, persistence drivers, and I/O handlers explicitly via constructors, factories, or arguments. Prohibit hidden globals, ad-hoc domain file I/O, and hardcoded singletons.
* **Immutability, Fail-Fast & Strict Exception Boundaries**: Prefer immutable domain/transfer models. Prohibit synthetic fallbacks or broad exception swallowing; domain code must fail fast with typed exceptions, while catch-all handling and user error reporting belong at CLI/UI/API boundaries.
* **Centralized Configuration & Single Source of Truth**: Inject operational parameters via typed config objects rather than magic constants or scattered env reads. Maintain one authoritative config file per tool (e.g., unified project manifest rather than shadow dotfiles).
* **Rule of Three Refactoring**: Avoid premature abstraction, but extract and test a shared utility when a pattern, path check, or validation repeats three times ($N \ge 3$).
* **Pragmatic File Size Limits**: Keep files under **~750 lines**; split only along divergent responsibilities (never pad small modules or fragment cohesive declarative tables/schemas).

---

## 4. Robust Code Construction & Quality
* **Flat Control Flow & Guard Clauses**: Use early returns/raises to keep nesting to at most **3 control-flow levels** (`if`/`for`/`while`/`try`) per function. `elif` chains do not add nesting depth, and resource-scoping `with` blocks or a single top-level cleanup `try...finally` do not count as control-flow nesting.
* **Single Level of Abstraction**: Keep orchestration separate from low-level manipulation without fragmenting clear switch/match or declarative blocks.
* **Command-Query Separation (CQS) & Pure Functions**: Separate state-mutating commands from side-effect-free queries; never mutate inputs in-place unless explicitly marked in the function name/contract.
* **No Boolean Behavioral Flags**: Avoid positional booleans that fork unrelated execution paths; split functions or use explicit enums/config objects (keyword-only option flags at API/IO boundaries are fine).
* **Measure Before Optimizing**: Optimize hot paths and algorithmic bottlenecks based on profiling or complexity evidence rather than speculative micro-optimizations.
* **Deterministic Resource & Process Lifecycle**: Manage handles, sockets, memory buffers, and locks via deterministic scoping (`with`/`using`/`try...finally`). Terminate only session-spawned processes whose identity is positively verified (handle or PID + creation time/cmdline)—never via blind port scans or unvalidated PID files.
* **Thread Safety & Atomic State**: Protect shared mutable state with synchronization primitives/channels, make persistent writes atomic and idempotent, and **subscribe before dispatch** in event-driven/async flows.
* **Platform-Agnostic System Access**: Use cross-platform path APIs; avoid hardcoded OS paths, line endings, or shells, and guard native OS calls behind safe environment checks.
* **Actionable Diagnostics & Structured Logging**: Error messages and logs must state (1) what failed, (2) root cause, and (3) recovery steps, using structured loggers rather than raw console prints.
* **Dead Code Elimination**: Remove commented-out code, unreachable branches, unused imports, and dead locals in touched scopes.

---

## 5. UI, Presentation & Integration Standards
* **Decoupled Styling**: Separate presentation styling from execution logic; avoid raw style injection in scripts.
* **Input Sanitization & Output Encoding**: Sanitize and escape external inputs across UI and API boundaries.
* **Asynchronous Resilience**: Refresh view state cleanly on reconnect, wake from sleep, or tab re-focus.
* **Visual & Behavioral Verification**: Verify interactive views empirically for layout correctness and zero runtime console errors.

---

## 6. Version Control & Commit Standards
* **Format**: One subject line, optionally followed by a blank line and concise rationale body (no diff play-by-play).
* **Subject Line**: **<= 50 characters**, capitalized, imperative mood ("Fix", "Add", "Refactor"), no trailing period, prefixed with `[Component]` scope per [`.agents/PROJECT.md`](PROJECT.md) or `KNOWLEDGE.md`.
* **Output Format**: When asked solely for a commit message (or after Section 7 passes), return only the raw commit text without preamble.

---

## 7. Quality Gate & Pre-Commit Audit
* **CI Parity Gate**: For code changes, run the project's central verification script (per [`.agents/PROJECT.md`](PROJECT.md) or `KNOWLEDGE.md`) so formatters, linters, type checks, and tests pass deterministically. Skip for pure docs/comment edits.
* **Subagent Pre-Commit Audit (`pre_commit_auditor`) — Large or Critical Changes Only**:
  * **Default: Skip** for docs/configs, test-only edits, bugfixes, pure mechanical extractions/formatting-only diffs, or changes $< 300$ *functional* lines once CI Parity passes.
  * **Trigger only** for large cross-cutting changes ($\ge 300$ *functional* lines), security/concurrency/process- or RNA-lifecycle logic, or on explicit request (`research` subagent, `Role: "Pre-Commit Auditor (pre_commit_auditor)"`).
  * **Scope**: Check `git diff` strictly for objective `BLOCKER` issues (bugs, boundary breaches, resource/security leaks, missing negative tests).
* **Zero Regression Enforcement**: Commits and pushes remain blocked until CI Parity passes (and `pre_commit_auditor` finds zero `BLOCKER`s, if triggered).

---

## 8. Security, Data Privacy & Repository Hygiene
* **Zero Secret & Privacy Leakage**: Never commit credentials, tokens, keys, or confidential data; use synthetic test data only.
* **Fail-Closed Security Defaults & Untrusted Boundary**:
  * Deny by default when tokens, permissions, or capabilities are missing/unqueryable; never add debug/test backdoors in production handlers.
  * Treat localhost ports as potentially exposed to other local users on multi-user hosts.
  * Canonicalize and confine external/server-provided file paths within allowed root directories before any read, write, or delete.
  * Never interpolate untrusted inputs into shell commands; pass parameters via env vars, files, or structured argument vectors.
* **PII & Data Minimization**: Never log raw PII, sensitive IDs, or full payloads at `INFO` or higher; restrict payload dumps to local `DEBUG`.
* **Binary & Artifact Hygiene**: Never track heavy binaries, weights, build caches, or runtime scratch artifacts; verify `git status` is clean before staging.
