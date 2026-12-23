# OmniMesh Architecture

This document describes the high-level module boundaries, key architectural decisions, and automated verification pyramid behind **OmniMesh**.

## 1. Layering & Module Boundaries

OmniMesh enforces a strict, unidirectional architecture separating Blender UI/presentation, pure domain logic, and multi-engine export pipelines:

```mermaid
flowchart TD
    UI["ui/ — Panels, Popovers, RNA Properties & Operators"]
    Core["core/ — Geometry, LOD, PBR, Rigging, Impostors & MSFS CST"]
    Exporters["exporters/ — UE5, Unity 6 & MSFS 2024 Packagers"]
    Blender["Blender 5.2+ Runtime (bpy / bmesh)"]
    Outputs["Engine Packages (glTF 2.0, FBX, XML, CFG, HLSL)"]

    UI --> Core
    UI --> Exporters
    Exporters --> Core
    Core --> Blender
    Exporters --> Blender
    Exporters --> Outputs
```

* **`ui/` (Presentation & Dispatch):** Registers Blender 5.2+ sidebar panels, preset popovers, RNA property groups, and operators. Translates user intent into domain calls and surfaces structured errors.
* **`core/` (Domain Logic):** Pure algorithms and Blender-runtime operations grouped by responsibility (LOD metrics & generation, topology sanitization, occlusion & slender culling, rigging weight clamping, spatial chunking & HLOD, physics colliders, octahedral impostor baking, PBR packing, and lossless MSFS CST parsing).
* **`exporters/` (Engine Adapters):** Transactional packagers for **Unreal Engine 5**, **Unity 6**, and **Microsoft Flight Simulator 2024**, plus companion HLSL shader templates and engine import scripts.
* **No reverse dependencies:** `core/` and `exporters/` never import from `ui/`. This invariant is enforced automatically on every CI run by [`scripts/audit_architecture.py`](../scripts/audit_architecture.py).

## 2. Collection-First Data Model

Rather than mutating viewport selection or destructive modifier stacks, OmniMesh routes assets via deterministic sibling collections:

* `{Asset}_LOD0` remains the untouched source of truth.
* Generated tiers (`{Asset}_LOD1..k`), colliders (`{Asset}_Colliders`), and technical configuration empties (`{Asset}_Config` — spatial markers, lights, cameras, attachments) live in isolated sibling collections.
* Multi-model packages (`{Asset}`, `{Asset}_Interior`, `{Asset}_{Variant}`) follow the same convention so exporters can package complete hierarchies without manual selection.

## 3. Architectural Decision Records (ADRs)

### ADR-1: Screen-Space Error (SSE) LOD Sizing
* **Context:** Arbitrary decimation percentages produce inconsistent visual quality across assets of vastly different physical scales (e.g., a 15 cm bolt vs. a 40 m hangar).
* **Decision:** Derive world-space decimation tolerances, merge distances, and planar dissolve angles from viewport pixel error bounds and bounding-sphere radius (`core/metrics.py`, `core/lod_generator.py`), with monotonic screen-size tiers and hysteresis for real-time simulation.
* **Trade-off:** Slightly more upfront math than raw ratio sliders, but consistent visual transitions across arbitrary asset scales and scenes with non-1.0 unit scale.

### ADR-2: Lossless Concrete Syntax Tree (CST) for MSFS `.cfg` Files
* **Context:** Standard INI parsers (such as Python's `configparser`) strip comments, reorder keys, collapse custom SDK metadata, and break spaced or repeated MSFS keys (e.g., `lightdef.N`, `[sim_attachment.N]`).
* **Decision:** Implement a dedicated CST parser and serializer (`core/msfs/`, `exporters/msfs_cfg_export.py`) that preserves comments, indentation, encoding/BOM, and untouched SDK parameters losslessly while enforcing monotonic attachment indices and injecting missing spatial keys on write.
* **Trade-off:** Higher parser complexity than `configparser`, eliminated risk of silent SDK config corruption on roundtrip export.

### ADR-3: Explicit `context`/`scene` Passing & Transactional Export Rollback
* **Context:** Direct global `bpy.context` lookups couple domain logic to active UI viewports and break multi-scene baking/timers, while mid-flight export errors risk leaving half-mutated scenes.
* **Decision:** Access Blender's process-wide `bpy.data` datablock pool directly, while passing `context`/`scene` explicitly into domain functions (`core/compat.py`, `core/units.py`). Wrap exporter mutations (temporary `UCX_` renames, `LODGroup` empties, collection/layer visibility, billboard constraints) in `try...finally` rollback guards via `scoped_export_visibility` (`exporters/base.py`).
* **Trade-off:** Explicit scene/context parameters without redundant `blend_data` DI plumbing, keeping multi-scene isolation deterministic and preventing stuck scene state after errors.

### ADR-4: Automated Architecture Gates & Maintainability at Scale
* **Context:** Supporting three moving engine ecosystems (MSFS 2024, Unreal Engine 5, Unity 6) plus a broad asset pipeline inside a single Blender extension creates long-term drift and maintainability risks.
* **Decision:** Enforce structural invariants continuously via [`scripts/audit_architecture.py`](../scripts/audit_architecture.py) (AST checks) and [`scripts/verify_ci.py`](../scripts/verify_ci.py):
  * Zero `bpy.context` leaks in `core/` and `exporters/` (`bpy.data` is accessed directly as Blender's singleton datablock pool).
  * Zero `ui/` imports in `core/` and `exporters/`.
  * Zero bare `except: pass`, unallowlisted `cast(Any, ...)`, or untyped `Any` in domain signatures.
  * Monotonic ratchets on legacy `getattr`/`hasattr` usage and `# type: ignore` directives.
  * Pragmatic file-size cap (`<= 750` lines per module) to keep files focused and reviewable.
  * Strict Pyright static typing and Ruff lint/format checks configured centrally in [`pyproject.toml`](../pyproject.toml).
* **Trade-off:** Occasional refactoring work when modules grow or stubs diverge, keeping regressions localized and caught before merge.

### ADR-5: Deterministic File-Based Pipeline (v1.0 Boundary)
* **Context:** Live-Link sockets, RPC servers, and background daemons introduce security surface, platform fragility, and version-coupled runtime dependencies.
* **Decision:** Keep v1.0 strictly file-based, emitting self-contained engine packages (glTF 2.0, FBX, XML, CFG, HLSL shaders, and UE5/Unity import scripts) that rely on each engine's native auto-reimport/file-watcher.
* **Trade-off:** No live viewport streaming to external editors, in exchange for reproducibility, offline safety, and simpler cross-platform CI.

## 4. Verification Pyramid

OmniMesh validates correctness across multiple runtime layers in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) and [`.github/workflows/release.yml`](../.github/workflows/release.yml):

| Layer | Runtime | Scope | Command |
| :--- | :--- | :--- | :--- |
| **Static & Architecture Gate** | Python 3.12 (Linux + Windows) | Dependency & manifest parity, Ruff lint/format, Pyright, AST architecture audit | `python scripts/verify_ci.py --skip-blender` |
| **Host Unit & Boundary Suite** | `pytest` (Python 3.12) | Pure math, SSE metrics, CST/XML parsers, security/path confinement, error & negative boundaries | `python -m pytest` |
| **Extension Validation** | Blender 5.2+ CLI | Official Blender extension manifest schema, tag allowlist, length & permission checks | `blender --command extension validate .` |
| **Headless In-Blender E2E** | Blender 5.2.5 LTS & 5.3.0 | End-to-end tests exercising real `bpy`/`bmesh`, LODs, normals, rigging, colliders, impostors, UI ops, and exports | `python scripts/run_blender_tests.py --coverage` |
| **Unified Coverage Gate** | Dual-runtime merge | Combined host + headless Blender branch coverage (`>= 81%` required) | `python scripts/verify_ci.py --merge-coverage-only` |
| **Live-Engine Verification** | Opt-in local SDKs (`RUN_LIVE_ENGINE_TESTS`) | Validates generated packages against UE5, Unity 6, and MSFS 2024 `fspackagetool` | `python scripts/test_engine_exports.py` |

## 5. Security & Hygiene Notes

* **Path confinement & atomic writes:** Preset and export file operations canonicalize targets, block symlink escapes and DOS device names, and write atomically via temp-file replace (`core/io_utils.py`).
* **XML safety:** Project scanning rejects DTDs and path-traversal references.
* **No external network runtime:** The Blender add-on operates entirely offline with zero telemetry or network calls.
