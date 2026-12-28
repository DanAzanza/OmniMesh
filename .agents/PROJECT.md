# OmniMesh Project Knowledge & Architecture Specification

> **Scope**: OmniMesh (LOD-Tool) architectural specifications, verification gates, module boundaries, and multi-engine export contracts.
> **Cross-Reference**: For universal Blender platform invariants, C-API memory rules, and RNA lifecycle traps, refer to [`.agents/BLENDER_KNOWLEDGE.md`](BLENDER_KNOWLEDGE.md).
> **Public Overview**: Keep [`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) (layering diagram, high-level ADRs, verification pyramid) in sync on major architectural changes.

---

## Product Vision & Scope Principle

* **Swiss Army Knife for Game Asset Production**: OmniMesh provides the essential, practical production tools across the full asset pipeline (import, cleanup, chunking, physics colliders, impostors, LODs, rigging, and multi-engine packaging) directly inside Blender. Users who need deep, specialized capabilities beyond those essentials should pair or replace individual stages with dedicated tools (such as Simplygon or InstaLOD).
* **Intentional Breadth**:
  * Do **not** propose removing features, shrinking the toolset, or labeling any feature as `experimental` or `beta`.
  * Do **not** elevate a single "core workflow" over the other pipeline stages.
* **Maintainability at Scale**: Maintainability across OmniMesh's multi-engine breadth is enforced through strict static gates (`audit_architecture.py`, Pyright, Ruff), modular `<= 750`-line files, decoupled layers, and dual-runtime automated tests (host + headless Blender) rather than shrinking feature scope.
* **In-Feature Scope Discipline**: Reject speculative additions and scope creep inside individual features beyond their essential scope unless the user explicitly requests them.
* **v1.0 Packaging & Connectivity Boundary**: OmniMesh v1.0 is strictly a **deterministic, file-based** asset pipeline relying on each engine's native auto-reimport/file-watcher (zero Live-Link, socket, RPC, or remote-execution bridges; Batch Folder Export is explicitly deferred to v2.0). Keep preset UI inline rows (`[Preset] [Gear] [Duplicate] [Delete]`) intact.
* **Material Reduction Over LOD Atlas Baking**: On deep LODs, `consolidate_micro_materials` (`core/materials.py`, `area_crit`) consolidates low-area slots onto existing dominant `LOD0` materials (~2–3 shared materials) instead of baking new LOD texture atlases. Because dithered LOD cross-fades render `LOD_i` and `LOD_{i+1}` simultaneously, reusing the `LOD0` material pool prevents extra VRAM consumption and cross-fade draw-call/state-change spikes that a separate LOD atlas would introduce.
* **UE5 Positioning (Nanite Static & Classic / Non-Nanite)**:
  * **UE5 Nanite Workflow (Static Assets)**: Mesh cleanup, unit normalization, `UCX_` collision hull generation, ORM texture packing, and 1-click **Enable Nanite** export (`LOD0` + `UCX_` FBX without `LODGroup` wrapper + `build_nanite=True` / `import_mesh_lods=False` in `{Asset}_ue5_import.py`).
  * **UE5 Classic / Non-Nanite Workflow**: Full SSE LOD chains, Octahedral Impostors, and **Spatial Chunking** specifically serve **VR/XR, Mobile, simulation targets, translucent/masked, and rigged/skeletal assets** (standard flatscreen UE5 scenes rely on Nanite and UE5's Mesh-Terrain rather than manual spatial chunking).
* **MSFS 2024 Special Materials Scope & v2.0 Deferral**: `exporters/msfs_gltf_patcher.py` injects core MSFS 2024 glTF 2.0 extensions (`Invisible`, `Decal`, `Windshield/Glass`, `Day/Night Emissive`) post-export using explicit tags/presets first (`STANDARD` strictly blocks name-heuristic overrides) and name heuristics only as fallback. Specialized multi-layer shader graphs (wiper/rain masks, parallax interiors) stay out of v1.0 scope, and headless batch-folder processing is deferred to **v2.0**.
* **Per-Feature Quality Bar**: Every feature must pair (1) a documented scope contract below, (2) automated behavior/quality tests, (3) negative/boundary tests, and (4) manual verification in Blender.

### Feature Scope Contracts

| Feature | Essential scope (included) | Out of scope (use specialized tools) | Acceptance tests |
| :--- | :--- | :--- | :--- |
| Engine Project Import (MSFS 2024) | Scan `PackageDefinitions`/`model.cfg`/XML, multi-LOD glTF import, spatial/lights/cameras/attachments | Binary BGL/compiled package decompilation | [`tests/in_blender/test_msfs_pipeline.py`](../tests/in_blender/test_msfs_pipeline.py), [`tests/in_blender/test_msfs_cfg_roundtrip_pipeline.py`](../tests/in_blender/test_msfs_cfg_roundtrip_pipeline.py) |
| PBR Texture Set Import | Filename/slot matching, sRGB/Non-Color setup, ORM/MaskMap/COMP demux, DX↔GL normal flip | Material authoring, procedural substance synthesis | [`tests/in_blender/test_pbr_pipeline.py`](../tests/in_blender/test_pbr_pipeline.py), [`tests/test_textures.py`](../tests/test_textures.py) |
| Mesh Sanitization & Interior/Slender Culling | Degenerate/bowtie/loose cleanup, optional transform apply, occlusion & slender culling | Full retopology / quad remeshing | [`tests/in_blender/test_cleanup_pipeline.py`](../tests/in_blender/test_cleanup_pipeline.py), [`tests/in_blender/test_geometry_prep_and_cleanup_ops_pipeline.py`](../tests/in_blender/test_geometry_prep_and_cleanup_ops_pipeline.py) |
| Material Cleanup | Shader-AST deduplication, orphan node/slot pruning, missing texture relinking, `LOD0` material-pool reduction (`area_crit`) | Baking new per-LOD multi-UV atlases (avoids cross-fade VRAM/draw-call spikes) | [`tests/in_blender/test_material_pipeline.py`](../tests/in_blender/test_material_pipeline.py) |
| Spatial Chunking & HLOD | 2.5D grid/adaptive partitioning, seam vertex pinning, HLOD merge | Streaming runtime world-partition orchestration | [`tests/in_blender/test_spatial_chunking_pipeline.py`](../tests/in_blender/test_spatial_chunking_pipeline.py), [`tests/in_blender/test_chunk_and_hlod_ops_pipeline.py`](../tests/in_blender/test_chunk_and_hlod_ops_pipeline.py) |
| Physics Colliders (ACD/UCX) | Convex decomposition & hull budget clamping (`UCX_`) | Cloth/soft-body/ragdoll physics authoring | [`tests/in_blender/test_collision_pipeline.py`](../tests/in_blender/test_collision_pipeline.py) |
| Billboard & Octahedral Impostors | 8-way & octahedral atlas bake, gutter dilation, GL/DX export repacking | Runtime foliage wind/vertex-shader authoring | [`tests/in_blender/test_impostor_pipeline.py`](../tests/in_blender/test_impostor_pipeline.py), [`tests/in_blender/test_shader_deep_baking_pipeline.py`](../tests/in_blender/test_shader_deep_baking_pipeline.py) |
| Interaction Triggers & Vehicle Configurator | `{Asset}_Config` spatial/light/camera/attachment empties & vehicle helpers | Flight-dynamics tuning or cockpit logic scripting | [`tests/in_blender/test_msfs_cfg_roundtrip_pipeline.py`](../tests/in_blender/test_msfs_cfg_roundtrip_pipeline.py) |
| Perceptual SSE LOD Generation | `%`-based SSE bound, coupled tolerances, QEM + custom normal reprojection, monotonic tiers | Cage-based Simplygon/InstaLOD remeshing | [`tests/in_blender/test_lod_generation_pipeline.py`](../tests/in_blender/test_lod_generation_pipeline.py), [`tests/in_blender/test_normals_pipeline.py`](../tests/in_blender/test_normals_pipeline.py) |
| Skeletal Rig Clamping & Bone Pruning | 4/8 bone weight clamping, sum=1.0 guard, distal leaf-bone pruning, shape-key purge | Rigging/retargeting or animation retiming | [`tests/in_blender/test_rigging_pipeline.py`](../tests/in_blender/test_rigging_pipeline.py) |
| Live Simulator & LOD Preview | 10 Hz viewport distance simulator, virtual distance scrubber, side-by-side layout | Final engine shader/lighting parity preview | [`tests/in_blender/test_simulator_pipeline.py`](../tests/in_blender/test_simulator_pipeline.py) |
| Export MSFS 2024 | Multi-model glTF 2.0 + core `ASOBO_*` extension patcher (`Invisible`, `Decal`, `Windshield/Glass`, `Day/Night Emissive`), `ModelInfo` XML (`minSize`), lossless CST `.cfg` sync, COMP textures | `fspackagetool` package compilation / Steam launch, specialized multi-layer shaders (wiper masks, parallax) | [`tests/in_blender/test_msfs_export_contracts_pipeline.py`](../tests/in_blender/test_msfs_export_contracts_pipeline.py), [`tests/test_msfs_gltf_patcher.py`](../tests/test_msfs_gltf_patcher.py) |
| Export Unity 6 | FBX `LODGroup` hierarchy, URP Metallic / HDRP MaskMap packing, `OmniMeshPostprocessor.cs`, HLSL | Addressables / AssetBundle packaging | [`tests/in_blender/test_engine_export_and_simulator_pipeline.py`](../tests/in_blender/test_engine_export_and_simulator_pipeline.py) |
| Export Unreal Engine 5 | Nanite static export (`Enable Nanite`: `LOD0` + `UCX_` + `build_nanite=True` script) & Classic/Non-Nanite `SM_`/`SK_` FBX (VR/XR, Mobile, sim, masked/translucent, rigged), `UCX_` colliders, ORM packing, `{Asset}_ue5_import.py`, HLSL guide | PCG / UnrealPak cooking (manual chunking not aimed at flatscreen Nanite/Mesh-Terrain scenes) | [`tests/in_blender/test_engine_export_and_simulator_pipeline.py`](../tests/in_blender/test_engine_export_and_simulator_pipeline.py), [`tests/test_ue5_nanite_export.py`](../tests/test_ue5_nanite_export.py) |

---

## 0. Repository Gates & Workflow Contracts

### 0.1 Central Pre-Commit Verification Gate
The central verification script required by `AGENTS.md` Section 7 supports a two-tier local CI workflow:

* **Tier 1 — Fast Local Commit Gate**:
  * Run `python scripts/verify_ci.py --skip-blender` (dependency parity, manifest check, Ruff lint & format, Pyright, `audit_architecture.py --strict`, and full host `pytest`).
  * Whenever a commit modifies Blender runtime behavior (`bmesh`, modifiers, `depsgraph`, operators, scene-graph, or exporters), also run the relevant targeted in-Blender test(s) via `python scripts/run_blender_tests.py --filter <module_or_test_name>` (auto-skips the extension ZIP smoke test when `--coverage` is not set).
* **Tier 2 — Pre-Push & GitHub Actions Full Gate**:
  * Before every `git push` (manually or automatically via `python scripts/install_git_hooks.py`), run `python scripts/verify_ci.py --require-blender` (full static gates + host tests + Blender extension validation + full in-Blender suite + unified `>= 81%` coverage merge).
  * GitHub Actions (`.github/workflows/ci.yml`) always executes the full dual-runtime verification matrix unconditionally.

```bash
python scripts/verify_ci.py --skip-blender                              # Tier 1 (fast commit gate)
python scripts/run_blender_tests.py --filter <module_or_test_name>      # Tier 1 (targeted Blender test)
python scripts/verify_ci.py --require-blender                           # Tier 2 (full pre-push gate)
```

* **Dual-Runtime Test Architecture & Coverage Ratchets**:
  1. *Host Unit Tests (`tests/`)*: Fast pytest suite covering pure Python logic, fault injection, and headless UI draw/GPU doubles (`tests/conftest.py` provides canonical `MockVector`, `MockQuaternion`, `MockMeshObject`, and `MockAction` test doubles). The authoritative coverage floor is enforced by the Unified Dual-Runtime Coverage Gate (`>= 81%`), not a host-only ratchet.
  2. *In-Blender Integration Tests (`tests/in_blender/`)*: Headless integration tests running inside a live Blender C-runtime via `scripts/run_blender_tests.py`. `tests/in_blender/runner.py` auto-discovers `tests/in_blender/test_*.py` deterministically, and `ensure_extension_zip` detects missing or stale source mtimes via `_is_zip_stale` and auto-rebuilds `dist/omnimesh-v*.zip` automatically before full/smoke runs.
  3. *Unified Coverage Gate*: `scripts/verify_ci.py` merges both coverage databases and enforces the configured unified coverage floor (`--fail-under` in `scripts/verify_ci.py`).
  4. *Headless UI Operator Mock Contract*: Host UI operator tests bind `bpy.data` via `patch_bpy_data` (`tests/conftest.py`) and initialize `StringProperty` fields explicitly on manually instantiated operators (`op.filepath = ""`) rather than bending production code for incomplete mocks.
  5. *New-Test Placement Policy (No Legacy Rewrite)*: Governs all new features and bugfixes:
     * **Pure Python Unit Tests (`tests/`, zero `bpy` mocks)**: Default for pure domain logic, math/metrics (`core/units.py`, `core/metrics.py`), JSON/CFG/XML parsers/patchers (`exporters/msfs_gltf_patcher.py`, `core/msfs/*_cst.py`), and file I/O helpers (`core/io_utils.py`).
     * **In-Blender Integration Tests (`tests/in_blender/`) — Default for Blender API & Exporters**: Default for any new feature or bugfix touching real Blender objects, `bmesh`, modifiers, `depsgraph` transforms/parenting (`Keep Transform`, constraints), collection visibility, operators, or real FBX/glTF/CFG export pipelines. Prefer a short real headless-Blender test over heavy `MagicMock` harnesses.
     * **Scoped `bpy`-Mock Tests (`tests/`) — Explicit Exceptions Only**: Use `fake-bpy-module`/mock doubles only where headless `blender -b` cannot execute the code path (N-Panel/popover UI layout draws, `GPUOffScreen` OpenGL/Vulkan rasterization paths) or for deterministic OS/fault injection (e.g., AV lock retries, missing external binaries, malformed runtime errors).
     * **No Legacy Test Churn**: Apply this policy strictly to new tests and touched bugfixes; do NOT rewrite the existing passing host test suite into in-Blender tests.
  6. *Shared Native Blender Mesh-Health Inspector (`tests/in_blender/mesh_health.py`)*: Pipeline tests and Visual QA share `snapshot_lod0_state`, `inspect_collection_mesh_health`, `assert_collection_mesh_health`, and `iter_collection_meshes` (recursing sub-collections while excluding descendant `*_LOD1+` tiers) to verify `LOD0` immutability, non-mutating `mesh.validate()`, finite verts/normals/UVs, non-degenerate area, material index bounds, and zero leftover generation modifiers.
  7. *Opt-In GUI Visual Regression QA (`scripts/run_visual_qa.py`)*: Deterministic GUI-Blender harness (no VLM/MCP) generating 512 px wireframe contact sheets, silhouette IoU, cropped N-Panel UI captures, and Golden-Reference diffs (`--update-baselines`, `--no-baseline-check`). Strictly opt-in/manual — never add GUI runs to `verify_ci.py` or GitHub Actions. Only canonical `qa_baselines/default_fixture/` is tracked in Git; custom `--blend-file` baselines under `qa_baselines/*` stay `.gitignore`d.
* **Pinned Dev & CI Lockfile (`requirements-dev.lock`)**: Development and CI toolchains are pinned in `requirements-dev.lock`; keep it synchronized with `pyproject.toml` whenever dependencies change.
* **Large 3D Binary Asset Limit**: Model files (`.blend`, `.fbx`, `.gltf`, `.bin`, `.dds`) and raw textures must not exceed **50 MB** in Git tracking. Temporary bake scratch files and `.coverage*` artifacts must remain `.gitignore`d.

### 0.2 Git Commit Scope Mapping
Repository-specific component scopes required by `AGENTS.md` Section 6:
* `[Core]`: Core LOD decimation engine, modifier pipeline, impostor baking, property groups (`core/`).
* `[Impostor]`: Specialized octahedral/ortho impostor baking and repacking changes (or `[Core]` when cross-cutting).
* `[Exporters]`: Target engine exporters (MSFS 2024, Unreal Engine 5, Unity 6) (`exporters/`).
* `[UI]`: 3D Viewport N-Panels, custom UILists, modal operators, popovers (`ui/`).
* `[Tests]`: Test suite, test fixtures, headless Blender test runners (`tests/`, `scripts/test_engine_exports.py`).
* `[QA]`: Opt-in GUI visual regression harness, metrics, and canonical golden baselines (`scripts/*visual_qa*`, `qa_baselines/default_fixture/`).
* `[CI]`: Quality gate scripts, GitHub Actions workflows (`scripts/`, `.github/`).
* `[Docs]`: Repository documentation and agent knowledge specifications (`README.md`, `CONTRIBUTING.md`, `.agents/`).

### 0.3 Architecture Audit (`scripts/audit_architecture.py`) & Type Checking Contracts
* **Single Source of Truth for Ratchet Baselines**: Monotonic ceilings for `# type: ignore` suppressions in domain modules (locked at `0`), `hasattr`/`getattr` calls, log-only exception handlers in domain modules (`core/` & `exporters/`), and local `: Any` assignments (locked at `0`) are maintained in `scripts/audit_architecture.py`, while the scoped `ALLOWED_CAST_ANY` and `LOG_ONLY_EXCEPT_ALLOWLIST` allowlists live in `scripts/audit_allowlists.py` (imported by `scripts/audit_architecture.py`).
* **Audit Integrity**:
  * Every audit rule must catch semantic evasions (`getattr(bpy, "context")`, `cast(Any, bpy.ops).lod_tool`, `except` blocks that only log without re-raising or handling) rather than bare syntax alone.
  * Never document "safe" workarounds for banned patterns; legitimate exceptions require a narrow, named allowlist entry in `scripts/audit_allowlists.py`.
  * Never loosen an audit rule in the same change that makes failing code pass it.
  * Audit checks inspect semantic evasions across aliased Blender imports, nested container annotations (including stringified `Any`), legacy `lod_tool.*` operator IDs in `ui/`, and `# pyright:` / `# type: ignore` suppressions in `core/` or `exporters/`. Refer to `scripts/audit_architecture.py` as the single source of truth for exact rule identifiers and ratchet ceilings.
* **`pyrightconfig.json` Ban**: Pyright silently prioritizes `pyrightconfig.json` over `[tool.pyright]` in `pyproject.toml`. Keep `pyproject.toml` as the sole configuration file.
* **Strict Typing & `Any` Ban in Domain Modules**: Domain signatures and local variable annotations in `core/` and `exporters/` must use concrete stub types (`bpy.types.Object`, `bpy.types.Context`, `bmesh.types.BMesh`) or structural protocols (`LODTierProtocol`, `LODSettingsProtocol`, `QuaternionLike`) under `TYPE_CHECKING`. `cast(Any, ...)` is restricted to `ALLOWED_CAST_ANY` in `scripts/audit_allowlists.py` for verified Blender stub defects (cataloged in `BLENDER_KNOWLEDGE.md` §3); runtime operator dispatch is encapsulated in `core/compat.py`.
* **Sanctioned File-Level Suppression**: `# pyright: reportInvalidTypeForm=none` is permitted only in UI modules declaring RNA properties (`ui/*_ops.py`, `ui/properties/`), never in `core/` or `exporters/`.

### 0.4 Cross-Platform Path & CI Test Invariants
* **Blender 5.x Minimum Baseline**: Legacy Blender 4.x compatibility is dropped (`blender_manifest.toml` locks `blender_version_min = "5.2.0"`). Keep `version` synchronized between `blender_manifest.toml` and `pyproject.toml`. CI headless runners baseline against Blender 5.2.5 LTS + 5.3.0 (`linux-x64`) with a 3-attempt `apt-get` retry loop in `.github/workflows/`. Host CI (`lint-and-typecheck`) intentionally pins Python `3.12` to match Blender's embedded Python baseline, while actual Blender runtime compatibility is verified by `blender-tests`.
* **POSIX `os.path.splitdrive` Trap on Windows Paths**: On Linux runners, `os.path.splitdrive("C:/...")` returns `("", "C:/...")`. Cross-platform utilities comparing drive roots or computing blend-relative paths (`//`) must use `split_drive_portable` (`core/io_utils.py`).
* **Windows CI 8.3 Short Directory Aliasing (`RUNNER~1` vs `runneradmin`)**: On Windows GitHub Actions runners, `tempfile.mkdtemp()` returns 8.3 short paths, whereas `Path(p).resolve()` returns long paths. Test assertions comparing temporary paths must canonicalize via `Path(...).resolve()`.
* **Cross-Platform Subprocess Invocations**: Never hardcode Windows shells (`["cmd.exe", "/c", ...]`) in workers or tests; invoke `[sys.executable, "-c", "..."]` directly so Linux CI runners succeed.

### 0.5 Backward Compatibility Policy
* **No Backward Compatibility**: OmniMesh does **not** maintain backward compatibility for legacy Blender 4.x versions, older config/preset schemas, or deprecated internal APIs and operator IDs. Break cleanly and delete obsolete shims, legacy fallbacks, and migration code rather than carrying compatibility layers.

---

## 1. Project Architecture & Module Boundaries

### 1.1 Layer Separation & Dependency Injection
* **Unidirectional Layer Boundaries**:
  * `ui/`: Presentation layer, 3D viewport panels, modal operators. Gathers user parameters and dispatches commands.
  * `core/`: Core decimation algorithms, impostor generation, mesh merging (`core/mesh_merge.py`), hierarchy helpers, and LOD chain calculators.
  * `exporters/`: Engine packaging logic (MSFS 2024, UE5, Unity 6) with transactional scene-graph rollback.
* **Zero Global `bpy.context` Reads in Domain (`core/`, `exporters/`)**:
  * Domain modules access `bpy.data` directly as Blender's process-wide singleton datablock pool, but must **never** read `bpy.context` directly or indirectly (`getattr(bpy, "context")`).
  * `context`/`scene` must be injected explicitly from the presentation/CLI boundary so multi-scene baking, timers, and headless runs remain isolated and deterministic.
* **Fail-Fast Domain Errors & UI Boundaries**: Domain modules (`core/`, `exporters/`) fail fast with typed `OmniMeshError` subclasses (`core/exceptions.py`) rather than swallowing failures via log-and-return fallbacks; boundary error handling and user reporting (`self.report({"ERROR"}, ...)` / status tuples) belong in `ui/` operators or the `ExporterManager` facade.
* **UI Layout, Popover & Persistence Conventions**:
  * **Engine-Agnostic Pre-Export Workflow**: Asset preparation stages (`Import`, `Modify`, `LODs`) remain engine-agnostic; `target_engine` is scoped strictly to Export presets (`OMNIMESH_PT_popover_export_preset` / `ui/properties/callbacks.py`) so assets are prepared once and targeted at export time (generic vehicle helpers and MSFS CFG Sync live under `Vehicle & Asset Helpers` inside `Vehicle & Asset Configurator` in `Modify`).
  * **Canonical Impostor Bake vs. Export-Time Repacking**: `LOD_OT_generate_impostor` always bakes a neutral Metalness/OpenGL master texture set independent of `pbr_export_preset` or `target_engine`; engine-specific channel repacking and normal conventions (DirectX vs. OpenGL) run exclusively at export time or via `Pack PBR Textures`.
  * **Preset Row Layout**: Across all preset controls (Model Import, PBR Import, Configurator, LOD, Export), order buttons strictly as `[row.prop(..., "preset")] [row.popover(..., icon="PREFERENCES")] [DUPLICATE] [DELETE]`.
  * **Popover Space & Options-Only Rule**: Popovers (`OMNIMESH_PT_popover_*`, including `ui/popover_presets.py`) manage configuration properties and toggles only—never embedding mutating `.operator(...)` buttons, destructive execution buttons, or `bpy.app.timers.register` side effects inside `draw()`. Action rows paired with a popover in narrow N-Panels must hold at most **one** primary operator button so the gear icon is never clipped.
  * **Centralized RNA Lifecycle & Reentrancy Guards**: UI modules register and unregister Blender RNA classes exclusively via `register_classes` / `unregister_classes` (`ui/rna_helpers.py`), and bidirectional preset/property callbacks or state restorations must execute under `PresetSyncGuard` / `StateRestorationGuard` (`ui/properties/guards.py`) to prevent recursive RNA update cascades. New extension submodules must be listed in topological dependency order inside `_SUBMODULE_NAMES` (`__init__.py`).
  * **Operator vs. RNA Property Naming Contract**: All operator `bl_idname`s use the unified `omnimesh.*` namespace (`bpy.ops.omnimesh.*`), whereas persistent RNA property groups intentionally remain mounted at `scene.lod_tool` / `obj.lod_tool` / `mat.lod_tool`.
  * **Clean Path Initialization & Auto-Persistence**: Path properties (`DIR_PATH`, `FILE_PATH`) default to `""` (avoiding `//` relative path freezes per `BLENDER_KNOWLEDGE.md` §6) and auto-synchronize via `ui/properties/callbacks.py` to `user_state.json`.
  * **Shared UI & CFG Helper Single Sources of Truth**: Reuse existing helpers rather than duplicating them:
    * `ui/utils.py`: `resolve_ui_path(raw_path, context)` (central `//` path resolution without Windows UNC freezes).
    * `ui/vehicle_helpers.py`: MSFS vehicle operator helpers (`find_scene_datum`, `apply_object_parent`, `acquire_updated_depsgraph`, `read_attachment_local_matrix`, `iter_view3d_regions`, `resolve_cfg_filepath`).
    * `exporters/_msfs_cfg_helpers.py`: CFG transform and sanitization helpers (`read_obj_euler_xyz`, `relative_pos_bu`, `light_rel_pos_bu`, `sanitize_tag_value`).

### 1.2 Vehicle & Interactive Asset Scene-Graph Invariants
* **Unified Scene Data Model (`{AssetName}_Config`)**:
  Configuration metadata is decoupled from render geometry and stored in dedicated sibling Outliner collections alongside `{AssetName}_LOD0`. Decimation engines, mesh mergers, and render LOD generators must never mutate, decimate, or ingest objects in `{AssetName}_Config`:
  * **`Spatial` Subcollection**: Empties for Datum Origin, Center of Gravity (CG), aerodynamic reference points, ground contact points, scrape points, and fuel tank centroids.
  * **`Lights` Subcollection**: Photometric light empties with custom RNA parameters (color temperature K, lumen intensity, beam angle, attenuation radius, flash timing profiles).
  * **`Cameras` Subcollection**: Camera empties for pilot/driver eyepoints, instrument inspection zooms, exterior orbit pivots, and chase camera anchors.
  * **`Interaction` Subcollection**: Bounding box and hull empties defining VR/mouse click trigger volumes, grab handles, and switch articulation limits.
* **Serialization & Geometry Isolation Boundaries**:
  * **MSFS 2024 Serialization**: `MSFSExporter.export_project_package()` delegates to `exporters/msfs_cfg_export.py` for non-scenery assets to automatically export `{AssetName}_Config` into `{package_root}/config/*.cfg` (`flight_model.cfg`, `systems.cfg`, `cameras.cfg`, `attached_objects.cfg`), supporting both lossless CST roundtrip updates and greenfield synthesis.
  * **Geometry Export Isolation**: Mounting sockets (`ATTACH_POINT_*`) in LOD0 are preserved in exported glTF meshes for attachment rigging, whereas `{AssetName}_Config` empties and attachment instances are filtered out during mesh export.

### 1.3 LOD & Visibility Culling Invariants
* **Strict Per-Object Visibility Boundary (No Multi-Mesh Occlusion)**: Separate Blender objects map 1:1 to movable scene-graph nodes in target game engines (MSFS 2024, Unity 6, UE5 — e.g., doors, trunk lids, flaps, gear doors). Cross-object depth occlusion must never be added because it would erase interior geometry revealed when those nodes articulate at runtime; static sub-parts must be merged beforehand via Modify's static merge tool (`merge_static_lod0_meshes` in `core/mesh_merge.py`).
* **Automatic Rigged / Skinned Mesh Guard**: Objects driven by an `ARMATURE` modifier or parented directly to an `ARMATURE` can deform or displace submeshes relative to one another at runtime and therefore automatically bypass interior/visibility culling (`_is_rigged_or_skinned` in `core/occlusion.py`); rigid `EMPTY`-parented meshes remain eligible for per-object culling.
* **Unified `tau_sse`-Coupled GPU Visibility Culling**: Offscreen GPU face-ID rasterization (`core/gpu_occlusion.py`) scales orthographic resolution dynamically via $N = \operatorname{clamp}(\operatorname{round}(2.1 \cdot r / \Delta_{\text{world}}), 32, 1024)$ in aligned local coordinates (with $\Delta_{\text{world}}$ capped by `MAX_RELATIVE_CULL_FRACTION` in `core/slender.py`), accumulating pixel hits via `np.bincount` with whole-island coverage filtering (`min_island_pixels`, `ISLAND_ONLY` + largest-island extinction protection) to purge both occluded interiors and sub-pixel thin parts in one pass. CPU Dual-BVH + `cull_slender_features` (`core/slender.py`) remain the deterministic headless/CI fallback (do not replace GPUOffScreen flat face-ID rendering with EEVEE/Workbench renders due to anti-aliased ghost IDs and identical headless GPU context limits).

---

## 2. Multi-Engine Export Pipelines & Target Engine Contracts

### 2.1 Live Engine Subprocess Gating & CLI Execution
* **Live Engine Subprocess Gating (`RUN_LIVE_ENGINE_TESTS`)**: Headless unit tests must gate live game engine subprocesses behind `RUN_LIVE_ENGINE_TESTS` to avoid 4–5s editor startup latency during standard test runs. Run `python scripts/test_engine_exports.py` to validate all 3 engine export pipelines end-to-end.
* **Engine Headless CLI Execution**:
  * **Unity 6**: `unity run <project_dir> --editor-version <installed_ver> -- -nographics`. Never pass `-quit` or `-batchmode` after `--`.
  * **Unreal Engine 5**: `UnrealEditor-Cmd.exe <Project.uproject> -run=pythonscript -script="<script>.py" -nullrhi -nosound -unattended`. Colliders: `UCX_{Asset}_{Index}`.
  * **MSFS 2024**: `fspackagetool.exe <Project.xml> -forcesteam -nopause` with `stdin=subprocess.DEVNULL`. Steam installs require `fspackagetool_overrideExePath.txt`. All interior references in `model.cfg` must use POSIX forward slashes (`interior=../model/{Interior}.xml`).
* **Local Live-Engine Test Setup (Temp Projects Permitted)**:
  * **Unreal Engine 5.9**: `C:\Program Files\Epic Games\UE_5.9\Engine\Binaries\Win64\UnrealEditor-Cmd.exe`
  * **Unity 6 (`6000.6.8f1`)**: `C:\Program Files\Unity\Hub\Editor\6000.6.8f1\Editor\Unity.exe`
  * **MSFS 2024 (Steam)**: `C:\MSFS 2024 SDK\Tools\bin\fspackagetool.exe` (`-forcesteam -nopause`, `fspackagetool_overrideExePath.txt` present)

### 2.2 Exporter Hierarchy, Rollback & Sockets
* **Transactional Scene-Graph Rollback (`try...finally`)**: Exporters mutating object names (`UCX_`) or parenting meshes to temporary `LODGroup` empties must record original state in dictionaries, run export in `try:`, raise `ExportPipelineError` on deep failures, and restore original hierarchy and names in `finally:`. The public facade (`ExporterManager.export_asset`) catches `ExportPipelineError`, logs structured context, and returns `(False, str(e))`.
* **Export Visibility & Multi-Scene Isolation**: All exporters must wrap collection/layer visibility restoration and billboard constraint muting in `scoped_export_visibility` (`exporters/base.py`), capture pre-export world transforms prior to constraint muting or billboard rotation resets (see `BLENDER_KNOWLEDGE.md` §6), and pass `use_active_scene=True` to `bpy.ops.export_scene.gltf` (`exporters/msfs_export.py`, per `BLENDER_KNOWLEDGE.md` §1.1).
* **Multi-LOD Pivot & Origin Parity on Impostors**: All engine LOD parsers require all tiers to share the exact same pivot translation (`(obj.matrix_world.translation - lod0_pivot).length <= 1e-4`). Center impostors in local BMesh space rather than offsetting object location.
* **MSFS XML `minSize` Lower-Bound Invariance**: In MSFS XML, `<LOD minSize="X">` is the lower-bound exit threshold, whereas OmniMesh `tier.screen_size_pct` is the upper-bound entry threshold. LOD0 is always 100%, and LOD $i$ receives `lod_infos[i - 1].min_size`.
* **Central Scene Unit Conversion (`core/units.py`)**: All BU ↔ meter/feet transforms, vehicle operators, glTF scale normalization, and non-meter FBX/CFG diagnostics use `core/units.py` (`get_scene_unit_scale`, `get_parent_world_scale`, `bu_to_meters`, `meters_to_bu`) as the single source of truth for `scene.unit_settings.scale_length != 1.0`.
* **Scene Unit Scale Normalization**: Never assume `1 BU == 1 m`; MSFS operators and CFG/XML serializers must normalize `scene.unit_settings.scale_length` via `core/units.py`, and UE5/Unity FBX exporters must apply `apply_unit_scale=True` with `FBX_SCALE_ALL`.
* **MSFS 2024 `attached_objects.cfg` CST Serialization Invariants**:
  * `attach_offset` coordinates in `[sim_attachment.N]` are strictly relative to the mounting socket empty (`attach_to_node`), never aircraft datum.
  * Official SDK samples frequently omit `attach_offset` and `attach_pbh` when zero. The Concrete Syntax Tree (CST) serializer must dynamically flush missing spatial keys upon section transition (or EOF) when non-zero coordinates exist, preserving comments, indentation, and custom SDK parameters losslessly.
  * Newly synthesized attachments must enforce gapless, monotonically increasing integer headers (`[sim_attachment.0]`, `[sim_attachment.1]`, ...).
