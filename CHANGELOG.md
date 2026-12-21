# Changelog

All notable changes to **OmniMesh** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.9.2] - 2026-12-21

### Added
- Automated Blender extension manifest checks in [`scripts/verify_ci.py`](scripts/verify_ci.py) (`check_extension_manifest` + `blender --command extension validate .`) and in both GitHub Actions workflows.
- Headless in-Blender integration tests for vehicle configurator UI operators (`mirror_vehicle_marker`, `look_through_vehicle_camera` / `restore_scene_camera`, `add_vehicle_attachment`, `import_msfs_lights`).

### Changed
- Aligned minimum supported Blender version to **5.2 LTS** (`blender_version_min = "5.2.0"`) across `blender_manifest.toml`, documentation, and packaging scripts to match the CI matrix (Blender 5.2.5 LTS & 5.3.0).
- Comprehensive hardening across `core/`, `exporters/`, `ui/`, and `scripts/`: tightened typing, explicit `blend_data` dependency injection, exception boundaries, and function complexity/nesting limits.

### Fixed
- Fixed `blender_manifest.toml` compliance issues (`tagline` and `[permissions].files` shortened to `<= 64` characters; replaced invalid tags `"Export"` / `"Optimization"` with Blender's allowed `"Import-Export"` tag).
- Fixed cross-platform test failures on Linux CI in `test_impostor_preview.py`, `test_lod_presets.py`, and `test_texture_relinker.py`.

## [0.9.1] - 2026-12-09

### Added
- Dynamic optional LOD tier count and impostor integration as `{Asset}_LODn` inside Blender discovery, simulator, and per-engine export.
- Restored `build.bat` release packaging wrapper and updated MSFS camera CST export metadata.

### Changed
- Scoped LOD1 mesh sanitization and welded vertices by Screen-Space Error (SSE); switched to clean Collapse QEM decimation.
- Kept LOD cards expanded by default and decoupled the standalone Modify impostor popover.
- Rewrote `README.md` with clear 4-tab workflow documentation and test-backed capability matrix.

### Fixed
- Fixed LOD simulator and side-by-side preview alignment, collider generator accuracy/performance, and impostor re-bake cleanup and tile preview.

## [0.9.0] - 2026-12-07

### Added
- Initial preview release featuring the 4-tab Blender workflow (**Import**, **Modify**, **LODs**, **Export**), Screen-Space Error LOD generation, topology sanitization, physics colliders (`ACD / UCX`), 8-way & octahedral impostors, PBR texture packing, skeletal weight clamping, and multi-engine export for **MSFS 2024**, **Unity 6**, and **Unreal Engine 5**.
- Full dual-runtime CI pipeline (Ruff, Pyright, AST architecture audit, host `pytest`, and headless Blender integration tests).
