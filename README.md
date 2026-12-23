# OmniMesh 🚀
### All-in-One 3D Mesh Optimization, Physics Collision, LOD & Multi-Engine Export Pipeline for Blender (5.2+)

[![Blender 5.2+](https://img.shields.io/badge/Blender-5.2%2B-E87D0D?logo=blender&logoColor=white)](https://www.blender.org/)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg)](LICENSE)
[![OmniMesh CI](https://github.com/DanAzanza/OmniMesh/actions/workflows/ci.yml/badge.svg)](https://github.com/DanAzanza/OmniMesh/actions/workflows/ci.yml)
[![Engines](https://img.shields.io/badge/Engines-MSFS%202024%20%7C%20UE5.4%2B%20%7C%20Unity%206-purple.svg)]()

**OmniMesh** is a deterministic, open-source 3D asset optimization and game-engine export pipeline built directly inside **Blender 5.2+**.

Turn high-poly CAD models, photogrammetry scans, sculpts, and kitbash assets into clean, game-ready packages—without destructive modifier stacks or external commercial tools. OmniMesh guides your asset through a 4-tab workflow and exports ready-to-import packages for **Unreal Engine 5 (5.4+)**, **Unity 6 (6000.x LTS)**, and **Microsoft Flight Simulator 2024**.

---

## ⚡ Why OmniMesh?

Preparing 3D assets for real-time engines in Blender usually means juggling destructive modifiers, manual Outliner organization, and repetitive export setups—or paying for external tools just to handle LODs, colliders, and texture packing. OmniMesh brings the entire asset-prep workflow together in one native Blender sidebar, tested end-to-end inside headless Blender.

| Capability | Blender Standard | OmniMesh | Verified by |
| :--- | :---: | :---: | :--- |
| **Pricing & License** | Free (Built-in) | **Free & Open Source (GPL-3.0)** | [LICENSE](LICENSE) |
| **Workflow Paradigm** | Destructive modifier stack | **Non-destructive LOD generation (source LOD0 untouched)** | [test_lod_generation_pipeline.py](tests/in_blender/test_lod_generation_pipeline.py) |
| **Selection Model** | Manual viewport selection | **Collection-First: Zero selection required** | [test_ui_pipeline.py](tests/in_blender/test_ui_pipeline.py) |
| **Multi-Part & Multi-Model Packages** | Manual per-object decimation | **Multi-Model Packages (Exterior + Interior + Variants)** | [test_export_pipeline.py](tests/in_blender/test_export_pipeline.py) |
| **Hard-Surface & Normal Integrity** | Breaks custom normals on decimate | **Custom split normal transfer** | [test_normals_pipeline.py](tests/in_blender/test_normals_pipeline.py) |
| **Skinned Rigs & Armatures** | Manual weight cleanup | **Bone influence clamping (Max 4/8) & leaf pruning** | [test_rigging_pipeline.py](tests/in_blender/test_rigging_pipeline.py) |
| **Physics Collision Hulls** | Manual hull modeling | **Auto Convex Decomposition (ACD / UCX)** | [test_collision_pipeline.py](tests/in_blender/test_collision_pipeline.py) |
| **Billboard Impostors** | None built-in | **8-Way & Octahedral with gutter dilation** | [test_impostor_pipeline.py](tests/in_blender/test_impostor_pipeline.py) |
| **Large Scene Assets** | Manual slicing | **Spatial grid chunking & seam-locking** | [test_spatial_chunking_pipeline.py](tests/in_blender/test_spatial_chunking_pipeline.py) |
| **PBR Texture Packing** | Manual Shader Nodes | **Auto-packs ORM, MaskMap, COMP & Split** | [test_pbr_pipeline.py](tests/in_blender/test_pbr_pipeline.py) |
| **Multi-Engine Packaging** | Manual folder & XML setup | **1-Click package export & shader guides (UE5, Unity, MSFS)** | [test_export_pipeline.py](tests/in_blender/test_export_pipeline.py) |
| **LOD Quality Metric** | Arbitrary % reduction | **Screen-Space Error (pixel-accurate sizing)** | [test_metrics.py](tests/test_metrics.py) |

---

## 🔄 The 4-Tab Workflow

OmniMesh organizes asset preparation into four clear tabs in the Blender 3D Viewport sidebar (`N` panel):

```mermaid
graph LR
    A["1. Import<br/>Engine Projects & PBR"] --> B["2. Modify<br/>Cleanup, Physics & Config"]
    B --> C["3. LODs<br/>Visual Sizing & Live Sim"]
    C --> D["4. Export<br/>Packages & Shaders"]
```

### 1. 📥 Import (Engine Projects & PBR Textures)
* **Engine Project Import**: Import complete `MSFS 2024` glTF hierarchies (exterior, interior, and variants) including markers, lights, cameras, and attachments with automatic texture relinking.
* **PBR Texture Set Import**: Point OmniMesh at a texture folder—it detects map types from filenames, assigns the right color spaces (`sRGB` / `Non-Color`), unpacks or repacks ORM/MaskMap/COMP textures, converts DirectX/OpenGL normals, and wires up Principled BSDF materials automatically.

### 2. 🛡️ Modify (Cleanup, Chunking, Physics & Impostors)
* **Mesh & Material Preparation**: Remove zero-length edges, degenerate faces, duplicate geometry, hidden interior faces, and tiny sub-pixel details—plus optionally merge static LOD0 sub-meshes (rigged meshes excluded), deduplicate material slots (`.001`, `.002`), strip unused shader nodes, and repair missing texture paths.
* **Spatial Chunking & Voxel Cleanup**: Split large environments or structures into seam-locked grid chunks or adaptive poly clusters for smoother streaming and LODs.
* **Physics Colliders & Impostors**: Generate convex collision hulls (`ACD / UCX`) within your vertex budget, plus 8-way and octahedral billboard impostors with normal maps and clean mipmap edges.
* **Asset Configurator**: Spawn properly scaled spatial markers, lights, cameras, exits, clickspots, and vehicle/aircraft helpers cleanly outside your render geometry.

### 3. 📐 LODs (Smart Sizing, Cards & Live Preview)
* **Screen-Space LOD Generation**: Instead of guessing decimation percentages, set a **Visual Stability** target and let OmniMesh calculate triangle reduction per distance tier while preserving custom split normals, UV seams, and rigged bone weights.
* **Interactive LOD Cards**: Review triangle counts, material slots, and tier status (`New` / `Existing`) at a glance—use **Simple** mode (Tris & Screen ratios) for quick setups or **Advanced** mode for per-tier sliders.
* **Live Testing Tools**: Inspect LOD transitions in real time using the 10 Hz **Live Simulator** (with live distance and active LOD readout) or a **Side-by-Side** viewport comparison.

### 4. 📦 Export (1-Click Engine Packages)
* **Microsoft Flight Simulator 2024**: Multi-model glTF 2.0 export with automatic core material extension patching (`Invisible`, `Decal`, `Windshield/Glass`, `Day/Night Emissive`), SDK-compliant `ModelInfo` XML with `<LOD minSize="...">`, and lossless `.cfg` sync.
* **Unity 6 LTS**: FBX meshes with URP Metallic / HDRP MaskMap textures and octahedral impostor HLSL shaders.
* **Unreal Engine 5 (Nanite & Classic Pipelines)**: Static **Enable Nanite** export (`LOD0` + `UCX_` FBX + `build_nanite=True` Python import script) as well as full-chain skinned (`SK_`) and static (`SM_`) FBX packages for VR/XR, Mobile, simulation targets, and translucent/masked assets—all with `UCX_` collision hulls, packed ORM textures, material setup guides, and `{AssetName}_ue5_import.py`.

---

## 🗂️ Collection-First Workflow

You never have to manually select objects in the 3D Viewport before running an operation. OmniMesh works **Collection-First**: organize your meshes in the Outliner, pick your asset from the sidebar dropdown, and every generated LOD, collider, or impostor goes into its own non-destructive sibling collection. Your original `LOD0` stays completely untouched.

```text
📁 Scene Collection
   ├── 📁 {AssetName}
   │    ├── 📁 {AssetName}_Config      (Spatial markers, Lights, Cameras)
   │    ├── 📁 {AssetName}_Helpers     (Excluded from engine exports)
   │    ├── 📁 {AssetName}_LOD0        (Your untouched source meshes)
   │    ├── 📁 {AssetName}_LOD1 / LOD2
   │    └── 📁 {AssetName}_Colliders   (Auto-generated physics hulls)
   ├── 📁 {AssetName}_Interior         (Optional cockpit / interior model)
   └── 📁 {AssetName}_{Variant}        (Optional modular variants, e.g. Cargo, Floats)
```

<details>
<summary>Detailed Multi-Model & Config Hierarchy Rules</summary>

1. **Multi-Model Sibling Containers under `Scene Collection`**:
   - `{AssetName}`: Primary exterior vehicle, airframe, or base model container.
   - `{AssetName}_Interior`: Dedicated interior / cockpit model container.
   - `{AssetName}_{Variant}`: Modular geometry variants (e.g. `{AssetName}_Cargo`, `{AssetName}_Floats`, `{AssetName}_Skis`).
2. **Dedicated Configuration Sibling (`_Config`)**:
   - Technical configuration collections (`Spatial`, `Lights`, `Cameras`) live under `{AssetName}_Config`, keeping `_LOD0` strictly for render meshes:
     - **Exterior `_Config`**: `{AssetName}_Spatial` (Datum, CG, Wheels, Scrapes, Fuel), `{AssetName}_Lights` (Headlights, Taillights, Nav, Strobe, Landing), `{AssetName}_Cameras` (Chase, Bumper, Tail, Wing).
     - **Interior `_Config`**: `{AssetName}_Interior_Cameras` (Driver, Pilot, CoPilot, Dashboard views), `{AssetName}_Interior_Lights` (Dash, Panel, Flood).
     - **Variant `_Config`**: `{AssetName}_{Variant}_Spatial` (Variant contact points & scrapes).
3. **Automated Non-Destructive Output Collections**:
   - `{AssetName}_LOD1`, `{AssetName}_LOD2`, ... `{AssetName}_LODk`
   - `{AssetName}_Colliders` (convex physics hulls)
   - `{AssetName}_LOD{n}` (sequential octahedral / billboard impostor tier)
4. **Per-Asset State Caching & Badged Dropdown**:
   - Switching between models in the Asset dropdown saves and restores tuned screen sizes and triangle budgets automatically.
   - Dropdown options are clearly badged: `[Base / Exterior]`, `[Cockpit / Interior]`, `[Variant: Floats]`.
5. **Quick Visibility Toggle**:
   - `Shift+Click` the eye icon on `{AssetName}` or `{AssetName}_Interior` to toggle the entire model package at once.

</details>

---

## 🛠️ Engineering Highlights & Performance

* **Screen-Space LODs**: Derives world-space decimation tolerances, merge distances, and planar dissolve angles from viewport pixel thresholds and bounding radius, producing consistent visual quality across assets of any scale.
* **Game-Engine-Safe Rigging**: Automatically clamps vertex bone weights to **4** (Unity / glTF / Mobile) or **8** (Unreal Engine 5), normalizes weights, falls back safely to parent bones to prevent GPU NaN artifacts, prunes sub-pixel leaf bones (fingers, accessories) in distant LODs, and converts bone-parented props cleanly into skinned rest-pose space.
* **Seamless Spatial Chunking & HLOD**: Splits massive meshes using 2.5D grids or adaptive density clusters while pinning cut-boundary vertices so adjacent chunks decimate without cracks or light leaks, and merges distant clusters into HLODs.
* **Billboard & Octahedral Impostors**: Bakes multi-view 8-way and octahedral impostor atlases with tangent-space normal maps (OpenGL/DirectX) and edge pixel dilation to prevent dark mipmap fringes.

### Architectural Positioning & Design Decisions

* **Material Reduction Instead of Atlas Baking (LOD Cross-Fade Rationale)**: On deep LODs, OmniMesh consolidates low-area materials onto existing dominant `LOD0` materials (`consolidate_micro_materials` / `area_crit`, typically down to ~2–3 shared materials) rather than baking new per-LOD texture atlases. During dithered LOD cross-fades, both `LOD_i` and `LOD_{i+1}` render simultaneously: a newly baked LOD atlas would *increase* draw calls, state changes, and VRAM during transitions, whereas reusing the `LOD0` material pool adds zero extra VRAM and avoids cross-fade draw-call spikes.
* **UE5 Nanite Workflow (Static Assets)**: OmniMesh automates mesh cleanup, unit normalization, `UCX_` collision hull generation, ORM texture packing, and 1-click **Enable Nanite** export (`LOD0` + `UCX_` FBX without an `LODGroup` wrapper, paired with `build_nanite=True` and `import_mesh_lods=False` in the generated Python import script).
* **UE5 Classic / Non-Nanite Workflow**: Full SSE LOD chains, Octahedral Impostors, and **Spatial Chunking** specifically serve **VR/XR, Mobile, simulation targets, translucent/masked, and rigged/skeletal assets**. Standard flatscreen UE5 scenes rely on Nanite and UE5's Mesh-Terrain rather than manual spatial chunking.
* **MSFS 2024 Special Materials Scope & v2.0 Roadmap**: OmniMesh patches core MSFS 2024 glTF 2.0 material extensions (`Invisible`, `Decal`, `Windshield/Glass`, `Day/Night Emissive`) post-export, prioritizing explicit presets/tags and falling back to name heuristics when untagged (explicit `STANDARD` blocks name-heuristic overrides). Specialized multi-layer SDK shader graphs (rain/wiper masks, parallax interiors, detail maps) remain outside v1.0 scope. Headless batch-folder processing is intentionally deferred to **v2.0**.

### Performance Benchmarks (Blender 5.2 LTS, Windows x64)

Measured with the built-in headless benchmark suite ([scripts/run_benchmarks.py](scripts/run_benchmarks.py)):

| Poly Tier | Input Triangles | Planar Dissolve | Bone Weight Clamping | QEM LOD1 (50%) | QEM LOD3 (10%) | Split Normal Reprojection |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **10k** | 10,200 | 11.1 ms | 90.6 ms | 57.7 ms | 67.8 ms | 97.0 ms |
| **100k** | 101,108 | 404.1 ms | 884.3 ms | 706.2 ms | 981.8 ms | 1,191.3 ms |

> Reproduce locally via `python scripts/run_benchmarks.py --quick` (or `--full` to include the 500k tier), which writes raw JSON metrics to `benchmark_results.json`.

### Tech Stack & Quality Assurance
* **Core Stack**: Python 3.12+, Blender 5.2+ Python API (`bpy`, `bmesh`), glTF 2.0, FBX, XML, HLSL shader templates.
* **Architecture & Automated Quality Gates**: Strict layer separation (`ui/` → `core/` / `exporters/`), AST architecture auditing (`scripts/audit_architecture.py`), **Pyright** static typing, **Ruff** lint/formatting, Blender extension manifest validation, host **Pytest** unit/boundary tests, and headless **In-Blender** E2E tests across Blender 5.2 LTS & 5.3 with a unified dual-runtime coverage gate (`>= 81%`).
* **Documentation**: See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for layering diagrams, ADRs, and verification details, and [CHANGELOG.md](CHANGELOG.md) for release notes.

---

## 📥 Installation

### Method A: Blender 5.2+ Extension (Recommended)
1. Download the latest `omnimesh-v*.zip` from [Releases](https://github.com/DanAzanza/OmniMesh/releases) (currently **v0.9.2** preview).
2. In Blender, open `Edit` > `Preferences` > `Get Extensions` (or `Add-ons`).
3. Click the **Repositories** / gear icon (top right) > **Install from Disk...**
4. Select the Zip file. OmniMesh installs and enables automatically.

### Method B: Manual Installation
Clone or copy this repository into your Blender user extensions directory:
* **Windows**: `%APPDATA%\Blender Foundation\Blender\5.2\extensions\user_default\omnimesh`
* **Linux**: `~/.config/blender/5.2/extensions/user_default/omnimesh`
* **macOS**: `~/Library/Application Support/Blender/5.2/extensions/user_default/omnimesh`

---

## 🚀 Quickstart Guide

1. **Set Up Collections**: Place your source meshes in a collection named `{Asset}_LOD0` (e.g., `Vehicle_LOD0`). Sub-collections inside `{Asset}_LOD0` are automatically treated as modular parts—no viewport selection required.
2. **Open OmniMesh**: Press `N` in the 3D Viewport, open the **OmniMesh** tab, and choose your asset from the dropdown.
3. **Tab 1 — Import (Optional)**: Click **Import Model** to load an existing engine project, or **Import PBR Textures** to wire up a texture folder automatically.
4. **Tab 2 — Modify**: Run **Prepare Mesh** and **Clean Materials**, create **Colliders** or an **Impostor**, slice large assets with **Partition & Chunk LOD0**, or add markers and helpers in the **Vehicle & Asset Configurator**.
5. **Tab 3 — LODs**: Pick a preset, adjust **Visual Stability** or per-tier cards, and click **Generate All LODs**—then verify results with **Live Simulator** or **Side-by-Side**.
6. **Tab 4 — Export**: Select your target engine (*MSFS 2024*, *Unity 6*, or *Unreal Engine 5*), pick an output folder, and click **Export**.

---

## 🧪 Development & Testing

```bash
# Run full CI verification (dependencies, Ruff lint & format, Pyright, pytest with coverage)
python scripts/verify_ci.py

# Run headless In-Blender integration tests (Blender 5.2+)
python scripts/run_blender_tests.py

# Run reproducible performance benchmarks
python scripts/run_benchmarks.py --quick

# Run pytest directly
python -m pytest -v

# Run Ruff linter & formatting check
python -m ruff check .
python -m ruff format --check .

# Run Pyright static type checker
python -m pyright .

# Build release extension zip
python scripts/build_extension.py
```

---

## 👤 Author & Maintainer

Developed with ❤️ by **Daniel Azanza Hartmann** ([@DanAzanza](https://github.com/DanAzanza)).

---

## 📜 License

This project is licensed under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`) - see the [LICENSE](LICENSE) file for details.

* **Generated Export Outputs (`CC0-1.0`)**: While the OmniMesh Blender add-on itself is licensed under `GPL-3.0-or-later`, all generated export outputs (exported 3D meshes, textures, HLSL shader templates, and engine import scripts) are dedicated to the public domain under **CC0-1.0** and may be freely used in commercial and proprietary projects without GPL obligations.
* **Trademarks**: *Blender*, *Unreal Engine*, *Unity*, and *Microsoft Flight Simulator* are trademarks or registered trademarks of their respective owners. OmniMesh is an independent open-source project and is not affiliated with, endorsed by, or sponsored by any of them.
