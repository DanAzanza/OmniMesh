# OmniMesh 🚀
### All-in-One 3D Mesh Optimization, Physics Collision, LOD Engine & Multi-Engine Export Pipeline for Blender (5.0+)

[![Blender 5.0+](https://img.shields.io/badge/Blender-5.0%2B-E87D0D?logo=blender&logoColor=white)](https://www.blender.org/)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg)](LICENSE)
[![OmniMesh CI](https://github.com/DanAzanza/OmniMesh/actions/workflows/ci.yml/badge.svg)](https://github.com/DanAzanza/OmniMesh/actions/workflows/ci.yml)
[![Engines](https://img.shields.io/badge/Engines-MSFS%202024%20%7C%20UE5.4%2B%20%7C%20Unity%206-purple.svg)]()

> ⚠️ **Work in Progress (WIP):** This project is actively under development and may change significantly over time.

**OmniMesh** is a deterministic, file-based 3D mesh optimization and multi-engine package pipeline for **Blender 5.0+**.

It bridges the gap between raw, high-poly CAD, photogrammetry, and sculpted assets or kitbash models and ready-to-ship game assets. Instead of running destructive decimation scripts or switching to standalone commercial tools, OmniMesh provides a 4-tab pipeline directly inside Blender targeting **Unreal Engine 5 (5.4+)**, **Unity 6 (6000.x LTS)**, and **Microsoft Flight Simulator 2024**.

---

## ⚡ Why OmniMesh?

Preparing 3D assets for real-time engines inside Blender usually means chaining destructive built-in modifiers with manual Outliner work, or leaving Blender for heavy, standalone commercial suites whose specialized depth goes far beyond everyday production needs. OmniMesh takes a Swiss-army-knife approach: it brings the essential cleanup, optimization, collision, impostor, LOD, and packaging tools together in one native Blender pipeline—while leaving deep specialization to dedicated external tools when a project truly needs it.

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
| **Perceptual Error Metric** | Arbitrary % reduction | **Screen-Space Error Bound (SSE) in pixels** | [test_metrics.py](tests/test_metrics.py) |

For depth beyond the essentials, dedicated specialized tools remain the right choice.

> *Decimation Architecture Note:* OmniMesh orchestrates Blender's native Garland-Heckbert Quadric Error Metric (QEM) decimate solver non-destructively, steered by perceptual Screen-Space Error Bounds ($\tau_{\text{sse}}$), seam-locked vertex groups, and custom split normal transfer.

---

## 🗂️ Collection-First Architecture (Variante A Multi-Model Standard)

Unlike traditional Blender add-ons that force artists to manually select objects or active meshes in the 3D viewport, OmniMesh operates entirely on an **Outliner Collection-First** paradigm.

### Outliner Structure & Hierarchy Rules
1. **Multi-Model Sibling Containers directly under `Scene Collection`**:
   - `{AssetName}`: Primary exterior vehicle, airframe, or base model container (no suffix required).
   - `{AssetName}_Interior`: Dedicated interior / cockpit model container.
   - `{AssetName}_{Variant}`: Modular geometry variants (e.g. `{AssetName}_Cargo`, `{AssetName}_Floats`, `{AssetName}_Skis`).
2. **Dedicated Technical Configuration Sibling (`_Config`)**:
   - Technical configuration collections (`Spatial`, `Lights`, `Cameras`) reside strictly under each model's dedicated `{AssetName}_Config` sibling container, keeping `_LOD0` as 100% pure render geometry:
     - **Exterior `_Config`**: `{AssetName}_Spatial` (Datum, CG, Wheels, Scrapes, Fuel), `{AssetName}_Lights` (Headlights, Taillights, Nav, Strobe, Landing), `{AssetName}_Cameras` (Exterior views: Chase, Bumper, Tail, Wing).
     - **Interior `_Config`**: `{AssetName}_Interior_Cameras` (Driver, Pilot, CoPilot, Dashboard views), `{AssetName}_Interior_Lights` (Dash, Panel, Flood).
     - **Variant `_Config`**: `{AssetName}_{Variant}_Spatial` (Variant contact points & scrapes).
3. **Automated Non-Destructive Siblings**: OmniMesh generates all derivative tiers into dedicated sibling collections without ever modifying or overwriting your original LOD0 geometry:
   - `{AssetName}_LOD1`, `{AssetName}_LOD2`, ... `{AssetName}_LODk`
   - `{AssetName}_Colliders` (convex physics hulls)
   - `{AssetName}_LOD_Impostor` (octahedral / billboard impostor)
4. **Per-Asset LOD State Caching & Badged Dropdown**:
   - Switching between models in the N-Panel Asset dropdown automatically saves and restores tuned screen sizes and triangle budgets without data loss.
   - Dropdown options are badged clearly: `[Base / Exterior]`, `[Cockpit / Interior]`, `[Variant: Floats]`.
5. **Instant Toggle via Shift+Click**:
   - Holding Shift while clicking the eye icon on `{AssetName}` or `{AssetName}_Interior` toggles the entire model package on or off instantly.

```text
📁 Scene Collection
   ├── 📁 {AssetName} (role: MODEL_ROOT)
   │    ├── 📁 {AssetName}_Config (role: CONFIG)
   │    │    ├── 📁 {AssetName}_Spatial (Datum, CG, Wheels, Fuel)
   │    │    ├── 📁 {AssetName}_Lights (Headlights, Nav, Strobe, Landing)
   │    │    └── 📁 {AssetName}_Cameras (Exterior views: Chase, Wing, Tail)
   │    ├── 📁 {AssetName}_Helpers (role: HELPERS - Strictly Excluded from Engine Exports)
   │    ├── 📁 {AssetName}_LOD0 (role: LOD0 - Pure Render Meshes)
   │    ├── 📁 {AssetName}_LOD1
   │    ├── 📁 {AssetName}_LOD2
   │    └── 📁 {AssetName}_Colliders
   ├── 📁 {AssetName}_Interior (role: INTERIOR)
   │    ├── 📁 {AssetName}_Interior_Config (role: CONFIG)
   │    │    ├── 📁 {AssetName}_Interior_Lights (Panel, Flood)
   │    │    └── 📁 {AssetName}_Interior_Cameras (Driver, Pilot, Dashboard views)
   │    ├── 📁 {AssetName}_Interior_Helpers (role: HELPERS)
   │    ├── 📁 {AssetName}_Interior_LOD0 (role: LOD0 - Pure Render Meshes)
   │    └── 📁 {AssetName}_Interior_LOD1
   └── 📁 {AssetName}_{Variant} (role: VARIANT)
        ├── 📁 {AssetName}_{Variant}_Config (role: CONFIG)
        │    └── 📁 {AssetName}_{Variant}_Spatial (e.g. Float water contact points)
        ├── 📁 {AssetName}_{Variant}_Helpers (role: HELPERS)
        ├── 📁 {AssetName}_{Variant}_LOD0 (role: LOD0 - Pure Render Meshes)
        └── 📁 {AssetName}_{Variant}_LOD1
```

> **No Viewport Selection Needed**: You never have to select objects in the 3D viewport before clicking operators. OmniMesh automatically resolves the active asset collection from the Outliner or property dropdown across multi-part vehicles, multi-model aircraft, and complex hierarchies.

---

## 🔄 The 4-Tab Unified Pipeline

OmniMesh organizes your asset pipeline into four sequential, ergonomic tabs inside a single unified N-Panel (`OMNIMESH_PT_main`):

```mermaid
graph LR
    A["1. Import<br/>Engine Projects & PBR"] --> B["2. Modify<br/>Cleanup, Physics & Config"]
    B --> C["3. LODs<br/>SSE, Cards & Live Sim"]
    C --> D["4. Export<br/>Packages & Shaders"]
```

### 1. 📥 Import (Engine Project & PBR Texture Set Importer)
* **Engine Project Import**: One-click package ingestion (`MSFS 2024`) importing multi-LOD glTF hierarchies (exterior, interior, and variants), spatial markers, lights, cameras, and attachments with automatic texture relinking.
* **PBR Texture Set Import**: Drop a texture folder into Blender; OmniMesh inspects filenames, resolves color spaces (`sRGB` vs. `Non-Color`), demuxes/repacks ORM/MaskMap/COMP channels, handles DirectX (`-Y`) to OpenGL (`+Y`) normal conversion, and wires Principled BSDF shader networks.

### 2. 🛡️ Modify (Cleanup, Chunking, Physics, Impostors & Configurator)
* **Mesh Sanitization & Interior Removal**: Eliminates zero-length edges, zero-area faces, duplicate faces, and non-manifold bowties, and supports interior face culling (`LOD_OT_cull_interior_faces`) and slender/sub-pixel feature culling ($t = 4V/A$).
* **Material Cleanup**: AST-hashes shader node networks to merge duplicate material slots (`.001`, `.002`), strip orphaned nodes, consolidate micro-slots, and repair missing textures.
* **Spatial Chunking & Voxel Reconstruction**: Slices large assets into seam-locked 2.5D grid or adaptive poly clusters (`Partition & Chunk LOD0`) and supports voxel reconstruction cleanup.
* **Physics Colliders & Impostors**: Generates Automatic Convex Decomposition (`ACD / UCX`) collision hulls with vertex-budget clamping, plus 8-way and octahedral billboard impostors with tangent-space normals and morphological gutter dilation.
* **Interaction Triggers & Vehicle/Asset Configurator**: Spawns scaled spatial markers, lights, cameras, exits, engines, clickspots/trigger volumes, and vehicle/MSFS `.cfg` helpers directly into `{AssetName}_Config`.

### 3. 📐 LODs (Perceptual SSE, Compact Cards & Live Testing)
* **Perceptual SSE LOD Generation**: Computes decimation tolerances from viewport pixel resolution and viewing distance via Visual Stability ($\tau_{\text{sse}}$)—not arbitrary reduction percentages—while preserving custom split normals, UV seams, and GPU-clamped skeletal rigs (4 or 8 weights with recursive leaf-bone pruning).
* **Compact Collapsible LOD Cards**: Displays per-tier triangle counts, material slot counts, sync state (`Source`, `Planned`, `Baked`, `Out of Sync`), and expandable per-tier triangle % / screen-size sliders.
* **Side-by-Side Preview & Live Testing**: Includes a 25 Hz Live Viewport Simulator, a Virtual Distance scrubber, and X-axis Side-by-Side LOD layout inspection.

### 4. 📦 Export (Deterministic File-Based Packaging)
* **Target-Engine Packages**:
  * **Microsoft Flight Simulator 2024**: Multi-model glTF 2.0 export, SDK-compliant `ModelInfo` XML with `<LOD minSize="...">`, and lossless `.cfg` roundtrip sync.
  * **Unity 6 LTS**: Exports FBX meshes with URP Metallic / HDRP MaskMaps and octahedral impostor HLSL shader code.
  * **Unreal Engine 5**: Exports skinned (`SK_`) and non-Nanite (`SM_`) FBX meshes, `UCX_` collision hulls, packed ORM textures, HLSL/Material setup instructions, and an auto-generated UE5 Editor Python import script (`{AssetName}_ue5_import.py`).

---

## 🧠 Deep-Dive Architecture & Core Technologies

### 1. 📐 Screen-Space Error Bound (SSE)
Instead of guessing decimation percentages (e.g. "reduce by 50%"), OmniMesh derives world-space error bounds from the target on-screen size fraction ($S_{\text{frac}}$) and the screen-height tolerance $\tau_{\text{sse}}$ (in `%` of viewport height, where $H$ cancels out):

$$\delta_{\text{world}} = \frac{2 \cdot (\tau_{\text{sse}} / 100) \cdot r_{\text{bound}}}{S_{\text{frac}}}$$

* **Coupled Tolerances**: Merge distance $\epsilon$, feature dissolution $w_{\text{crit}}$, planar angle $\theta_{\text{limit}}$, and QEM ratio are derived deterministically from $\tau_{\text{sse}}$ (0.01% to 2.0% of viewport height).
* **Logarithmic Tier Progression**: Automatically generates geometrically distributed screen-size tiers from 100% down to the cull threshold.

### 2. 🦴 Skeletal Rigging, GPU Clamping & Bone Pruning
* **GPU 4/8-Influence Clamping**: Restricts active bone weights per vertex to **4** (glTF/Mobile/Unity) or **8** (Unreal Engine 5) and normalizes $\sum w = 1.0$.
* **Zero-Sum Singularity Guard**: Eliminates shader NaN / GPU crash vectors by falling back to the parent anchor bone if micro-weights are stripped.
* **Recursive Kinematic Leaf-Bone Pruning**: Measures projected screen diameter of vertices assigned to leaf bones (fingers, facial bones, jewelry). If $< 1.5\text{px}$, weights collapse recursively into parent bones, stripping unused vertex groups from distance LODs.
* **Rest-Pose Coordinate Inversion**: Merges bone-parented static props into skinned meshes without pose baking distortion:

$$\mathbf{M}_{S \to M_{\text{rest}}} = \mathbf{M}_{M_{\text{rest\_world}}}^{-1} \cdot \mathbf{M}_{\text{Arm\_world}} \cdot \mathbf{M}_{B_{\text{bone\_local}}} \cdot \mathbf{M}_{S_{\text{parent\_inv}}} \cdot \mathbf{M}_{S_{\text{basis}}}$$

### 3. 🗺️ Spatial Chunking & HLOD
* **2.5D AABB Grid & Adaptive Poly Clustering**: Slices massive architectural scenes, terrain, or open-world assets into uniform or density-adaptive spatial cells.
* **Seam-Pinning Engine**: Boundary vertices on cut planes are locked into `OMNIMESH_SEAM_LOCKED` vertex groups, preventing cracks and light leaks between adjacent chunks when decimated.
* **HLOD Merging**: Consolidates distant chunk clusters into unified draw-call meshes with merged material palettes.

### 4. 🌲 Octahedral & 8-Way Billboard Impostors
* **Hemispherical & Full-Sphere Mapping**: Renders 8-way planar cards or octahedral projected surfaces.
* **Tangent-Space Normal Encoding**: Full normal-mapped depth with OpenGL (+Y) and DirectX (-Y) channel routing.
* **Morphological Gutter Dilation**: Vectorized pixel dilation eliminates dark fringe mipmap bleeding at extreme camera angles.

---

## 📊 Empirical Benchmarks & Architectural Verification

OmniMesh provides a reproducible headless benchmark harness (`scripts/run_benchmarks.py`) profiling decimation, planar dissolve, bone weight clamping, and normal reprojection across multi-feature procedural meshes in headless Blender:

### Reproducible Performance Metrics (Blender 5.2 LTS, Windows x64)

| Poly Tier | Input Triangles | Planar Dissolve | Bone Weight Clamping | QEM LOD1 (50%) | QEM LOD3 (10%) | Split Normal Reprojection |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **10k** | 10,200 | 11.1 ms | 90.6 ms | 57.7 ms | 67.8 ms | 97.0 ms |
| **100k** | 101,108 | 404.1 ms | 884.3 ms | 706.2 ms | 981.8 ms | 1,191.3 ms |

> *Reproducible via `python scripts/run_benchmarks.py --quick` (or `--full` for 500k poly tier), which generates local raw JSON metrics in `benchmark_results.json`.*

### Architectural Verification Matrix

| Verification Scope | Methodology & Guarantees |
| :--- | :--- |
| **In-Blender Headless Suite** | Automated test suite running inside headless Blender 5.0+ via `--python-exit-code 1` |
| **Normal & Shading Integrity** | High-precision custom split normal reprojection via `DATA_TRANSFER` and KDTree spatial fallback |
| **Perceptual Error Metric** | Screen-Space Error Bound (SSE) pixel-accuracy projection based on distance, FOV, and AABB radius |
| **Skeletal Rig Safety** | Normalized bone weight clamping (4 for mobile/glTF/Unity, 8 for UE5) and anchor bone singularity guards |
| **Multi-Engine Package Export** | Automated export artifact verification (FBX & glTF/XML) for Unreal Engine 5, Unity 6, and MSFS 2024 |

---

## 📥 Installation

### Method A: Blender 5.0+ Extension (Recommended)
1. Download a Zip of the Code. When the plugin reaches a finished state, there will be a release at [Releases](https://github.com/DanAzanza/OmniMesh/releases).
2. In Blender, navigate to `Edit` > `Preferences` > `Get Extensions` (or `Add-ons`).
3. Click the **Repositories** / gear icon (top right) > **Install from Disk...**
4. Select the Zip file. OmniMesh will install and enable automatically.

### Method B: Manual Installation
Clone or copy the repository into your Blender user extensions folder:
* **Windows**: `%APPDATA%\Blender Foundation\Blender\5.0\extensions\user_default\omnimesh`
* **Linux**: `~/.config/blender/5.0/extensions/user_default/omnimesh`
* **macOS**: `~/Library/Application Support/Blender/5.0/extensions/user_default/omnimesh`

---

## 🚀 Quickstart Guide

1. **Collection-First Setup (No Selection Needed)**: Group your asset into a root collection named `{Asset}_LOD0` (e.g. `Vehicle_LOD0`). Any sub-collections inside `{Asset}_LOD0` are automatically treated and exported as separate modular objects. No viewport selection is required!
2. **Open OmniMesh**: Press `N` in the 3D Viewport to open the sidebar and switch to the **OmniMesh** tab. Select your target scope from the asset dropdown.
3. **Tab 1 - Import (Optional)**: Import an existing engine project package (**"Import Model"**) or point to a texture folder and click **"Import PBR Textures"** to auto-wire your shader graph.
4. **Tab 2 - Modify**: Click **"Clean Mesh"** and **"Clean Materials"** to repair topology and materials, generate **"Colliders"** or **"Impostor"** assets, partition large meshes with **"Partition & Chunk LOD0"**, or spawn markers, clickspots, and vehicle helpers via the **Vehicle & Asset Configurator**.
5. **Tab 3 - LODs**: Select an LOD preset, tune **Visual Stability (τ_sse)** or expand individual LOD cards, and click **"Generate All LODs"**—then inspect with **"Live Simulator"**, the **Distance (m)** slider, or **"Side-by-Side"** alignment.
6. **Tab 4 - Export**: Choose your target export preset (*MSFS 2024, Unity 6, Unreal Engine 5*), set your export path, and click **"Export"** to generate ready-to-import engine packages.

---

## 🛠️ Automated Testing & Quality Gate

OmniMesh maintains a deterministic, strict CI quality gate covering automated unit tests and headless in-Blender integration tests across all core algorithms, exporters, and UI operators:

```bash
# Run CI verification (dependencies, linter, formatter, type checker, unit tests with coverage)
python scripts/verify_ci.py

# Run headless In-Blender integration tests (Blender 5.0+)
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

Developed with ❤️ by **Danial Azanza Hartmann** ([@DanAzanza](https://github.com/DanAzanza)).

---

## 📜 License

This project is licensed under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`) - see the [LICENSE](LICENSE) file for details.

* **Generated Export Outputs (`CC0-1.0`)**: While the OmniMesh Blender add-on itself is licensed under `GPL-3.0-or-later`, all generated export outputs (exported 3D meshes, textures, HLSL shader templates, and engine import scripts) are dedicated to the public domain under **CC0-1.0** and may be freely used in commercial and proprietary projects without GPL obligations.
* **Trademarks**: *Blender*, *Unreal Engine*, *Unity*, and *Microsoft Flight Simulator* are trademarks or registered trademarks of their respective owners. OmniMesh is an independent open-source project and is not affiliated with, endorsed by, or sponsored by any of them.
