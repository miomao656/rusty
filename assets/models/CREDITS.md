# Bundled art

The `.glb` files in this directory are built from one CC0 asset pack by
**[Kay Lousberg](https://kaylousberg.com)** (Forest Nature Pack) and one by
**[Kenney](https://kenney.nl)** (Nature Kit). They are **not** covered by the project's MIT
licence — they are [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/), which places
them in the public domain.

| File | Built from | Licence |
| --- | --- | --- |
| `forest.glb` | [KayKit : Forest Nature Pack](https://kaylousberg.itch.io/kaykit-forest) | CC0 1.0 |
| `nature.glb` | [Nature Kit](https://kenney.nl/assets/nature-kit) by **[Kenney](https://kenney.nl)** — palms, cacti, pines, autumn and jungle trees, recoloured and vertex-baked by `tools/build-nature.mjs` | CC0 1.0 |

CC0 requires nothing of you. Crediting Kay and Kenney costs nothing either.

See [`docs/subsystems.md`](../../docs/subsystems.md) for how the demo consumes
these packs and `examples/demo/src/models.rs` for the per-pack details.

### Audit note — 2026-12-14 (agent-44): two rows removed, never vendored

This file previously listed `spacebase.glb` and `crew.glb` (KayKit Space Base
Bits / KayKit Character Animations, both CC0 1.0). A directory audit on
2026-12-14 found both files absent from `assets/models/` and referenced by no
code (grep over `examples/`, `crates/`, `tools/`, `docs/`: zero hits). Git
history shows they were **never vendored**: `git log --all --
assets/models/spacebase.glb assets/models/crew.glb` is empty, and this file
was born at `dcd2248` already carrying both rows while only `forest.glb` and
`nature.glb` landed there. The rows were aspirational, not a retirement —
removed from the live table so it matches the directory, and preserved here
verbatim so the licensing history stays auditable:

| Row removed (verbatim) | Pack | Licence |
| --- | --- | --- |
| `spacebase.glb` | [KayKit : Space Base Bits](https://kaylousberg.itch.io/space-base-bits) | CC0 1.0 |
| `crew.glb` | [KayKit : Character Animations](https://kaylousberg.itch.io/kaykit-character-animations) | CC0 1.0 |

If either pack is ever vendored, re-add its row to the table above.

## CC-BY pack — attribution required

`polytrees.glb` is built from five higher-poly tree models by **Google**
(Google Poly archive, hosted by [Icosa Gallery](https://icosa.gallery/)). They
are **not** CC0 and not covered by the project's MIT licence: each is
[CC BY 3.0 International](https://creativecommons.org/licenses/by/3.0/).
Attribution per file — source page fetched 2026-12-14, every page stating
"CC BY Attribution 3.0 International":

| File (node) | Source page | Licence |
| --- | --- | --- |
| `tree_polyPine` | [Pine tree by Google](https://icosa.gallery/view/fCT73jIf5jN) | CC BY 3.0 |
| `tree_polyBloodwood` | [Bloodwood tree by Google](https://icosa.gallery/view/5MenXQd3qRA) | CC BY 3.0 |
| `tree_polyElm` | [Elm tree by Google](https://icosa.gallery/view/68OOL4zL6Co) | CC BY 3.0 |
| `tree_polyQueenPalm` | [Queen Palm Tree by Google](https://icosa.gallery/view/ficLBIjGliK) | CC BY 3.0 |
| `tree_polyBubinga` | [Tree (BubingaTree) by Google](https://icosa.gallery/view/7qYSFCnZTB6) | CC BY 3.0 |

The five source glTF+bin+PNG sets were repacked into the one `.glb` without
geometry changes (attributes de-interleaved); the base-color textures were
downscaled 2048→1024 px for the vendored size budget. Attribution above covers
all three transforms; CC BY 3.0 requires the credit lines, nothing more.
