# Bundled terrain textures

The eight `.jpg` files in this directory are the landscape preset's four
splat layers (albedo + normal, 1k, OpenGL-convention normals) from
**[Poly Haven](https://polyhaven.com)**. They are **not** covered by the
project's MIT licence — they are [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/),
which places them in the public domain. Every file's MD5 was verified against
`api.polyhaven.com` at download time (2026-12-13).

| File | Asset | Author | Licence |
| --- | --- | --- | --- |
| `leafy_grass_diff_1k.jpg` | [Leafy Grass](https://polyhaven.com/a/leafy_grass) | Charlotte Baglioni | CC0 1.0 |
| `leafy_grass_nor_gl_1k.jpg` | [Leafy Grass](https://polyhaven.com/a/leafy_grass) | Charlotte Baglioni | CC0 1.0 |
| `aerial_rocks_01_diff_1k.jpg` | [Aerial Rocks 01](https://polyhaven.com/a/aerial_rocks_01) | Rob Tuytel | CC0 1.0 |
| `aerial_rocks_01_nor_gl_1k.jpg` | [Aerial Rocks 01](https://polyhaven.com/a/aerial_rocks_01) | Rob Tuytel | CC0 1.0 |
| `dirt_diff_1k.jpg` | [Dirt](https://polyhaven.com/a/dirt) | Charlotte Baglioni | CC0 1.0 |
| `dirt_nor_gl_1k.jpg` | [Dirt](https://polyhaven.com/a/dirt) | Charlotte Baglioni | CC0 1.0 |
| `snow_01_diff_1k.jpg` | [Snow 01](https://polyhaven.com/a/snow_01) | Rob Tuytel | CC0 1.0 |
| `snow_01_nor_gl_1k.jpg` | [Snow 01](https://polyhaven.com/a/snow_01) | Rob Tuytel | CC0 1.0 |

Direct download URLs (the `dl.polyhaven.org` file server, 1k JPG):

```
https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/<slug>/<slug>_diff_1k.jpg
https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/<slug>/<slug>_nor_gl_1k.jpg
```

Layer order in the engine is `[grass, rock, dirt, snow]`
(`rusty::render::renderer::SplatSpec`): `leafy_grass` → grass,
`aerial_rocks_01` → rock, `dirt` → dirt, `snow_01` → snow. The normals are
the OpenGL-convention (`_nor_gl`) maps, matching the engine's procedural
normal convention (G follows the texture's +Y, z towards the viewer).

CC0 requires nothing of you. Crediting Poly Haven and its authors costs
nothing either.