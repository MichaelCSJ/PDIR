# PDIR — project page

Project page for **Snapshot Polarimetric Display Inverse Rendering**
(ACM Transactions on Graphics 45(6), Article 201 — Proc. SIGGRAPH Asia 2026).

This branch (`project_page`) holds only the website. The training and inference
code lives on `main`.

## Layout

```
index.html                         the whole page
static/css/bulma.min.css           Bulma (vendored)
static/css/index.css               NeRFies base styles + page-specific styles
static/js/index.js                 table best/second-best marking, no dependencies
static/js/fontawesome.all.min.js   icons (vendored)
static/image/*.webp                paper figures, no longer referenced by the page
static/image/slides/               images taken from the talk slides
static/video/                      dynamic-scene clips and the talk-slide videos
```

## Local preview

```bash
python -m http.server 8000
# then open http://localhost:8000
```

## Publishing

Settings → Pages → *Deploy from a branch* → branch `project_page`, folder `/ (root)`.
`.nojekyll` is present so GitHub serves the files as-is.

## Figures and interactive parts

The teaser, imaging-system, network and pBRDF-dataset sections use the
talk-slide media (`SIGA26_PDIR_slide_final.pptx`, slides 28, 14, 18 and the
appendix slides 29-30) in place of the paper figures, built by
`SIGGA2026/PDIR/scripts/talk/build_page_slide_assets.py`.
`image/{teaser,imaging_system,overview,expand_data}.webp` are those paper
figures, rasterized from `figures/*.pdf` in the ACM submission bundle with
PyMuPDF, and are no longer referenced by the page.

Phones (checked at 390 px wide): text baked into a figure shrinks with it, so
the comparison figures carry no text of their own. The method, map and
environment names are HTML, and the figures are cut into label-free pieces by
`SIGGA2026/PDIR/scripts/talk/build_page_label_free.py` (crop and re-encode
only, quality 90, 44.6 dB against the decoded source). Below 768 px the PBR
rows fill the width with the method name above each row; below 640 px the
relighting tiles go three across, and slide media and tile figures run to the
screen edges. The slide-30 animation is unreadable at phone width, so phones
get the three slide-29 stills instead; the QWP and network animations have
portrait versions (`*_mobile.mp4`). Wide and phone variants are marked
`.only-wide` / `.only-narrow` and carry `data-autoplay preload="none"` instead
of `autoplay`; `index.js` loads and plays only the visible one, also after the
width crosses 640 px, so a phone never downloads the wide clips (about 4.9 MB).

Everything else is built from inference output. Every local asset URL carries a
`?v=N` tag, set in `index.html` and in `ASSET_V` in both scripts; bump it
whenever an asset changes, or browsers and the Pages CDN keep serving the old
file under the same name.

| Asset | Built from |
|---|---|
| `image/slides/{encoding,snapshot,pbr_maps}.webp`, `video/relight_env.mp4` | slide 28 (summary): `image31` + `image29` placed at their slide positions in one square tile, `image55`, `image81`, `media17.mp4` |
| `image/slides/camera_qwp.webp`, `video/qwp.mp4` | slide 14: `image35`, `polarization_qwp_cp_to_lp.mp4` |
| `video/framework.mp4` | slide 18: `media7.mp4`, the interleaved-attention animation (`SIGGA2026/PDIR/outputs/talk_figs/03_framework/gold_cat_scene28_interleaved_x2.mp4`) |
| `video/pbrdf_expansion.mp4`, `image/slides/pbrdf_panel_{a,b,c}.webp` | slide 30 (animation, wide screens) and slide 29 (the three steps as stills, phones) of the appendix |
| `video/qwp_mobile.mp4` | portrait (1080x1350) remake of `qwp.mp4` for phones, supplied by the authors; poster from its first frame |
| `video/framework_mobile.mp4` | portrait (1080x1560) version of `framework.mp4` for phones: `make_framework_video.py --layout portrait`, same scene and arguments (`--repeats 2 --fixed_caption "interleaved attention" --hide_x4`); the wide layout of that script still reproduces `framework.mp4` byte for byte. Poster from its first frame |
| `image/slides/*_poster.webp` | the poster frames PowerPoint stored with those videos |
| `image/results/<scene>_pbr.webp` | methods down the rows, modalities across; column 0 is each method's own preprocessed input, exposed to a common foreground mean so the column is comparable &mdash; ours is solved in the linear HDR domain before the gamma, and estimated maps are untouched. Fixed source height (888 px), width follows the object; the page pins one displayed height for every scene and lets the figure run wider than the text column so the flattest object still fits |
| `image/results/<scene>_relight.webp` | `PDIR/outputs/render_12pat_5method_bright_crop`, pattern `AntiDiag` |
| `image/results/<scene>_pbr_{ours,lino,dr,rgbx}.webp`, `<scene>_relight_{target,ours,lino,dr,rgbx}.webp`, `image/envgrid/o<o>_l<l>_tiles.webp` | what the page shows: the two figures above and the environment grids with their text cut off (one image per PBR method row, one per relighting tile, the 4x5 block of each grid). The labelled originals stay as their source |
| `image/envgrid/o{1..3}_l{1..3}.webp` | 12 objects x 20 environments as twelve 4x5 grids, object set and lighting set chosen independently on the page. `fg_gain=2.7`, per-environment exposure into the Reinhard curve (Bund 0.5, Hall and Garden 2.0, Fireplace and Alley 2.4, the rest 1.0), background through `make_perspective_bg` at 65 deg rather than the module's default panoramic crop, mirror ball top-right from `render_env_3scene_5method_xflip/_chromeballs` |
| `video/dynamic_{capture,relit}.mp4` | `outputs/face_pipeline_scene4_20260914_vanila/_videos_realtime_capturefps`, re-encoded from MPEG-4 to H.264 so browsers can play them |
| `image/pbrdf/{rgb,roughness,metallicity,dop,aolp,cop}.webp` | the six sample-cube renders, registered onto one 340x352 frame at 2x. They were exported at different canvas sizes and scales, so each is scaled and shifted by a similarity transform fitted to maximise silhouette IoU against the RGB render (0.98 for the PBR group, 0.99 for the polarimetric one); without that, switching maps makes the spheres jump |
| `webgl/<scene>_{albedo,normal,mat}.png` | `pipeline_vanila_valid_final` maps; `mat` packs roughness, metallicity and mask into R, G, B |
| `webgl/<scene>.js` | the three PNGs above as data: URLs, built by `SIGGA2026/PDIR/scripts/talk/build_relight_texture_js.py`; `relight.js` loads these, because WebGL refuses pixels of images loaded from `file://`, which left the canvas blank when `index.html` was opened from disk. Rebuild them whenever a PNG changes |

Per-method sources (`<safe>` = `<prefix>__<scene>`):

```
Ours    input  pattern_main_hdr_rgb.npy (the raw snapshot)
        maps   SIGGA2026/PDIR/outputs/pipeline_vanila_valid_final/<scene>/
LINO    input  SIGGA2026/lino_pbr/outputs/pdir_real_avg/<safe>/input_avg.png
        maps   same directory, basecolor.png for albedo
DR      input  SIGGA2026/diffusion-renderer/input_real_valid_white_masked/<safe>/frame_00000.png
        maps   SIGGA2026/diffusion-renderer/output_real_valid_white_masked/<safe>/0000.0000.*
RGB-X   input  SIGGA2026/rgbx/rgbx_dataset/input_real_valid_white/<safe>/frame_00000.png
        maps   SIGGA2026/rgbx/rgbx_dataset/output_rgbx_real_valid_white/<safe>/
```

The environment renderer backs the object with `make_panoramic_bg`, which spans
a full 360 deg of longitude across the image width while covering 90 deg of
latitude down its height, so a square frame reads as horizontally squeezed. The
grids swap in `make_perspective_bg`, a pinhole projection, at a 65 deg vertical
field of view with the pitch taken from `bg_v_center`.

`static/js/pbrdf.js` drives the sample browser: the three maps of a group are
stacked in register and one draggable handle splits the frame between them,
left column / top right / bottom right, so a sphere can be read across every
attribute at once. The toggle swaps the PBR triple for the polarimetric one.
Grouping matters for more than meaning: the PBR renders share a white
background and the polarimetric ones a black background, so a split within a
group is seamless and one across groups would not be.

`static/js/relight.js` reproduces `Principled_BRDF.forward`: the light circles
at radius 0.4 about (0, -0.29, 0) while the shaded point sits at (0, 0, 0.5),
the incident direction has its y and z flipped, and the diffuse lobe carries the
Disney retro-reflection term. The shaded values were checked against
`render_relight.py` on scene29 at four angles: max 4/255, mean 0.01/255. The
tone map matches too &mdash; clip to [0,1] at gain 50, no gamma encoding, the
same as `--brightness 50`. A dim camera-side fill (0.2) is added on top so the
shadowed side stays readable; that part is not in the paper.
Until the visitor first drags the canvas or the slider, the light orbits on its
own at 36 deg/s (not while the canvas is scrolled out of view, and not at all
under `prefers-reduced-motion`); after that it stays where they leave it.

Table numbers are transcribed from the paper (Tables 1 and 2 in `7_results.tex`).
Column headers carry `data-dir="higher"`/`"lower"`, and `static/js/index.js`
marks the best and second-best value in each column from that.
