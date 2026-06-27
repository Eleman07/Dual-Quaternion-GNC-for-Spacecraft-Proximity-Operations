Free asset sources used as references for this project:

- NASA Earth 3D Model: https://science.nasa.gov/resource/earth-3d-model/
- NASA Earth with Clouds 3D Model: https://science.nasa.gov/resource/earth-with-clouds-3d-model/
- NASA International Space Station 3D Model: https://science.nasa.gov/resource/international-space-station-3d-model/
- NASA SMAP 3D Model: https://smap.jpl.nasa.gov/resources/99/smap-3d-model/
- NASA GRACE-FO 3D Model: https://gracefo.jpl.nasa.gov/resources/86/grace-fo-3d-model/
- Poly Haven HDRIs: https://polyhaven.com/hdris/
- Poly Haven Mossy Forest HDRI: https://polyhaven.com/a/mossy_forest
- Poly Haven Qwantani Noon HDRI: https://polyhaven.com/a/qwantani_noon
- ambientCG Night Sky HDRI 003: https://ambientcg.com/view?id=NightSkyHDRI003

All of these sources advertise free/CC0 or free-to-download usage on their respective pages.

## Current viewer assets (chaser / target / skybox)

- `artemis_ii.glb` — chaser model, user-provided.
- `spacex_starship.glb` — target model, user-provided.
- `milkyway_skybox.jpg` — **not** a downloaded asset. Generated procedurally
  by `tools/gen_milkyway_skybox.py` (synthetic starfield + tilted galactic
  band + dust-lane mottling + a few diffuse nebulae), because the Poly Haven
  CDN/download hosts were not reachable from the environment this project
  was assembled in. If you'd rather use a real photographed HDRI, Poly
  Haven's "Qwantani Night (Pure Sky)" (CC0, https://polyhaven.com/a/qwantani_night_puresky)
  is a good drop-in replacement — download the 8K tonemapped JPG and point
  `viewer/renderer.py`'s skybox texture path at it instead.
