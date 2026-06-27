#!/usr/bin/env python3
"""
gen_milkyway_skybox.py — Procedurally generate an equirectangular Milky-Way
night-sky texture for the Project80 viewer skybox.

Replaces the previous galaxy-night-landscape.jpg (which is not a pure-sky
equirectangular map and has no real galactic structure) with a physically
plausible synthetic skybox:

  - Background starfield with realistic blackbody-ish color/brightness
    distribution and a power-law magnitude histogram (more faint stars
    than bright ones, like a real sky).
  - A galactic band (Milky Way) running across the sphere along a tilted
    great circle, with a brightness profile that falls off away from the
    galactic plane, mottled with dust-lane darkening.
  - A few diffuse colored nebulae (soft pink H-alpha glow, blue reflection
    nebula tint) for visual richness.
  - Equirectangular projection: u = lon/2pi, v = lat/pi, matching the
    SKYBOX_VERT shader's `atan(d.x,-d.z)` / `asin(d.y)` mapping used in
    viewer/shaders.py.

Output: assets/milkyway_skybox.jpg  (equirectangular, no ground/horizon —
        safe to use as a 360 deg space backdrop, unlike the old asset).
"""

import numpy as np
from PIL import Image, ImageFilter

rng = np.random.default_rng(42)

W, H = 4096, 2048  # equirectangular: 2:1 aspect

# ---------------------------------------------------------------------------
# Coordinate grids
# ---------------------------------------------------------------------------
# u in [0,1) -> longitude in [-pi, pi); v in [0,1) -> latitude in [-pi/2, pi/2)
u = (np.arange(W) + 0.5) / W
v = (np.arange(H) + 0.5) / H
lon = (u * 2.0 - 1.0) * np.pi          # [-pi, pi]
lat = (0.5 - v) * np.pi                # [-pi/2, pi/2], matches asin(d.y) sign convention

LON, LAT = np.meshgrid(lon, lat)       # (H, W) each

# Direction vectors on the unit sphere consistent with the shader's mapping:
#   u = 0.5 + atan2(d.x, -d.z) / 2pi   =>  d.x = cos(lat)*sin(lon), d.z = -cos(lat)*cos(lon)
#   v = 0.5 - asin(d.y) / pi           =>  d.y = sin(lat)
DX = np.cos(LAT) * np.sin(LON)
DY = np.sin(LAT)
DZ = -np.cos(LAT) * np.cos(LON)

# ---------------------------------------------------------------------------
# 1) Deep-space background gradient (very dark navy/black, slight vignette
#    toward the galactic poles so it doesn't look flat).
# ---------------------------------------------------------------------------
img = np.zeros((H, W, 3), dtype=np.float64)
base_dark = 0.012
img[..., 0] = base_dark * 0.9
img[..., 1] = base_dark * 0.95
img[..., 2] = base_dark * 1.15

# ---------------------------------------------------------------------------
# 2) Milky Way galactic band.
#    Define the galactic plane as a great circle tilted by `tilt` from the
#    equator of this equirectangular map, with its ascending node offset by
#    `node`. Angular distance from a point to that great circle gives the
#    "galactic latitude" b used for the brightness falloff.
# ---------------------------------------------------------------------------
tilt = np.radians(62.0)     # tilt of galactic plane vs. map equator
node = np.radians(35.0)     # rotation of the plane's node

# Normal vector to the galactic-plane great circle
n_gal = np.array([
    np.sin(tilt) * np.cos(node),
    np.cos(tilt),
    np.sin(tilt) * np.sin(node),
])
n_gal /= np.linalg.norm(n_gal)

# Galactic latitude b = angle between direction and the galactic plane
dot = DX * n_gal[0] + DY * n_gal[1] + DZ * n_gal[2]
b = np.arcsin(np.clip(dot, -1.0, 1.0))            # 0 on the plane, +-pi/2 at poles

# Longitude-like coordinate along the band (for mottling / dust lanes)
# Project (DX,DY,DZ) onto the plane and take an angle around n_gal.
arbitrary = np.array([0.0, 0.0, 1.0])
if abs(np.dot(arbitrary, n_gal)) > 0.9:
    arbitrary = np.array([1.0, 0.0, 0.0])
e1 = np.cross(n_gal, arbitrary); e1 /= np.linalg.norm(e1)
e2 = np.cross(n_gal, e1)
l_coord = np.arctan2(DX * e2[0] + DY * e2[1] + DZ * e2[2],
                      DX * e1[0] + DY * e1[1] + DZ * e1[2])

# Brightness envelope: bright, fairly narrow core that fades with |b|,
# slightly brighter bulge near l_coord ~ 0.4 rad (off-center, like Sagittarius)
band_width = 0.085
core = np.exp(-(b**2) / (2 * band_width**2))
# sharper inner core on top of the broader glow, like a real Milky Way band
inner_width = 0.035
inner_core = np.exp(-(b**2) / (2 * inner_width**2))
bulge = 0.8 * np.exp(-((l_coord - 0.4) ** 2) / (2 * 0.45 ** 2))
band_intensity = (0.55 * core + 0.65 * inner_core) * (1.0 + bulge)

# Dust-lane mottling: multiplicative MULTI-SCALE noise (coarse structure +
# fine filaments) that darkens patches of the band, mimicking real dust lanes
# instead of one blobby coarse field.
def smooth_noise_field(shape_small, out_shape, seed_rng):
    coarse = seed_rng.normal(0.0, 1.0, size=shape_small)
    coarse = (coarse - coarse.min()) / (coarse.max() - coarse.min())
    return np.array(
        Image.fromarray((coarse * 255).astype(np.uint8)).resize(out_shape[::-1], Image.BICUBIC),
        dtype=np.float64,
    ) / 255.0

dust_coarse = smooth_noise_field((40, 80), (H, W), rng)
dust_mid    = smooth_noise_field((120, 240), (H, W), rng)
dust_fine   = smooth_noise_field((360, 720), (H, W), rng)
dust_field = 0.5 * dust_coarse + 0.32 * dust_mid + 0.18 * dust_fine
dust_field = (dust_field - dust_field.min()) / (dust_field.max() - dust_field.min())

# Push the distribution so dust lanes carve distinct dark channels rather
# than a uniform haze: emphasize low values (dark lanes), keep highs open.
dust_shaped = dust_field ** 1.6
dust_factor = 0.20 + 0.95 * dust_shaped     # multiplicative factor in [0.20, 1.15]
dust_factor = 1.0 - core * (1.0 - dust_factor) * 0.92

band_intensity *= dust_factor
band_intensity = np.clip(band_intensity, 0.0, None)

# Galactic band color: warm pale-gold core fading to cool blue-white haze
band_color = np.empty((H, W, 3))
band_color[..., 0] = 0.88
band_color[..., 1] = 0.84
band_color[..., 2] = 0.74
img += band_intensity[..., None] * band_color * 0.85

# ---------------------------------------------------------------------------
# 3) Diffuse colored nebulae (a handful of soft blobs near the galactic band)
# ---------------------------------------------------------------------------
def add_nebula(img, center_dir, angular_radius, color, peak):
    center_dir = center_dir / np.linalg.norm(center_dir)
    cosang = DX * center_dir[0] + DY * center_dir[1] + DZ * center_dir[2]
    ang = np.arccos(np.clip(cosang, -1.0, 1.0))
    falloff = np.exp(-(ang**2) / (2 * angular_radius**2))
    # mottle the nebula with its own coarse noise for a wispy look
    coarse_n = rng.normal(0.0, 1.0, size=(48, 96))
    wisp = np.array(Image.fromarray(
        ((coarse_n - coarse_n.min()) / (coarse_n.max() - coarse_n.min()) * 255).astype(np.uint8)
    ).resize((W, H), Image.BICUBIC), dtype=np.float64) / 255.0
    falloff = falloff * (0.5 + 0.7 * wisp)
    for c in range(3):
        img[..., c] += peak * falloff * color[c]
    return img

def dir_from_lb(l_deg, b_deg, n_gal, e1, e2):
    l = np.radians(l_deg); b = np.radians(b_deg)
    return (np.cos(b) * np.cos(l)) * e1 + (np.cos(b) * np.sin(l)) * e2 + np.sin(b) * n_gal

nebulae = [
    dict(l=20,  b=1.5, r=0.055, color=(1.00, 0.42, 0.52), peak=0.55),  # H-alpha pink, near core
    dict(l=-35, b=3,   r=0.040, color=(0.45, 0.55, 1.00), peak=0.40),  # blue reflection neb
    dict(l=70,  b=-2,  r=0.045, color=(0.95, 0.55, 0.35), peak=0.35), # warm emission patch
    dict(l=-80, b=4,   r=0.035, color=(0.55, 0.75, 1.00), peak=0.30),  # faint blue wisp, off-plane
]
for neb in nebulae:
    cdir = dir_from_lb(neb["l"], neb["b"], n_gal, e1, e2)
    img = add_nebula(img, cdir, neb["r"], neb["color"], neb["peak"])

# ---------------------------------------------------------------------------
# 4) Starfield: power-law magnitude distribution, denser near the galactic
#    band, sparse blackbody color variation (blue-white to warm orange).
# ---------------------------------------------------------------------------
def blackbody_rgb(temp_k):
    """Very rough blackbody color approximation, temp in [3000, 12000] K."""
    t = np.clip(temp_k, 1000, 40000) / 100.0
    if t <= 66:
        r = 255
    else:
        r = 329.698727446 * ((t - 60) ** -0.1332047592)
    if t <= 66:
        g = 99.4708025861 * np.log(t) - 161.1195681661
    else:
        g = 288.1221695283 * ((t - 60) ** -0.0755148492)
    if t >= 66:
        b = 255
    elif t <= 19:
        b = 0
    else:
        b = 138.5177312231 * np.log(t - 10) - 305.0447927307
    return np.clip(np.array([r, g, b]) / 255.0, 0.0, 1.0)

n_stars = 120000
# Bias star positions toward the galactic plane (denser star field there)
band_bias = 0.5 + 1.5 * np.exp(-(np.linspace(-np.pi/2, np.pi/2, 4000) ** 2) / (2 * 0.35 ** 2))
band_bias /= band_bias.sum()

star_layer = np.zeros((H, W, 3), dtype=np.float64)

# Sample directions: mixture of uniform-on-sphere and galactic-plane-biased
n_uniform = int(n_stars * 0.55)
n_biased = n_stars - n_uniform

# Uniform-on-sphere samples
z_u = rng.uniform(-1, 1, n_uniform)
theta_u = rng.uniform(0, 2 * np.pi, n_uniform)
r_u = np.sqrt(np.clip(1 - z_u**2, 0, 1))
sx_u, sy_u, sz_u = r_u * np.cos(theta_u), z_u, r_u * np.sin(theta_u)

# Plane-biased samples: small b, uniform l, then rotate into world via e1,e2,n_gal
b_b = rng.normal(0.0, 0.18, n_biased)
l_b = rng.uniform(-np.pi, np.pi, n_biased)
sx_b = (np.cos(b_b) * np.cos(l_b))[:, None] * e1 + \
       (np.cos(b_b) * np.sin(l_b))[:, None] * e2 + \
       np.sin(b_b)[:, None] * n_gal
sx_b, sy_b, sz_b = sx_b[:, 0], sx_b[:, 1], sx_b[:, 2]

SX = np.concatenate([sx_u, sx_b])
SY = np.concatenate([sy_u, sy_b])
SZ = np.concatenate([sz_u, sz_b])

# Convert directions back to (px, py) pixel coords using the same mapping
star_lon = np.arctan2(SX, -SZ)
star_lat = np.arcsin(np.clip(SY, -1.0, 1.0))
px = ((star_lon / np.pi + 1.0) * 0.5 * W).astype(int) % W
py = ((0.5 - star_lat / np.pi) * H).astype(int)
py = np.clip(py, 0, H - 1)

# Power-law brightness (many faint stars, few bright ones)
mag_rand = rng.power(2.4, size=n_stars)          # in (0,1], skewed toward 1
brightness = 0.10 + 2.4 * (1.0 - mag_rand) ** 2.2
brightness *= rng.uniform(0.7, 1.0, size=n_stars)

temps = rng.choice(
    [3200, 4500, 5800, 7000, 9500, 13000],
    size=n_stars,
    p=[0.12, 0.20, 0.28, 0.20, 0.13, 0.07],
)

# Splat stars onto the layer, vectorized in three brightness tiers so the
# brightest stars get a soft proportional glow (核 + halo) instead of a fixed
# 3x3 box — this keeps them visible even after JPEG compression / downscale.
order = np.argsort(brightness)
b_sorted = brightness[order]
q70 = np.quantile(brightness, 0.70)
q95 = np.quantile(brightness, 0.95)
q995 = np.quantile(brightness, 0.995)

faint_mask  = brightness < q70
mid_mask    = (brightness >= q70) & (brightness < q95)
bright_mask = (brightness >= q95) & (brightness < q995)
vbright_mask = brightness >= q995

def splat(mask, halo_radius, halo_weight):
    idxs = np.nonzero(mask)[0]
    for i in idxs:
        x, y, br = px[i], py[i], brightness[i]
        col = blackbody_rgb(temps[i]) * br
        star_layer[y, x] += col
        if halo_radius > 0:
            for ddx in range(-halo_radius, halo_radius + 1):
                for ddy in range(-halo_radius, halo_radius + 1):
                    if ddx == 0 and ddy == 0:
                        continue
                    d2 = ddx * ddx + ddy * ddy
                    if d2 > halo_radius * halo_radius:
                        continue
                    w = halo_weight * np.exp(-d2 / (2 * (halo_radius * 0.6) ** 2))
                    xx, yy = (x + ddx) % W, np.clip(y + ddy, 0, H - 1)
                    star_layer[yy, xx] += col * w

splat(faint_mask, 0, 0.0)
splat(mid_mask, 1, 0.4)
splat(bright_mask, 2, 0.55)
splat(vbright_mask, 4, 0.7)

img += star_layer

# ---------------------------------------------------------------------------
# 5) Tone mapping, mild bloom, gamma, and export
# ---------------------------------------------------------------------------
img = np.clip(img, 0.0, None)
# simple Reinhard-ish tone map to keep the brightest stars from clipping hard
img = img / (1.0 + 0.6 * img)
img = np.clip(img, 0.0, 1.0)
img = np.power(img, 1.0 / 1.6)  # gentle gamma lift for visibility on screen

img_u8 = (img * 255).astype(np.uint8)
pil_img = Image.fromarray(img_u8, mode="RGB")

# Light bloom: blur a copy and additively blend back for star glow softness
# (kept subtle so it doesn't wash out the galactic dust-lane contrast)
bloom = pil_img.filter(ImageFilter.GaussianBlur(radius=1.4))
bloom_arr = np.asarray(bloom, dtype=np.float64)
base_arr = np.asarray(pil_img, dtype=np.float64)
combined = np.clip(base_arr + 0.12 * bloom_arr, 0, 255).astype(np.uint8)
final_img = Image.fromarray(combined, mode="RGB")

out_path = "/home/claude/project/Project80_DQ_GNC/assets/milkyway_skybox.jpg"
final_img.save(out_path, quality=92)
print(f"Saved {out_path}  size={final_img.size}")
