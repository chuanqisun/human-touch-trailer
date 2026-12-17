"""
Build the 9:16 Instagram Reel Animated Poster (`poster_reel_9x16.html`)
faithful to `reference-poster.png`:

  1. Exact 9:16 vertical reel frame (1080x1920 logical proportions) with
     Instagram Reels top (~12.5%) and bottom (~21%) overlay safe zones.
  2. Extracts the exact MIT + Media Lab logo, AHA logo, custom pixel titles
     (HUMAN TOUCH / MIT Media Lab Hackathon / Jan 14 2027 Cambridge MA), and
     Sponsored by Google DeepMind lockup directly from `reference-poster.png`
     as crisp transparent PNG data URIs.
  3. True Three.js OrthographicCamera (isometric parallel projection) with a
     sculpted non-flat alpine mountain profile and bold, high-contrast crisp
     white strokes (zero mid-wall horizontal stripes — only bold vertical edges,
     crisp silhouette roofline, and level ground baseline at y = 0).
  4. Choreographed 5-second cadence:
       - 0.00s -> 1.55s: Pure isometric side-profile horizontal rotation
       - 1.55s -> 4.00s: Surprising vertical pitch upward + silky settle onto
                         the flat upright 100% scannable Thumbprint QR code
       - 4.00s -> 5.00s: Crisp 1-second staggered reveal of logos & event titles
  5. Zero UI fluff — pure unobstructed poster canvas (click or Space/R replays).
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image


def dist_to_segment(x, y, x0, y0, x1, y1):
    vx, vy = x1 - x0, y1 - y0
    l2 = vx * vx + vy * vy + 1e-12
    t = np.clip(((x - x0) * vx + (y - y0) * vy) / l2, 0.0, 1.0)
    return np.hypot(x - (x0 + t * vx), y - (y0 + t * vy))


def extract_transparent_crop(
    ref_arr: np.ndarray,
    box: tuple[int, int, int, int],
    pure_white: bool = False,
) -> tuple[str, int, int]:
    """
    Extract a transparent PNG data URI from `reference-poster.png` (#1A6DFF bg).
    - pure_white=True: keys pure white logos cleanly via R channel (zero blue fringe).
    - pure_white=False: preserves subtle dark-cobalt drop shadow & DeepMind shading
      while cleanly keying out flat #1A6DFF background.
    """
    x0, y0, x1, y1 = box
    crop = ref_arr[y0:y1, x0:x1].astype(np.float32)
    h, w = crop.shape[:2]

    if pure_white:
        # Pure white on RGB(26, 109, 255) -> exact linear alpha from red channel
        alpha = np.clip((crop[:, :, 0] - 26.0) / (255.0 - 26.0), 0.0, 1.0)
        alpha = np.where(alpha < 0.03, 0.0, alpha)
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[:, :, :3] = 255
        rgba[:, :, 3] = np.round(alpha * 255.0).astype(np.uint8)
    else:
        bg = np.array([26.0, 109.0, 255.0], dtype=np.float32)
        dist = np.linalg.norm(crop - bg[None, None, :], axis=2)
        # Smooth alpha ramp over [8..34] so flat #1A6DFF becomes 100% transparent
        # while both crisp white glyphs and subtle dark-blue drop shadows stay exact!
        alpha = np.clip((dist - 8.0) / 26.0, 0.0, 1.0)
        # For white pixels, un-premultiply slight blue AA fringe toward clean white
        is_bright = crop[:, :, 0] > 40.0
        out_rgb = crop.copy()
        a_white = np.clip((crop[:, :, 0] - 26.0) / (255.0 - 26.0), 0.0, 1.0)
        out_rgb[is_bright] = 255.0
        alpha = np.where(is_bright, a_white, alpha)
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[:, :, :3] = np.clip(np.round(out_rgb), 0, 255).astype(np.uint8)
        rgba[:, :, 3] = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}", w, h


def extract_alpine_voxels(png_path: Path) -> dict:
    """
    Extract the 3,147 verified QR voxels from `thumbprint_qr_poster.png` and
    assign a dramatic, non-flat-topped alpine mountain heightfield (peak = 1.0,
    no mesa clipping, graceful asymmetric summit spire + secondary ridge shoulder).
    """
    im = Image.open(png_path).convert("RGB")
    w, h = im.size
    scale = 18
    rows, cols = h // scale, w // scale
    mat = np.zeros((rows, cols), dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            if im.getpixel((c * scale + scale // 2, r * scale + scale // 2))[0] > 140:
                mat[r, c] = 1

    ys = np.where(mat.any(axis=1))[0]
    xs = np.where(mat.any(axis=0))[0]
    r_min, r_max = max(0, int(ys[0]) - 2), min(rows, int(ys[-1]) + 3)
    c_min, c_max = max(0, int(xs[0]) - 2), min(cols, int(xs[-1]) + 3)
    sub = mat[r_min:r_max, c_min:c_max]
    sh, sw = sub.shape

    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float64)
    oy = yy + r_min - 7.0
    ox = xx + c_min - 7.0
    ph, pw = 112.0, 80.0

    nx = (ox - (pw - 1) * 0.50) / (pw * 0.484)
    ny = (oy - (ph - 1) * 0.50) / (ph * 0.490)
    taper = 1.0 - 0.070 * np.clip(-ny, 0.0, 1.0) - 0.030 * np.clip(ny - 0.40, 0.0, 1.0)
    r_oval = (np.abs(nx / taper) ** 2.08 + np.abs(ny) ** 2.08) ** (1.0 / 2.08)

    dx = ox - (pw - 1) * 0.500
    dy = oy - (ph - 1) * 0.495
    L = 80.0
    tilt = np.deg2rad(-5.5)
    ux = dx * np.cos(tilt) - dy * np.sin(tilt)
    uy = dx * np.sin(tilt) + dy * np.cos(tilt)

    ts = np.linspace(0.0, 1.0, 28)
    px_pts = L * (0.04 - 0.06 * ts - 0.16 * (ts ** 2.3))
    py_pts = L * (-0.17 + 0.44 * ts)
    lower_widen = 1.0 / (1.0 + 0.45 * np.clip((uy - L * 0.22) / (L * 0.45), 0.0, 1.6) ** 1.5)
    wx = ux * 1.10 * lower_widen
    wy = uy * 0.92

    d = np.full_like(ux, 1e9)
    for i in range(len(ts) - 1):
        d = np.minimum(
            d,
            dist_to_segment(
                wx, wy,
                px_pts[i] * 1.10, py_pts[i] * 0.92,
                px_pts[i + 1] * 1.10, py_pts[i + 1] * 0.92,
            ),
        )

    d_max = float(np.percentile(d[r_oval <= 1.02], 99))
    u = np.clip(d / d_max, 0.0, 1.0)

    # Sculpted non-flat alpine mountain: soaring upper-loop summit spire + secondary lower shoulder
    ridge_core = (1.0 - u) ** 1.50
    main_peak = 0.58 * np.exp(-(((ux - 2.0) / 17.0) ** 2 + ((uy + 9.0) / 21.0) ** 2))
    sub_peak = 0.24 * np.exp(-(((ux + 11.0) / 14.0) ** 2 + ((uy - 15.0) / 16.0) ** 2))
    ang = np.arctan2(uy, ux)
    spurs = 0.055 * np.sin(3.0 * ang + 0.5) * (u * (1.0 - u) * 4.0)
    oval_env = np.clip(1.0 - np.clip((r_oval - 0.82) / 0.24, 0.0, 1.0) ** 2, 0.0, 1.0)

    raw_h = np.maximum((ridge_core + main_peak + sub_peak + spurs) * (0.12 + 0.88 * oval_env), 0.0)
    h_max = float(raw_h[sub == 1].max())
    height_norm = np.clip(0.04 + 0.96 * (raw_h / h_max), 0.04, 1.0)

    # Level the 3 QR finder plateaus cleanly
    qr_r, qr_c, n9 = 36 - r_min, 20 - c_min, 53
    is_finder = np.zeros((sh, sw), dtype=np.uint8)
    for fr, fc in [(qr_r, qr_c), (qr_r, qr_c + n9 - 7), (qr_r + n9 - 7, qr_c)]:
        is_finder[fr:fr + 7, fc:fc + 7] = 1
        height_norm[fr:fr + 7, fc:fc + 7] = float(np.mean(height_norm[fr:fr + 7, fc:fc + 7]))

    voxels = []
    for r in range(sh):
        for c in range(sw):
            if sub[r, c] == 1:
                voxels.append([
                    int(c),
                    int(r),
                    int(round(float(height_norm[r, c]) * 1000)),
                    int(is_finder[r, c]),
                ])

    return {"rows": sh, "cols": sw, "voxels": voxels}


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Human Touch — Animated Poster (9:16)</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }

    html, body {
      width: 100%;
      height: 100%;
      overflow: hidden;
      background: #0A0F1E;
      display: grid;
      place-items: center;
      user-select: none;
    }

    /* Exact 9:16 Instagram Reel Stage — scales cleanly to fill any viewport */
    #reel {
      position: relative;
      height: min(100vh, calc(100vw * 16 / 9));
      width: min(100vw, calc(100vh * 9 / 16));
      background: #1A6DFF;
      overflow: hidden;
      cursor: pointer;
    }

    #canvas-wrap {
      position: absolute;
      inset: 0;
    }

    canvas {
      display: block;
      width: 100%;
      height: 100%;
    }

    /*
     * Instagram Reels Safe Zones (9:16 = 1080 x 1920):
     *   - Top unsafe overlay zone:    0% .. 12.5% (status bar, Reels label, camera icon)
     *   - Bottom unsafe overlay zone: 79.5% .. 100% (caption, handle, audio, nav bar)
     *   - Side safe padding:          7.5% left & right
     */
    .poster-layer {
      position: absolute;
      inset: 0;
      pointer-events: none;
    }

    .reveal {
      opacity: 0;
      transform: translateY(10px);
      will-change: opacity, transform;
    }

    .header-band {
      position: absolute;
      top: 12.6%;
      left: 7.4%;
      right: 7.4%;
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
    }

    .logo-mit {
      width: 23.5%;
      height: auto;
      display: block;
    }

    .logo-aha {
      width: 11.6%;
      height: auto;
      display: block;
    }

    .footer-band {
      position: absolute;
      top: 62.2%;
      left: 7.4%;
      right: 7.4%;
      display: flex;
      flex-direction: column;
      align-items: center;
    }

    .line-title {
      width: 75%;
      height: auto;
      display: block;
    }

    .line-sub1 {
      width: 75%;
      height: auto;
      display: block;
      margin-top: 2.0%;
    }

    .line-sub2 {
      width: 75%;
      height: auto;
      display: block;
      margin-top: 1.7%;
    }

    .line-sponsor {
      width: 75%;
      height: auto;
      display: block;
      margin-top: 4.0%;
    }
  </style>

  <script type="importmap">
    {
      "imports": {
        "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js"
      }
    }
  </script>
</head>
<body>
  <div id="reel" title="Click or press Space / R to replay">
    <div id="canvas-wrap"></div>

    <!-- Authentic reference-poster.png logos & pixel typography, placed inside IG Reels safe zones -->
    <div class="poster-layer">
      <div class="header-band">
        <img id="el-mit" class="logo-mit reveal" src="__IMG_MIT__" alt="MIT Media Lab" />
        <img id="el-aha" class="logo-aha reveal" src="__IMG_AHA__" alt="AHA Advancing Humans with AI" />
      </div>

      <div class="footer-band">
        <img id="el-title" class="line-title reveal" src="__IMG_TITLE__" alt="HUMAN TOUCH" />
        <img id="el-sub1" class="line-sub1 reveal" src="__IMG_SUB1__" alt="MIT Media Lab Hackathon" />
        <img id="el-sub2" class="line-sub2 reveal" src="__IMG_SUB2__" alt="Jan 14 2027 Cambridge MA" />
        <img id="el-sponsor" class="line-sponsor reveal" src="__IMG_SPONSOR__" alt="Sponsored by Google DeepMind" />
      </div>
    </div>
  </div>

  <script type="module">
    import * as THREE from 'three';

    const DATA = __DATA_JSON__;
    const { rows, cols, voxels } = DATA;
    const COUNT = voxels.length;
    const cx = (cols - 1) * 0.5;
    const cz = (rows - 1) * 0.5;

    const reelEl = document.getElementById('reel');
    const wrapEl = document.getElementById('canvas-wrap');

    // -------------------------------------------------------------------------
    // Renderer & Pure #1A6DFF Scene
    // -------------------------------------------------------------------------
    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true,
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    wrapEl.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x1A6DFF);

    // -------------------------------------------------------------------------
    // TRUE ISOMETRIC CAMERA (OrthographicCamera)
    //   - Dead-flat architectural baseline in side profile (zero fish-eye!)
    //   - 100.0% pixel-exact scannable QR code at top-down zenith (zero parallax!)
    //
    // Vertical framing for 9:16 (1080 x 1920):
    //   Header occupies ~12.6%..17.6%, Footer starts at 66.8% -> hero center = 42.2%
    //   Offsetting the Orthographic frustum vertically shifts the hero cleanly up
    //   into the poster's exact thumbprint sweet spot without tilting the camera!
    // -------------------------------------------------------------------------
    const ASPECT = 9 / 16;
    const BASE_HALF_H = 132.0; // Settled thumbprint (107 tall) spans 40.5% of 9:16 height, 53.3% width
    const HERO_OFFSET_Y = -0.098; // Centers thumbprint cleanly at ~40.2% height between header & title

    const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 1, 2000);
    const lookTarget = new THREE.Vector3(0, 14, 0);

    function updateOrthoFrustum(zoomFactor, verticalBias) {
      const halfH = BASE_HALF_H / zoomFactor;
      const halfW = halfH * ASPECT;
      const shift = halfH * 2.0 * verticalBias;
      camera.left = -halfW;
      camera.right = halfW;
      camera.top = halfH + shift;
      camera.bottom = -halfH + shift;
      camera.updateProjectionMatrix();
    }

    function resizeRenderer() {
      const rect = reelEl.getBoundingClientRect();
      renderer.setSize(Math.max(1, Math.round(rect.width)), Math.max(1, Math.round(rect.height)), false);
    }
    resizeRenderer();
    window.addEventListener('resize', resizeRenderer);

    // -------------------------------------------------------------------------
    // Instanced Isometric Alpine Monolith Geometry (Pure 2-Color #1A6DFF + #FFFFFF)
    //   - Bold high-contrast vertical edges + crisp white roofline cap + level
    //     ground-level horizontal baseline (y = 0)
    //   - ZERO mid-wall horizontal bands
    //   - Collapses cleanly to 100% pure flat #FFFFFF QR pixels at zenith!
    // -------------------------------------------------------------------------
    const MAX_PEAK = 44.0;
    const boxGeo = new THREE.BoxGeometry(1.0, 1.0, 1.0);
    boxGeo.translate(0, 0.5, 0);

    const aGridPos = new Float32Array(COUNT * 2);
    const aElev = new Float32Array(COUNT);
    for (let i = 0; i < COUNT; i++) {
      const [c, r, hInt] = voxels[i];
      aGridPos[i * 2] = c - cx;
      aGridPos[i * 2 + 1] = r - cz;
      aElev[i] = hInt / 1000.0;
    }
    boxGeo.setAttribute('aGridPos', new THREE.InstancedBufferAttribute(aGridPos, 2));
    boxGeo.setAttribute('aElev', new THREE.InstancedBufferAttribute(aElev, 1));

    const uniforms = {
      uViewDir: { value: new THREE.Vector3(0, 0.2, 1).normalize() },
    };

    const mat = new THREE.ShaderMaterial({
      uniforms,
      vertexShader: /* glsl */`
        attribute vec2 aGridPos;
        attribute float aElev;

        varying vec3 vNormal;
        varying float vSideU;
        varying float vWorldY;
        varying float vColH;

        void main() {
          float h = max(1.0, aElev * ${MAX_PEAK.toFixed(1)});

          // Constant crisp 1.001 footprint: zero size pop during settle, zero seams in 2D QR!
          vec3 pos = vec3(
            aGridPos.x + position.x * 1.001,
            position.y * h,
            aGridPos.y + position.z * 1.001
          );

          vNormal = normalize(normal);
          vSideU = abs(normal.x) > 0.5 ? (position.z + 0.5) : (position.x + 0.5);
          vWorldY = pos.y;
          vColH = h;

          gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
        }
      `,
      fragmentShader: /* glsl */`
        uniform vec3 uViewDir;

        varying vec3 vNormal;
        varying float vSideU;
        varying float vWorldY;
        varying float vColH;

        const vec3 COBALT = vec3(26.0/255.0, 109.0/255.0, 1.0);
        const vec3 WHITE  = vec3(1.0);

        void main() {
          // Top cap is ALWAYS 100% pure flat #FFFFFF (innate 1-bit pixel rooftop -> exact 2D QR!)
          if (vNormal.y > 0.5) {
            gl_FragColor = vec4(WHITE, 1.0);
            return;
          }

          // Innate physical optics on vertical walls (NO fake color flash, NO timer fade!):
          //   - faceVis = how directly this wall faces the orthographic camera (0 when edge-on at zenith)
          //   - roofVis = how open the horizontal +Y white roof is (uViewDir.y = cos(polar))
          float faceVis = abs(dot(vNormal, uViewDir));
          float roofVis = clamp(uViewDir.y, 0.0, 1.0);

          // Grazing-angle attenuation: naturally slims and retires strokes as walls turn edge-on
          // (prevents dense moire at grazing horizontal angles AND lets cobalt walls telescope
          // silently behind pure white rooftops as the camera reaches top-down zenith!)
          float edgeAtten = smoothstep(0.03, 0.34, faceVis);

          float fwU = max(fwidth(vSideU), 0.004);
          float fwY = max(fwidth(vWorldY), 0.035);

          // Bold crisp vertical architectural edges when broadside, naturally slimming near edge-on
          float dU = min(vSideU, 1.0 - vSideU);
          float vWidth = max(fwU * 1.95, 0.078) * mix(0.45, 1.0, edgeAtten);
          float vertEdge = (1.0 - smoothstep(vWidth * 0.40, vWidth, dU)) * edgeAtten;

          // Roofline rim: reinforces the white roof silhouette ONLY while the physical +Y white
          // roof is foreshortened thin in side profile (roofVis small), handing off seamlessly
          // to the real +Y white rooftop once elevation opens up — zero mid-wall stripes!
          float rimNeed = smoothstep(0.58, 0.22, roofVis);
          float topWidth = max(fwY * 2.15, 0.20);
          float topRim = (1.0 - smoothstep(topWidth * 0.40, topWidth, vColH - vWorldY)) * rimNeed * smoothstep(0.04, 0.22, faceVis);

          // Crisp horizontal ground-level baseline strictly at y = 0 (naturally retires at zenith)
          float gndWidth = max(fwY * 2.30, 0.24);
          float groundLine = (1.0 - smoothstep(gndWidth * 0.40, gndWidth, vWorldY)) * smoothstep(0.04, 0.28, faceVis);

          // Bold pure-white contrast on facing walls; cobalt wall body matches poster bg seamlessly!
          float strokeStrength = mix(0.76, 1.0, smoothstep(0.25, 0.78, faceVis));
          float wire = max(max(vertEdge * strokeStrength, topRim), groundLine);

          vec3 col = mix(COBALT, WHITE, wire);
          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });

    const mesh = new THREE.InstancedMesh(boxGeo, mat, COUNT);
    const id = new THREE.Matrix4();
    for (let i = 0; i < COUNT; i++) mesh.setMatrixAt(i, id);
    mesh.instanceMatrix.needsUpdate = true;
    mesh.frustumCulled = false;
    scene.add(mesh);

    // -------------------------------------------------------------------------
    // Choreography Helpers (4.00s settle + 1.00s staggered poster text reveals)
    // -------------------------------------------------------------------------
    const clamp01 = (x) => Math.max(0, Math.min(1, x));
    const lerp = (a, b, t) => a + (b - a) * t;
    const smoothstep = (e0, e1, x) => {
      const t = clamp01((x - e0) / (e1 - e0));
      return t * t * (3 - 2 * t);
    };
    const easeOutExpo = (x) => (x >= 1 ? 1 : 1 - Math.pow(2, -9 * clamp01(x)));
    // Exact cubic-Bezier solver (Newton-Raphson) for silky C2 overlapping camera arcs
    function cubicBezier(x, p1x, p1y, p2x, p2y) {
      if (x <= 0) return 0;
      if (x >= 1) return 1;
      let t = x;
      for (let i = 0; i < 8; i++) {
        const mt = 1 - t;
        const bx = 3 * mt * mt * t * p1x + 3 * mt * t * t * p2x + t * t * t;
        const dbx = 3 * mt * mt * p1x + 6 * mt * t * (p2x - p1x) + 3 * t * t * (1 - p2x);
        t = clamp01(t - (bx - x) / Math.max(dbx, 1e-6));
      }
      const mt = 1 - t;
      return 3 * mt * mt * t * p1y + 3 * mt * t * t * p2y + t * t * t;
    }

    // Staggered 1-second poster reveal, overlapping gently with the final 0.18s velvet landing
    const revealElements = [
      { el: document.getElementById('el-mit'),     t0: 3.84, t1: 4.32, dy: -6 },
      { el: document.getElementById('el-aha'),     t0: 3.90, t1: 4.38, dy: -6 },
      { el: document.getElementById('el-title'),   t0: 3.88, t1: 4.42, dy: 12 },
      { el: document.getElementById('el-sub1'),    t0: 4.10, t1: 4.62, dy: 10 },
      { el: document.getElementById('el-sub2'),    t0: 4.26, t1: 4.76, dy: 10 },
      { el: document.getElementById('el-sponsor'), t0: 4.46, t1: 4.96, dy: 8 },
    ];

    const CAM_DIST = 420.0;
    const sph = new THREE.Spherical();
    const viewDirTmp = new THREE.Vector3();

    function applyTimeline(t) {
      // =======================================================================
      // Unified Helical Motion (0.00s -> 4.00s) + Poster Reveal (4.00s -> 5.00s)
      //
      //  - Horizontal (azimuth): ONE single unbroken monotonic sweep (-128° -> 0°)
      //    across the full 4.00s — zero stop, zero direction reversal, zero kink.
      //  - Vertical (polar): holds low side profile (81°) for the opening ~0.82s
      //    so horizontal orbit establishes first, then awakens smoothly *while
      //    horizontal speed is near peak*, surging together in one fluid spiral
      //    arc and decelerating in locked synchrony into dead-still 0° at 4.00s.
      // =======================================================================
      const T_SETTLE = 4.00;
      const SIDE_POLAR = THREE.MathUtils.degToRad(81.0);
      const ZENITH_POLAR = 0.0001;

      // 1. Continuous unbroken horizontal orbit (-128 deg -> 0 deg upright)
      const sAz = clamp01(t / T_SETTLE);
      const eAz = cubicBezier(sAz, 0.25, 0.04, 0.16, 1.0);
      const azDeg = -128.0 * (1.0 - eAz);
      const azimuth = THREE.MathUtils.degToRad(azDeg);

      // 2. Overlapping vertical pitch (awakens softly at t=0.82s, overlaps 80% of orbit!)
      const uPol = clamp01((t - 0.82) / (T_SETTLE - 0.82));
      const ePolar = cubicBezier(uPol, 0.45, 0.0, 0.15, 1.0);
      const polar = lerp(SIDE_POLAR, ZENITH_POLAR, ePolar);

      // Smoothly couple zoom, vertical poster framing, and lookTarget.y to the exact same lift curve
      const zoom = lerp(1.24, 1.00, ePolar);
      const vBias = lerp(-0.025, HERO_OFFSET_Y, ePolar);
      updateOrthoFrustum(zoom, vBias);

      lookTarget.set(0, lerp(16.5, 0.0, ePolar), 0);

      sph.set(CAM_DIST, polar, azimuth);
      camera.position.setFromSpherical(sph).add(lookTarget);
      camera.lookAt(lookTarget);

      // Feed exact orthographic view vector to shader — drives all optical transitions naturally!
      viewDirTmp.copy(camera.position).sub(lookTarget).normalize();
      uniforms.uViewDir.value.copy(viewDirTmp);

      // Staggered poster typography & logo reveals
      for (const item of revealElements) {
        const p = clamp01((t - item.t0) / (item.t1 - item.t0));
        const e = easeOutExpo(p);
        item.el.style.opacity = e.toFixed(4);
        const yOff = item.dy * (1 - e);
        item.el.style.transform = `translateY(${yOff.toFixed(2)}px)`;
      }

      renderer.render(scene, camera);
    }

    // Animation clock — plays automatically on load; click or Space/R replays cleanly
    let startTime = performance.now();

    function replay() {
      startTime = performance.now();
    }

    reelEl.addEventListener('click', replay);
    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space' || e.key === 'r' || e.key === 'R') {
        e.preventDefault();
        replay();
      }
    });

    // Programmatic scrub hook for exact frame capture / video export if desired
    window.__REEL__ = {
      setTime: (sec) => {
        startTime = performance.now() - sec * 1000;
        applyTimeline(sec);
      },
      replay,
    };

    function loop(now) {
      requestAnimationFrame(loop);
      const elapsed = Math.min(6.0, (now - startTime) / 1000);
      applyTimeline(elapsed);
    }

    applyTimeline(0);
    requestAnimationFrame(loop);
  </script>
</body>
</html>
"""


def main():
    root = Path("/home/stack/repos/temp/fingerprint-qr")
    ref_im = Image.open(root / "reference-poster.png").convert("RGB")
    ref_arr = np.array(ref_im)

    # Exact bounding boxes measured from reference-poster.png (1080x1440)
    mit_uri, mw, mh = extract_transparent_crop(ref_arr, (22, 22, 286, 116), pure_white=True)
    aha_uri, aw, ah = extract_transparent_crop(ref_arr, (932, 22, 1056, 116), pure_white=True)
    title_uri, tw, th = extract_transparent_crop(ref_arr, (170, 1058, 908, 1148), pure_white=False)
    sub1_uri, s1w, s1h = extract_transparent_crop(ref_arr, (170, 1155, 908, 1203), pure_white=False)
    sub2_uri, s2w, s2h = extract_transparent_crop(ref_arr, (170, 1210, 908, 1262), pure_white=False)
    spon_uri, spw, sph = extract_transparent_crop(ref_arr, (170, 1304, 908, 1384), pure_white=False)

    print(
        f"Extracted brand overlays: MIT={mw}x{mh}, AHA={aw}x{ah}, "
        f"TITLE={tw}x{th}, SUB1={s1w}x{s1h}, SUB2={s2w}x{s2h}, SPONSOR={spw}x{sph}"
    )

    data = extract_alpine_voxels(root / "thumbprint_qr_poster.png")
    html = (
        HTML_TEMPLATE
        .replace("__DATA_JSON__", json.dumps(data, separators=(",", ":")))
        .replace("__IMG_MIT__", mit_uri)
        .replace("__IMG_AHA__", aha_uri)
        .replace("__IMG_TITLE__", title_uri)
        .replace("__IMG_SUB1__", sub1_uri)
        .replace("__IMG_SUB2__", sub2_uri)
        .replace("__IMG_SPONSOR__", spon_uri)
    )

    out_path = root / "poster_reel_9x16.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Wrote {out_path} ({len(html) / 1024:.1f} KB, {len(data['voxels'])} voxels)")


if __name__ == "__main__":
    main()
