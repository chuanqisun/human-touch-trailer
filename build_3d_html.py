"""
Generate the self-contained Three.js 3D interactive anamorphic sculpture
(`thumbprint_qr_3d.html`) directly from the verified `thumbprint_qr_poster.png`
matrix and its matched curved J-loop topographic elevation field.
"""

from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image


def dist_to_segment(x, y, x0, y0, x1, y1):
    vx, vy = x1 - x0, y1 - y0
    l2 = vx * vx + vy * vy + 1e-12
    t = np.clip(((x - x0) * vx + (y - y0) * vy) / l2, 0.0, 1.0)
    return np.hypot(x - (x0 + t * vx), y - (y0 + t * vy))


def extract_voxels_and_heightfield(png_path: Path):
    im = Image.open(png_path).convert("RGB")
    w, h = im.size
    scale = 18
    rows, cols = h // scale, w // scale
    mat = np.zeros((rows, cols), dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            if im.getpixel((c * scale + scale // 2, r * scale + scale // 2))[0] > 140:
                mat[r, c] = 1

    # Active bounding box with 2-module margin
    ys = np.where(mat.any(axis=1))[0]
    xs = np.where(mat.any(axis=0))[0]
    r_min, r_max = max(0, int(ys[0]) - 2), min(rows, int(ys[-1]) + 3)
    c_min, c_max = max(0, int(xs[0]) - 2), min(cols, int(xs[-1]) + 3)

    sub = mat[r_min:r_max, c_min:c_max]
    sh, sw = sub.shape

    # Exact QR finder locations inside full canvas (from generate_final.py: qr_r=36, qr_c=20, n9=53)
    qr_r, qr_c, n9 = 36 - r_min, 20 - c_min, 53
    finder_boxes = [
        (qr_r, qr_c),
        (qr_r, qr_c + n9 - 7),
        (qr_r + n9 - 7, qr_c),
    ]

    # Compute smooth topographic mountain heightfield directly aligned with the
    # thumbprint's curved J-loop contour topology!
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float64)
    oy = yy + r_min - 7.0
    ox = xx + c_min - 7.0
    ph, pw = 112.0, 80.0

    # Oval radial coordinate (0 at center, 1 at oval rim)
    nx = (ox - (pw - 1) * 0.50) / (pw * 0.484)
    ny = (oy - (ph - 1) * 0.50) / (ph * 0.490)
    taper = 1.0 - 0.070 * np.clip(-ny, 0.0, 1.0) - 0.030 * np.clip(ny - 0.40, 0.0, 1.0)
    r_oval = (np.abs(nx / taper) ** 2.08 + np.abs(ny) ** 2.08) ** (1.0 / 2.08)

    # Exact curved J-loop spine distance (every thumbprint ridge follows a mountain contour!)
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
        x0, y0 = px_pts[i] * 1.10, py_pts[i] * 0.92
        x1, y1 = px_pts[i + 1] * 1.10, py_pts[i + 1] * 0.92
        d = np.minimum(d, dist_to_segment(wx, wy, x0, y0, x1, y1))

    d_max = float(np.percentile(d[r_oval <= 1.02], 99))
    u = np.clip(d / d_max, 0.0, 1.0)

    # Dramatic alpine ridge profile peaking along the curved central J-loop spine
    summit_bias = 1.0 + 0.15 * np.exp(-((uy + 12.0) / 28.0) ** 2) * np.exp(-((ux - 2.0) / 22.0) ** 2)
    ang = np.arctan2(uy, ux)
    spurs = (
        0.045 * np.sin(3.0 * ang + 0.6) * (u * (1.0 - u) * 4.0)
        + 0.025 * np.cos(5.0 * ang - 0.4) * (u * (1.0 - u) * 4.0)
    )
    oval_env = np.clip(1.0 - np.clip((r_oval - 0.80) / 0.28, 0.0, 1.0) ** 2, 0.0, 1.0)
    base_profile = ((1.0 - u ** 1.18) ** 1.45) * summit_bias + spurs
    height_norm = np.clip(base_profile * (0.20 + 0.80 * oval_env), 0.03, 1.0)

    # Smooth volumetric mountain core mesh heightfield
    terrain_h = np.clip(
        base_profile * np.clip(1.0 - np.clip((r_oval - 0.72) / 0.32, 0.0, 1.0) ** 1.8, 0.0, 1.0),
        0.0,
        1.0,
    )
    terrain_h = cv2.GaussianBlur(terrain_h.astype(np.float32), (5, 5), 1.2)

    # Level each of the 3 finder patterns cleanly to its local shoulder plateau
    is_finder = np.zeros((sh, sw), dtype=np.uint8)
    for fr, fc in finder_boxes:
        is_finder[fr:fr+7, fc:fc+7] = 1
        avg_h = float(np.mean(height_norm[fr:fr+7, fc:fc+7]))
        height_norm[fr:fr+7, fc:fc+7] = avg_h

    # Pack voxels as flat compact list: [c, r, h_int(0..1000), d_int(0..1000), is_finder]
    voxels = []
    for r in range(sh):
        for c in range(sw):
            if sub[r, c] == 1:
                voxels.append([
                    int(c),
                    int(r),
                    int(round(float(height_norm[r, c]) * 1000)),
                    int(round(float(u[r, c]) * 1000)),
                    int(is_finder[r, c]),
                ])

    th_h, th_w = 56, 42
    t_small = cv2.resize(terrain_h, (th_w, th_h), interpolation=cv2.INTER_AREA)
    o_small = cv2.resize(r_oval.astype(np.float32), (th_w, th_h), interpolation=cv2.INTER_AREA)
    terrain_packed = [int(round(float(v) * 1000)) for v in t_small.flatten()]
    oval_packed = [int(round(float(np.clip(v, 0.0, 2.0)) * 500)) for v in o_small.flatten()]

    return {
        "rows": sh,
        "cols": sw,
        "voxels": voxels,
        "terrainRows": th_h,
        "terrainCols": th_w,
        "terrainH": terrain_packed,
        "terrainOval": oval_packed,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Human Touch — 3D Topographic QR Sculpture</title>
  <style>
    :root {
      --bg: #1A6DFF;
      --panel-bg: rgba(10, 24, 64, 0.56);
      --panel-border: rgba(255, 255, 255, 0.18);
      --text: #FFFFFF;
      --muted: rgba(255, 255, 255, 0.72);
      --accent: #FFFFFF;
      --accent-ink: #0E3EA8;
    }

    body.theme-white {
      --bg: #FFFFFF;
      --panel-bg: rgba(242, 246, 255, 0.84);
      --panel-border: rgba(26, 109, 255, 0.22);
      --text: #0C2560;
      --muted: rgba(12, 37, 96, 0.68);
      --accent: #1A6DFF;
      --accent-ink: #FFFFFF;
    }

    body.theme-night {
      --bg: #070C1A;
      --panel-bg: rgba(12, 20, 42, 0.74);
      --panel-border: rgba(120, 178, 255, 0.22);
      --text: #EEF4FF;
      --muted: rgba(190, 214, 255, 0.68);
      --accent: #68A8FF;
      --accent-ink: #050B18;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    html, body {
      width: 100%;
      height: 100%;
      overflow: hidden;
      background: var(--bg);
      color: var(--text);
      font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      -webkit-font-smoothing: antialiased;
      user-select: none;
      transition: background 0.45s ease;
    }

    #canvas-wrap {
      position: fixed;
      inset: 0;
    }

    canvas { display: block; width: 100%; height: 100%; }

    /* Minimal gallery header */
    .hud-top {
      position: fixed;
      top: 22px;
      left: 26px;
      right: 26px;
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      pointer-events: none;
      z-index: 10;
      transition: opacity 0.35s ease;
    }

    .brand { pointer-events: auto; }

    .brand h1 {
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 0.2em;
      text-transform: uppercase;
      line-height: 1.2;
    }

    .brand p {
      margin-top: 4px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 11px;
      color: var(--muted);
      letter-spacing: 0.04em;
    }

    /* Live optical alignment telemetry pill */
    .telemetry {
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 8px 14px;
      border-radius: 999px;
      background: var(--panel-bg);
      border: 1px solid var(--panel-border);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 11px;
      letter-spacing: 0.06em;
      pointer-events: auto;
      transition: all 0.3s ease;
    }

    .telemetry .dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: rgba(255, 255, 255, 0.45);
      transition: all 0.3s ease;
    }

    body.theme-white .telemetry .dot { background: rgba(26, 109, 255, 0.35); }

    .telemetry.scan-ready {
      border-color: var(--accent);
      box-shadow: 0 0 24px rgba(255, 255, 255, 0.24);
    }

    .telemetry.scan-ready .dot {
      background: #4DFF9B;
      box-shadow: 0 0 10px #4DFF9B;
    }

    /* Subtle floating control dock */
    .dock {
      position: fixed;
      bottom: 22px;
      left: 50%;
      transform: translateX(-50%);
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      align-items: center;
      gap: 8px;
      padding: 8px 12px;
      max-width: calc(100vw - 28px);
      border-radius: 18px;
      background: var(--panel-bg);
      border: 1px solid var(--panel-border);
      backdrop-filter: blur(16px);
      -webkit-backdrop-filter: blur(16px);
      z-index: 10;
      transition: opacity 0.35s ease, transform 0.35s ease;
    }

    .dock.hidden-for-scan { opacity: 0.16; }
    .dock.hidden-for-scan:hover { opacity: 1; }

    .group {
      display: flex;
      align-items: center;
      gap: 4px;
      padding: 0 4px;
    }

    .divider {
      width: 1px;
      height: 20px;
      background: var(--panel-border);
      margin: 0 2px;
    }

    button {
      appearance: none;
      border: 1px solid transparent;
      background: transparent;
      color: var(--text);
      font-family: inherit;
      font-size: 11.5px;
      font-weight: 550;
      letter-spacing: 0.02em;
      padding: 6px 11px;
      border-radius: 10px;
      cursor: pointer;
      transition: background 0.2s ease, color 0.2s ease, border-color 0.2s ease;
      white-space: nowrap;
    }

    button:hover { background: rgba(255, 255, 255, 0.12); }
    body.theme-white button:hover { background: rgba(26, 109, 255, 0.1); }

    button.active {
      background: var(--accent);
      color: var(--accent-ink);
      font-weight: 650;
    }

    .slider-wrap {
      display: flex;
      align-items: center;
      gap: 7px;
      padding: 0 6px;
      font-size: 11px;
      color: var(--muted);
    }

    input[type="range"] {
      width: 78px;
      accent-color: var(--accent);
      cursor: pointer;
    }

    .hint {
      position: fixed;
      bottom: 80px;
      left: 50%;
      transform: translateX(-50%);
      font-size: 11px;
      letter-spacing: 0.04em;
      color: var(--muted);
      pointer-events: none;
      opacity: 0.88;
      transition: opacity 0.6s ease;
      text-align: center;
    }

    .hint.fade { opacity: 0; }

    @media (max-width: 760px) {
      .hud-top { top: 14px; left: 14px; right: 14px; }
      .dock { bottom: 12px; padding: 6px 8px; border-radius: 14px; }
      .divider { display: none; }
      .hint { display: none; }
    }
  </style>

  <script type="importmap">
    {
      "imports": {
        "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
        "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/controls/"
      }
    }
  </script>
</head>
<body>
  <div id="canvas-wrap"></div>

  <div class="hud-top">
    <div class="brand">
      <h1>Human Touch</h1>
      <p>humantouch.media.mit.edu · V9 QArt Contour Relief</p>
    </div>
    <div id="telemetry" class="telemetry">
      <span class="dot"></span>
      <span id="telemetry-text">ELEV 35° · VOLUMETRIC</span>
    </div>
  </div>

  <div id="hint" class="hint">Drag to orbit · Tilt straight overhead (or press Space) to collapse the mountain into a scannable QR code</div>

  <div id="dock" class="dock">
    <div class="group" title="Camera view">
      <button id="btn-mountain" class="active">Mountain</button>
      <button id="btn-topdown">Top-Down QR</button>
      <button id="btn-tour">Auto Tour</button>
    </div>
    <div class="divider"></div>
    <div class="group" title="3D sculptural form">
      <button id="btn-monolith" class="active">Monolith</button>
      <button id="btn-floating">Floating Contours</button>
      <button id="btn-terraced">Terraced</button>
    </div>
    <div class="divider"></div>
    <div class="group">
      <div class="slider-wrap">
        <span>Peak</span>
        <input id="peak-slider" type="range" min="0" max="160" value="100" />
      </div>
      <button id="btn-breathe" class="active">Breathe</button>
    </div>
    <div class="divider"></div>
    <div class="group" title="Color theme">
      <button id="btn-theme-cobalt" class="active">Cobalt</button>
      <button id="btn-theme-white">Paper</button>
      <button id="btn-theme-night">Obsidian</button>
    </div>
  </div>

  <script type="module">
    import * as THREE from 'three';
    import { OrbitControls } from 'three/addons/OrbitControls.js';

    // Embedded verified organic thumbprint QR matrix + topographic mountain field
    const DATA = __DATA_JSON__;

    const { rows, cols, voxels, terrainRows, terrainCols, terrainH, terrainOval } = DATA;
    const COUNT = voxels.length;

    // -------------------------------------------------------------------------
    // Color Themes (Cobalt matches example.png #1A6DFF; Paper is blue-on-white)
    // -------------------------------------------------------------------------
    const THEMES = {
      cobalt: {
        cls: '',
        bg: new THREE.Color('#1A6DFF'),
        topScan: new THREE.Color('#FFFFFF'),
        top3D: new THREE.Color('#F7FAFF'),
        sideLow: new THREE.Color('#09329E'),
        sideMid: new THREE.Color('#3C8BFF'),
        sideHigh: new THREE.Color('#CFE4FF'),
        terrainLow: new THREE.Color('#1254D8'),
        terrainHigh: new THREE.Color('#09369F'),
        terrainRim: new THREE.Color('#70B5FF'),
        ringColor: new THREE.Color('#FFFFFF'),
        ringAlpha: 0.14,
      },
      white: {
        cls: 'theme-white',
        bg: new THREE.Color('#FFFFFF'),
        topScan: new THREE.Color('#1A6DFF'),
        top3D: new THREE.Color('#1862F2'),
        sideLow: new THREE.Color('#AACBFF'),
        sideMid: new THREE.Color('#478BFF'),
        sideHigh: new THREE.Color('#0D3FB8'),
        terrainLow: new THREE.Color('#ECF3FF'),
        terrainHigh: new THREE.Color('#C5DCFF'),
        terrainRim: new THREE.Color('#1A6DFF'),
        ringColor: new THREE.Color('#1A6DFF'),
        ringAlpha: 0.13,
      },
      night: {
        cls: 'theme-night',
        bg: new THREE.Color('#070C1A'),
        topScan: new THREE.Color('#FFFFFF'),
        top3D: new THREE.Color('#EEF5FF'),
        sideLow: new THREE.Color('#0B1B42'),
        sideMid: new THREE.Color('#1A6DFF'),
        sideHigh: new THREE.Color('#8AC3FF'),
        terrainLow: new THREE.Color('#0A1329'),
        terrainHigh: new THREE.Color('#132E6B'),
        terrainRim: new THREE.Color('#3A86FF'),
        ringColor: new THREE.Color('#4E93FF'),
        ringAlpha: 0.16,
      },
    };

    let theme = THEMES.cobalt;

    // -------------------------------------------------------------------------
    // Renderer, Scene, Camera, OrbitControls
    // -------------------------------------------------------------------------
    const wrap = document.getElementById('canvas-wrap');
    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true,
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    wrap.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = theme.bg.clone();

    const BASE_FOV = 36.0;
    const SCAN_FOV = 2.2; // Near-orthographic at top-down -> <0.3% parallax!

    function computeIdealBaseDist() {
      const aspect = window.innerWidth / Math.max(1, window.innerHeight);
      // Generous gallery framing: 107-tall oval fills ~72% of viewport height (and fits portrait too)
      const neededHalfH = Math.max(74.0, 56.0 / Math.max(0.55, aspect));
      return neededHalfH / Math.tan(THREE.MathUtils.degToRad(BASE_FOV * 0.5));
    }

    let baseDist = computeIdealBaseDist();

    const camera = new THREE.PerspectiveCamera(
      BASE_FOV,
      window.innerWidth / window.innerHeight,
      1.0,
      12000
    );

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.065;
    controls.enablePan = false;
    controls.minPolarAngle = 0.0005;         // Exact zenith top-down!
    controls.maxPolarAngle = Math.PI * 0.475;
    controls.minDistance = baseDist * 0.55;
    controls.maxDistance = baseDist * 1.85;
    controls.target.set(0, 7, 0);

    function setSpherical(polar, azimuth, dist) {
      const s = new THREE.Spherical(dist, Math.max(0.0008, polar), azimuth);
      camera.position.setFromSpherical(s).add(controls.target);
      camera.lookAt(controls.target);
    }

    // Start in dramatic oblique volumetric mountain view
    setSpherical(0.96, -0.56, baseDist);
    controls.update();

    // -------------------------------------------------------------------------
    // Sculpture Root
    // -------------------------------------------------------------------------
    const root = new THREE.Group();
    scene.add(root);

    const uniforms = {
      uTime: { value: 0 },
      uPeakScale: { value: 1.0 },
      uBreathe: { value: 1.0 },
      uScanAlign: { value: 0.0 },
      uModeFloating: { value: 0.0 },
      uModeTerraced: { value: 0.0 },
      uTopScan: { value: theme.topScan.clone() },
      uTop3D: { value: theme.top3D.clone() },
      uSideLow: { value: theme.sideLow.clone() },
      uSideMid: { value: theme.sideMid.clone() },
      uSideHigh: { value: theme.sideHigh.clone() },
      uLightDir: { value: new THREE.Vector3(0.55, 0.85, 0.45).normalize() },
      uRimDir: { value: new THREE.Vector3(-0.70, 0.45, -0.60).normalize() },
    };

    // -------------------------------------------------------------------------
    // 1. Instanced 3D QR Contour Voxels (3,147 blocks, single draw call)
    // -------------------------------------------------------------------------
    const boxGeo = new THREE.BoxGeometry(1.002, 1.0, 1.002);
    boxGeo.translate(0, 0.5, 0);

    const aGridPos = new Float32Array(COUNT * 2);
    const aElev = new Float32Array(COUNT);
    const aDist = new Float32Array(COUNT);
    const aFinder = new Float32Array(COUNT);

    const cx = (cols - 1) * 0.5;
    const cz = (rows - 1) * 0.5;

    for (let i = 0; i < COUNT; i++) {
      const [c, r, hInt, dInt, isF] = voxels[i];
      aGridPos[i * 2] = c - cx;
      aGridPos[i * 2 + 1] = r - cz;
      aElev[i] = hInt / 1000.0;
      aDist[i] = dInt / 1000.0;
      aFinder[i] = isF;
    }

    boxGeo.setAttribute('aGridPos', new THREE.InstancedBufferAttribute(aGridPos, 2));
    boxGeo.setAttribute('aElev', new THREE.InstancedBufferAttribute(aElev, 1));
    boxGeo.setAttribute('aDist', new THREE.InstancedBufferAttribute(aDist, 1));
    boxGeo.setAttribute('aFinder', new THREE.InstancedBufferAttribute(aFinder, 1));

    const voxelMat = new THREE.ShaderMaterial({
      uniforms,
      vertexShader: /* glsl */`
        attribute vec2 aGridPos;
        attribute float aElev;
        attribute float aDist;
        attribute float aFinder;

        uniform float uTime;
        uniform float uPeakScale;
        uniform float uBreathe;
        uniform float uScanAlign;
        uniform float uModeFloating;
        uniform float uModeTerraced;

        varying vec3 vNormal;
        varying float vElevNorm;
        varying float vWorldY;
        varying float vLocalY;

        void main() {
          float maxPeak = 32.0 * uPeakScale;

          // 9 discrete quantized topographic contour terraces in Terraced mode
          float stepped = floor(aElev * 9.0 + 0.5) / 9.0;
          float hNorm = mix(aElev, max(0.05, stepped), uModeTerraced);

          // Pure vertical Y-axis breathing wave along contour rings (XZ invariant for QR!)
          float wave = sin(aDist * 14.0 - uTime * 1.45) * 0.085 * uBreathe * (1.0 - aFinder * 0.75);
          wave *= (1.0 - uScanAlign * 0.70);

          float topY = max(0.55, (hNorm * maxPeak) * (1.0 + wave));

          // Monolith: solid column y=0..topY; Floating Contours: suspended ribbon slab at altitude topY
          float slabThick = mix(1.05, 0.75, aFinder);
          float bottomY = mix(0.0, max(0.0, topY - slabThick), uModeFloating);
          float colHeight = max(0.35, topY - bottomY);

          // Subtle crisp voxel bevel in 3D view that seals completely at zenith scan view
          float xyScale = mix(0.986, 1.004, uScanAlign);

          vec3 pos = vec3(
            aGridPos.x + position.x * xyScale,
            bottomY + position.y * colHeight,
            aGridPos.y + position.z * xyScale
          );

          vNormal = normalize(normal);
          vElevNorm = clamp(topY / max(1.0, maxPeak), 0.0, 1.15);
          vWorldY = pos.y;
          vLocalY = position.y;

          gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
        }
      `,
      fragmentShader: /* glsl */`
        uniform float uScanAlign;
        uniform float uModeFloating;
        uniform vec3 uTopScan;
        uniform vec3 uTop3D;
        uniform vec3 uSideLow;
        uniform vec3 uSideMid;
        uniform vec3 uSideHigh;
        uniform vec3 uLightDir;
        uniform vec3 uRimDir;

        varying vec3 vNormal;
        varying float vElevNorm;
        varying float vWorldY;
        varying float vLocalY;

        void main() {
          float isTop = step(0.5, vNormal.y);

          // Luminous crisp contour tops; pure flat QR color at zenith
          vec3 topLit = mix(uTop3D * 0.94, uTop3D, smoothstep(0.0, 0.85, vElevNorm));
          vec3 topCol = mix(topLit, uTopScan, uScanAlign);

          // Sculptural directional + elevation-gradient cliff shading
          float ndl = max(dot(vNormal, uLightDir), 0.0);
          float rim = max(dot(vNormal, uRimDir), 0.0);

          float altT = clamp(vWorldY / 30.0, 0.0, 1.0);
          vec3 gradCol = mix(uSideLow, uSideMid, smoothstep(0.0, 0.55, altT));
          gradCol = mix(gradCol, uSideHigh, smoothstep(0.45, 1.0, altT));

          float ao = mix(0.58, 1.0, smoothstep(0.0, 0.45, vLocalY));
          float light = (0.58 + 0.48 * ndl + 0.16 * rim) * mix(ao, 1.0, uModeFloating);

          // Fine geological contour striations etched into cliff walls
          float strata = smoothstep(0.90, 0.98, abs(sin(vWorldY * 1.15)));
          vec3 sideCol = gradCol * light + uTopScan * (strata * 0.12 * (1.0 - uScanAlign));
          sideCol = mix(sideCol, uTopScan, uScanAlign * 0.94);

          gl_FragColor = vec4(mix(sideCol, topCol, isTop), 1.0);
        }
      `,
    });

    const voxelMesh = new THREE.InstancedMesh(boxGeo, voxelMat, COUNT);
    const identity = new THREE.Matrix4();
    for (let i = 0; i < COUNT; i++) voxelMesh.setMatrixAt(i, identity);
    voxelMesh.instanceMatrix.needsUpdate = true;
    voxelMesh.frustumCulled = false;
    root.add(voxelMesh);

    // -------------------------------------------------------------------------
    // 2. Smooth Volumetric Mountain Core Mesh (precomputed smooth vertex normals!)
    //    Sits subtly recessed below the white QR contour ridges, melts away at zenith.
    // -------------------------------------------------------------------------
    const tGeo = new THREE.PlaneGeometry(cols, rows, terrainCols - 1, terrainRows - 1);
    tGeo.rotateX(-Math.PI / 2);
    const tPos = tGeo.attributes.position;
    const tOvalAttr = new Float32Array(tPos.count);
    const tElevAttr = new Float32Array(tPos.count);

    for (let i = 0; i < tPos.count; i++) {
      const hVal = terrainH[i] / 1000.0;
      const oVal = terrainOval[i] / 500.0;
      tElevAttr[i] = hVal;
      tOvalAttr[i] = oVal;
      // Set reference peak height so computeVertexNormals() builds velvet-smooth slopes!
      tPos.setY(i, Math.max(0.0, hVal * 30.0));
    }
    tGeo.computeVertexNormals();
    // Reset base Y to 0 (vertex shader scales dynamically with uPeakScale & uTime)
    for (let i = 0; i < tPos.count; i++) tPos.setY(i, 0.0);
    tPos.needsUpdate = true;

    tGeo.setAttribute('aElev', new THREE.BufferAttribute(tElevAttr, 1));
    tGeo.setAttribute('aOval', new THREE.BufferAttribute(tOvalAttr, 1));

    const terrainUniforms = {
      uPeakScale: uniforms.uPeakScale,
      uScanAlign: uniforms.uScanAlign,
      uModeFloating: uniforms.uModeFloating,
      uTime: uniforms.uTime,
      uBreathe: uniforms.uBreathe,
      uLow: { value: theme.terrainLow.clone() },
      uHigh: { value: theme.terrainHigh.clone() },
      uRim: { value: theme.terrainRim.clone() },
      uLightDir: uniforms.uLightDir,
    };

    const terrainMat = new THREE.ShaderMaterial({
      uniforms: terrainUniforms,
      transparent: true,
      depthWrite: true,
      vertexShader: /* glsl */`
        attribute float aElev;
        attribute float aOval;

        uniform float uPeakScale;
        uniform float uTime;
        uniform float uBreathe;
        uniform float uScanAlign;

        varying float vElev;
        varying float vOval;
        varying vec3 vNormalW;
        varying vec3 vWorldPos;

        void main() {
          float maxPeak = 32.0 * uPeakScale;
          float wave = sin(aOval * 10.0 - uTime * 1.45) * 0.055 * uBreathe * (1.0 - uScanAlign);
          float y = max(0.0, aElev * maxPeak * 0.93 * (1.0 + wave) - 0.55);
          vec3 p = vec3(position.x, y, position.z);
          vElev = aElev;
          vOval = aOval;
          // Scale reference normal gently with uPeakScale
          vec3 scaledN = normalize(vec3(normal.x * max(0.05, uPeakScale), normal.y, normal.z * max(0.05, uPeakScale)));
          vNormalW = normalize(mat3(modelMatrix) * scaledN);
          vec4 wp = modelMatrix * vec4(p, 1.0);
          vWorldPos = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */`
        uniform float uScanAlign;
        uniform float uModeFloating;
        uniform vec3 uLow;
        uniform vec3 uHigh;
        uniform vec3 uRim;
        uniform vec3 uLightDir;

        varying float vElev;
        varying float vOval;
        varying vec3 vNormalW;
        varying vec3 vWorldPos;

        void main() {
          vec3 n = normalize(vNormalW);
          float ndl = max(dot(n, uLightDir), 0.0);
          vec3 viewDir = normalize(cameraPosition - vWorldPos);
          float fresnel = pow(1.0 - max(dot(n, viewDir), 0.0), 2.3);

          vec3 col = mix(uLow, uHigh, smoothstep(0.0, 0.9, vElev));
          col = col * (0.68 + 0.45 * ndl) + uRim * (fresnel * 0.36);

          float contour = smoothstep(0.92, 0.99, abs(sin(vWorldPos.y * 1.15)));
          col += uRim * (contour * 0.16);

          float edgeMask = 1.0 - smoothstep(0.86, 1.04, vOval);
          float vis = (1.0 - smoothstep(0.0, 0.72, uScanAlign)) * mix(0.88, 0.20, uModeFloating);
          float alpha = edgeMask * vis;
          if (alpha < 0.01) discard;
          gl_FragColor = vec4(col, alpha);
        }
      `,
    });

    const terrainMesh = new THREE.Mesh(tGeo, terrainMat);
    root.add(terrainMesh);

    // -------------------------------------------------------------------------
    // 3. Delicate Vertical Guide Threads (visible only in Floating Contours mode!)
    // -------------------------------------------------------------------------
    const pinPositions = [];
    const pinTops = [];
    for (let i = 0; i < COUNT; i += 9) {
      const [c, r, hInt, , isF] = voxels[i];
      if (isF === 1 || hInt < 180) continue;
      const x = c - cx;
      const z = r - cz;
      const hNorm = hInt / 1000.0;
      pinPositions.push(x, 0, z, x, 1, z);
      pinTops.push(0, hNorm);
    }
    const pinGeo = new THREE.BufferGeometry();
    pinGeo.setAttribute('position', new THREE.Float32BufferAttribute(pinPositions, 3));
    pinGeo.setAttribute('aTopH', new THREE.Float32BufferAttribute(pinTops, 1));
    const pinMat = new THREE.ShaderMaterial({
      uniforms: {
        uPeakScale: uniforms.uPeakScale,
        uModeFloating: uniforms.uModeFloating,
        uScanAlign: uniforms.uScanAlign,
        uColor: { value: theme.ringColor.clone() },
      },
      transparent: true,
      depthWrite: false,
      vertexShader: /* glsl */`
        attribute float aTopH;
        uniform float uPeakScale;
        varying float vEnd;
        void main() {
          vEnd = position.y;
          vec3 p = vec3(position.x, position.y * aTopH * 32.0 * uPeakScale, position.z);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
        }
      `,
      fragmentShader: /* glsl */`
        uniform float uModeFloating;
        uniform float uScanAlign;
        uniform vec3 uColor;
        varying float vEnd;
        void main() {
          float alpha = uModeFloating * (1.0 - smoothstep(0.0, 0.6, uScanAlign)) * mix(0.04, 0.24, vEnd);
          if (alpha < 0.005) discard;
          gl_FragColor = vec4(uColor, alpha);
        }
      `,
    });
    root.add(new THREE.LineSegments(pinGeo, pinMat));

    // -------------------------------------------------------------------------
    // 4. Subtle Outer Topographic Floor Rings (fade to 0 in Top-Down Scan view)
    // -------------------------------------------------------------------------
    const ringGroup = new THREE.Group();
    const ringMats = [];
    for (let k = 0; k < 4; k++) {
      const rx = cols * (0.60 + k * 0.14);
      const rz = rows * (0.56 + k * 0.12);
      const pts = [];
      for (let s = 0; s <= 128; s++) {
        const a = (s / 128) * Math.PI * 2;
        pts.push(new THREE.Vector3(Math.cos(a) * rx, -0.05, Math.sin(a) * rz));
      }
      const g = new THREE.BufferGeometry().setFromPoints(pts);
      const m = new THREE.LineBasicMaterial({
        color: theme.ringColor.clone(),
        transparent: true,
        opacity: theme.ringAlpha * (1 - k * 0.22),
      });
      ringMats.push({ mat: m, factor: 1 - k * 0.22 });
      ringGroup.add(new THREE.Line(g, m));
    }
    root.add(ringGroup);

    // -------------------------------------------------------------------------
    // Camera Choreography & Bulletproof Dolly-Zoom (Orthographic at Zenith!)
    // -------------------------------------------------------------------------
    let mode = 'monolith';
    let breatheOn = true;
    let tourOn = false;
    let idleDrift = true;
    let tourTime = 0;
    let targetPeak = 1.0;
    let glide = null;

    const currentSph = new THREE.Spherical();
    const tmpVec = new THREE.Vector3();

    function getCurrentSpherical() {
      tmpVec.copy(camera.position).sub(controls.target);
      currentSph.setFromVector3(tmpVec);
      return currentSph;
    }

    function applyDollyZoom(scanAlign) {
      const newFov = THREE.MathUtils.lerp(BASE_FOV, SCAN_FOV, Math.pow(scanAlign, 1.35));
      const s = getCurrentSpherical();
      // Preserve exact apparent visual scale while changing FOV (dolly-zoom invariant!)
      const curHalfH = s.radius * Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5));
      const clampedHalfH = THREE.MathUtils.clamp(curHalfH, 42.0, 155.0);
      const tanNew = Math.tan(THREE.MathUtils.degToRad(newFov * 0.5));
      const newDist = clampedHalfH / tanNew;

      if (Math.abs(camera.fov - newFov) > 0.0005 || Math.abs(s.radius - newDist) > 0.05) {
        camera.fov = newFov;
        camera.near = Math.max(0.5, newDist * 0.15);
        camera.far = newDist * 4.0 + 600;
        camera.updateProjectionMatrix();

        const ratio = Math.tan(THREE.MathUtils.degToRad(BASE_FOV * 0.5)) / tanNew;
        controls.minDistance = baseDist * 0.55 * ratio;
        controls.maxDistance = baseDist * 1.85 * ratio;

        s.radius = newDist;
        camera.position.setFromSpherical(s).add(controls.target);
      }
    }

    function startGlide(endPolar, endAzimuth, dur = 1.35) {
      tourOn = false;
      idleDrift = false;
      updateTourButton();
      const s = getCurrentSpherical();
      let da = endAzimuth - s.theta;
      while (da > Math.PI) da -= Math.PI * 2;
      while (da < -Math.PI) da += Math.PI * 2;
      glide = {
        startP: s.phi,
        endP: Math.max(0.0008, endPolar),
        startA: s.theta,
        endA: s.theta + da,
        startT: performance.now(),
        dur: dur * 1000,
      };
    }

    controls.addEventListener('start', () => {
      tourOn = false;
      idleDrift = false;
      glide = null;
      updateTourButton();
      document.getElementById('hint').classList.add('fade');
    });

    // -------------------------------------------------------------------------
    // UI Wiring
    // -------------------------------------------------------------------------
    const telemetryEl = document.getElementById('telemetry');
    const telemetryTxt = document.getElementById('telemetry-text');
    const dockEl = document.getElementById('dock');

    const btnMountain = document.getElementById('btn-mountain');
    const btnTopDown = document.getElementById('btn-topdown');
    const btnTour = document.getElementById('btn-tour');
    const btnMonolith = document.getElementById('btn-monolith');
    const btnFloating = document.getElementById('btn-floating');
    const btnTerraced = document.getElementById('btn-terraced');
    const btnBreathe = document.getElementById('btn-breathe');
    const peakSlider = document.getElementById('peak-slider');

    function setActiveViewBtn(active) {
      [btnMountain, btnTopDown, btnTour].forEach((b) => b.classList.remove('active'));
      if (active) active.classList.add('active');
    }

    function updateTourButton() {
      btnTour.classList.toggle('active', tourOn);
    }

    btnMountain.addEventListener('click', () => {
      setActiveViewBtn(btnMountain);
      startGlide(0.96, -0.56, 1.35);
    });

    btnTopDown.addEventListener('click', () => {
      setActiveViewBtn(btnTopDown);
      startGlide(0.0008, 0.0, 1.45);
    });

    btnTour.addEventListener('click', () => {
      tourOn = !tourOn;
      idleDrift = false;
      glide = null;
      setActiveViewBtn(tourOn ? btnTour : null);
      if (tourOn) {
        tourTime = 0;
        document.getElementById('hint').classList.add('fade');
      }
    });

    function setSculptMode(m, btn) {
      mode = m;
      [btnMonolith, btnFloating, btnTerraced].forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
    }
    btnMonolith.addEventListener('click', () => setSculptMode('monolith', btnMonolith));
    btnFloating.addEventListener('click', () => setSculptMode('floating', btnFloating));
    btnTerraced.addEventListener('click', () => setSculptMode('terraced', btnTerraced));

    peakSlider.addEventListener('input', (e) => {
      targetPeak = Number(e.target.value) / 100.0;
    });

    btnBreathe.addEventListener('click', () => {
      breatheOn = !breatheOn;
      btnBreathe.classList.toggle('active', breatheOn);
    });

    function applyTheme(key, btn) {
      theme = THEMES[key];
      document.body.className = theme.cls;
      [
        document.getElementById('btn-theme-cobalt'),
        document.getElementById('btn-theme-white'),
        document.getElementById('btn-theme-night'),
      ].forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
    }

    document.getElementById('btn-theme-cobalt').addEventListener('click', (e) => applyTheme('cobalt', e.currentTarget));
    document.getElementById('btn-theme-white').addEventListener('click', (e) => applyTheme('white', e.currentTarget));
    document.getElementById('btn-theme-night').addEventListener('click', (e) => applyTheme('night', e.currentTarget));

    function smoothstep(edge0, edge1, x) {
      const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
      return t * t * (3 - 2 * t);
    }

    // -------------------------------------------------------------------------
    // Main Render Loop
    // -------------------------------------------------------------------------
    let lastNow = performance.now();

    function animate(now) {
      requestAnimationFrame(animate);
      const dt = Math.min(0.05, (now - lastNow) / 1000);
      lastNow = now;

      uniforms.uTime.value += dt;

      const lerpK = 1 - Math.exp(-dt * 6.5);
      uniforms.uPeakScale.value = THREE.MathUtils.lerp(uniforms.uPeakScale.value, targetPeak, lerpK);
      uniforms.uBreathe.value = THREE.MathUtils.lerp(uniforms.uBreathe.value, breatheOn ? 1.0 : 0.0, lerpK);
      uniforms.uModeFloating.value = THREE.MathUtils.lerp(uniforms.uModeFloating.value, mode === 'floating' ? 1.0 : 0.0, lerpK);
      uniforms.uModeTerraced.value = THREE.MathUtils.lerp(uniforms.uModeTerraced.value, mode === 'terraced' ? 1.0 : 0.0, lerpK);

      const cLerp = 1 - Math.exp(-dt * 7.0);
      scene.background.lerp(theme.bg, cLerp);
      uniforms.uTopScan.value.lerp(theme.topScan, cLerp);
      uniforms.uTop3D.value.lerp(theme.top3D, cLerp);
      uniforms.uSideLow.value.lerp(theme.sideLow, cLerp);
      uniforms.uSideMid.value.lerp(theme.sideMid, cLerp);
      uniforms.uSideHigh.value.lerp(theme.sideHigh, cLerp);
      terrainUniforms.uLow.value.lerp(theme.terrainLow, cLerp);
      terrainUniforms.uHigh.value.lerp(theme.terrainHigh, cLerp);
      terrainUniforms.uRim.value.lerp(theme.terrainRim, cLerp);
      pinMat.uniforms.uColor.value.lerp(theme.ringColor, cLerp);

      if (glide) {
        const u = Math.min(1, (now - glide.startT) / glide.dur);
        const e = u < 0.5 ? 16 * u * u * u * u * u : 1 - Math.pow(-2 * u + 2, 5) / 2;
        const p = THREE.MathUtils.lerp(glide.startP, glide.endP, e);
        const a = THREE.MathUtils.lerp(glide.startA, glide.endA, e);
        const s = getCurrentSpherical();
        setSpherical(p, a, s.radius);
        if (u >= 1) glide = null;
      } else if (tourOn) {
        tourTime = (tourTime + dt) % 16.0;
        const s = getCurrentSpherical();
        let polar, az;
        if (tourTime < 7.5) {
          const t = tourTime / 7.5;
          polar = 0.98 + 0.14 * Math.sin(t * Math.PI * 2);
          az = -0.56 + t * 2.06;
        } else if (tourTime < 10.0) {
          const t = (tourTime - 7.5) / 2.5;
          const e = t * t * (3 - 2 * t);
          polar = THREE.MathUtils.lerp(0.98, 0.0008, e);
          az = THREE.MathUtils.lerp(1.5, 0.0, e);
        } else if (tourTime < 13.5) {
          polar = 0.0008;
          az = 0.0;
        } else {
          const t = (tourTime - 13.5) / 2.5;
          const e = t * t * (3 - 2 * t);
          polar = THREE.MathUtils.lerp(0.0008, 0.98, e);
          az = THREE.MathUtils.lerp(0.0, -0.56, e);
        }
        setSpherical(polar, az, s.radius);
      } else if (idleDrift) {
        // Gentle gallery turntable drift until user interacts
        const s = getCurrentSpherical();
        setSpherical(s.phi, s.theta + dt * 0.10, s.radius);
      }

      controls.update();

      const s = getCurrentSpherical();
      const polarDeg = THREE.MathUtils.radToDeg(s.phi);
      const elevDeg = Math.round(90 - polarDeg);
      const scanAlign = smoothstep(22.0, 2.2, polarDeg);

      uniforms.uScanAlign.value = scanAlign;
      applyDollyZoom(scanAlign);

      controls.target.y = THREE.MathUtils.lerp(7.0 * uniforms.uPeakScale.value, 0.0, scanAlign);

      for (const r of ringMats) {
        r.mat.color.lerp(theme.ringColor, cLerp);
        r.mat.opacity = theme.ringAlpha * r.factor * (1 - scanAlign);
      }

      const isScanReady = scanAlign > 0.92;
      telemetryEl.classList.toggle('scan-ready', isScanReady);
      dockEl.classList.toggle('hidden-for-scan', isScanReady);
      if (isScanReady) {
        telemetryTxt.textContent = 'ZENITH 90° · SCANNABLE QR';
      } else if (scanAlign > 0.15) {
        telemetryTxt.textContent = `ELEV ${elevDeg}° · ALIGNING…`;
      } else {
        telemetryTxt.textContent = `ELEV ${elevDeg}° · VOLUMETRIC`;
      }

      renderer.render(scene, camera);
    }

    window.addEventListener('resize', () => {
      baseDist = computeIdealBaseDist();
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    });

    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space') {
        e.preventDefault();
        if (uniforms.uScanAlign.value > 0.5) {
          btnMountain.click();
        } else {
          btnTopDown.click();
        }
      } else if (e.key === 't' || e.key === 'T') {
        btnTour.click();
      }
    });

    requestAnimationFrame(animate);
  </script>
</body>
</html>
"""


def main():
    root = Path("/home/stack/repos/temp/fingerprint-qr")
    data = extract_voxels_and_heightfield(root / "thumbprint_qr_poster.png")
    html = HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(data, separators=(",", ":")))
    out_path = root / "thumbprint_qr_3d.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Wrote {out_path} ({len(html) / 1024:.1f} KB, {len(data['voxels'])} voxels)")


if __name__ == "__main__":
    main()
