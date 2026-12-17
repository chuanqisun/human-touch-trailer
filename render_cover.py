"""
Render crisp 1080x1920 (9:16) Instagram Reel cover images showing distinct 3/4
orthographic 3D views of the Human Touch thumbprint QR sculpture with all
poster logos and typography applied in exact Instagram Reels safe zones.
"""

from __future__ import annotations

import base64
import glob
import http.server
import json
import shutil
import socketserver
import tempfile
import threading
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from build_poster_reel import extract_alpine_voxels, extract_transparent_crop

COVER_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    html, body { width: 1080px; height: 1920px; overflow: hidden; background: #1A6DFF; }
    #stage { position: relative; width: 1080px; height: 1920px; background: #1A6DFF; overflow: hidden; }
    canvas { display: block; width: 1080px; height: 1920px; }
    .poster-layer { position: absolute; inset: 0; pointer-events: none; }
    .header-band {
      position: absolute; top: 12.6%; left: 7.4%; right: 7.4%;
      display: flex; justify-content: space-between; align-items: flex-start;
    }
    .logo-mit { width: 23.5%; height: auto; display: block; }
    .logo-aha { width: 11.6%; height: auto; display: block; }
    .footer-band {
      position: absolute; top: 62.2%; left: 7.4%; right: 7.4%;
      display: flex; flex-direction: column; align-items: center;
    }
    .line-title   { width: 75%; height: auto; display: block; }
    .line-sub1    { width: 75%; height: auto; display: block; margin-top: 2.0%; }
    .line-sub2    { width: 75%; height: auto; display: block; margin-top: 1.7%; }
    .line-sponsor { width: 75%; height: auto; display: block; margin-top: 4.0%; }
  </style>
  <script type="importmap">
    { "imports": { "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js" } }
  </script>
</head>
<body>
  <div id="stage">
    <div id="canvas-wrap"></div>
    <div class="poster-layer">
      <div class="header-band">
        <img id="el-mit" class="logo-mit" src="__IMG_MIT__" />
        <img id="el-aha" class="logo-aha" src="__IMG_AHA__" />
      </div>
      <div class="footer-band">
        <img id="el-title" class="line-title" src="__IMG_TITLE__" />
        <img id="el-sub1" class="line-sub1" src="__IMG_SUB1__" />
        <img id="el-sub2" class="line-sub2" src="__IMG_SUB2__" />
        <img id="el-sponsor" class="line-sponsor" src="__IMG_SPONSOR__" />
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

    const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    renderer.setPixelRatio(1);
    renderer.setSize(1080, 1920, false);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    document.getElementById('canvas-wrap').appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x1A6DFF);

    const ASPECT = 9 / 16;
    const BASE_HALF_H = 132.0;
    const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 1, 2000);

    // -------------------------------------------------------------------------
    // Mode A: Vertical Monolith (with optional organic acoustic wave relief!)
    // -------------------------------------------------------------------------
    const boxGeo = new THREE.BoxGeometry(1.0, 1.0, 1.0);
    boxGeo.translate(0, 0.5, 0);

    const aGridPos = new Float32Array(COUNT * 2);
    const aElev = new Float32Array(COUNT);
    const aMeta = new Float32Array(COUNT * 4);
    for (let i = 0; i < COUNT; i++) {
      const [c, r, hInt, isF] = voxels[i];
      aGridPos[i * 2] = c - cx;
      aGridPos[i * 2 + 1] = r - cz;
      aElev[i] = hInt / 1000.0;
      const nx = c / Math.max(1, cols - 1);
      const nz = r / Math.max(1, rows - 1);
      const seed = Math.abs(Math.sin(c * 127.1 + r * 311.7) * 43758.5453) % 1.0;
      aMeta[i * 4 + 0] = nx;
      aMeta[i * 4 + 1] = nz;
      aMeta[i * 4 + 2] = isF;
      aMeta[i * 4 + 3] = seed;
    }
    boxGeo.setAttribute('aGridPos', new THREE.InstancedBufferAttribute(aGridPos, 2));
    boxGeo.setAttribute('aElev', new THREE.InstancedBufferAttribute(aElev, 1));
    boxGeo.setAttribute('aMeta', new THREE.InstancedBufferAttribute(aMeta, 4));

    const monoUniforms = {
      uViewDir:    { value: new THREE.Vector3(0, 0.5, 1).normalize() },
      uPeak:       { value: 41.0 },
      uWaveAmp:    { value: 0.0 },
      uStrataStep: { value: 0.0 },
      uStyle:      { value: 0.0 }, // 0=vertical monolith, 1=stepped 3-tone relief
    };

    const monoMat = new THREE.ShaderMaterial({
      uniforms: monoUniforms,
      vertexShader: /* glsl */`
        attribute vec2 aGridPos;
        attribute float aElev;
        attribute vec4 aMeta;
        uniform float uPeak;
        uniform float uWaveAmp;
        uniform float uStrataStep;
        varying vec3 vNormal;
        varying float vSideU;
        varying float vWorldY;
        varying float vColH;
        void main() {
          float nx = aMeta.x;
          float nz = aMeta.y;
          float isF = aMeta.z;
          float seed = aMeta.w;
          float e = aElev;
          if (uStrataStep > 0.5) {
            e = (floor(e * uStrataStep) + 0.5) / uStrataStep;
          }
          // Subtle acoustic harmonic ripple across ridges for wave-sculpted cover alt
          float dome = 0.25 + 0.75 * pow(max(aElev, 0.001), 0.55);
          float w1 = sin(nx * 19.0 + nz * 7.0) * 0.45 + sin(nx * 37.0 - aElev * 14.0) * 0.35 + (seed - 0.5) * 0.45;
          float h = max(0.45, e * uPeak + w1 * uWaveAmp * dome * (1.0 - isF * 0.70));
          vec3 pos = vec3(aGridPos.x + position.x * 1.001, position.y * h, aGridPos.y + position.z * 1.001);
          vNormal = normalize(normal);
          vSideU = abs(normal.x) > 0.5 ? (position.z + 0.5) : (position.x + 0.5);
          vWorldY = pos.y;
          vColH = h;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
        }
      `,
      fragmentShader: /* glsl */`
        uniform vec3 uViewDir;
        uniform float uStyle;
        varying vec3 vNormal;
        varying float vSideU;
        varying float vWorldY;
        varying float vColH;
        const vec3 COBALT      = vec3(26.0/255.0, 109.0/255.0, 1.0);
        const vec3 COBALT_MID  = vec3(17.0/255.0, 82.0/255.0,  212.0/255.0);
        const vec3 COBALT_DEEP = vec3(8.0/255.0,  43.0/255.0,  138.0/255.0);
        const vec3 WHITE       = vec3(1.0);
        void main() {
          if (vNormal.y > 0.5) {
            gl_FragColor = vec4(WHITE, 1.0);
            return;
          }
          float faceVis = abs(dot(vNormal, uViewDir));
          float roofVis = clamp(uViewDir.y, 0.0, 1.0);
          float edgeAtten = smoothstep(0.03, 0.34, faceVis);

          if (uStyle > 0.5) {
            // Bauhaus 3-tone hard-edge stepped relief (Design 03 aesthetic)
            vec3 faceCol = abs(vNormal.x) > 0.5 ? COBALT_MID : COBALT_DEEP;
            float fwY = max(fwidth(vWorldY), 0.035);
            float gndLine = (1.0 - smoothstep(fwY * 0.8, fwY * 2.1, vWorldY)) * smoothstep(0.04, 0.25, faceVis);
            gl_FragColor = vec4(mix(faceCol, WHITE, gndLine * 0.75), 1.0);
            return;
          }

          float fwU = max(fwidth(vSideU), 0.004);
          float fwY = max(fwidth(vWorldY), 0.035);

          float dU = min(vSideU, 1.0 - vSideU);
          float vWidth = max(fwU * 1.95, 0.078) * mix(0.45, 1.0, edgeAtten);
          float vertEdge = (1.0 - smoothstep(vWidth * 0.40, vWidth, dU)) * edgeAtten;

          float rimNeed = smoothstep(0.58, 0.22, roofVis);
          float topWidth = max(fwY * 2.15, 0.20);
          float topRim = (1.0 - smoothstep(topWidth * 0.40, topWidth, vColH - vWorldY)) * rimNeed * smoothstep(0.04, 0.22, faceVis);

          float gndWidth = max(fwY * 2.30, 0.24);
          float groundLine = (1.0 - smoothstep(gndWidth * 0.40, gndWidth, vWorldY)) * smoothstep(0.04, 0.28, faceVis);

          float strokeStrength = mix(0.76, 1.0, smoothstep(0.25, 0.78, faceVis));
          float wire = max(max(vertEdge * strokeStrength, topRim), groundLine);
          gl_FragColor = vec4(mix(COBALT, WHITE, wire), 1.0);
        }
      `,
    });

    const monoMesh = new THREE.InstancedMesh(boxGeo, monoMat, COUNT);
    const id = new THREE.Matrix4();
    for (let i = 0; i < COUNT; i++) monoMesh.setMatrixAt(i, id);
    monoMesh.instanceMatrix.needsUpdate = true;
    monoMesh.frustumCulled = false;
    scene.add(monoMesh);

    // -------------------------------------------------------------------------
    // Mode B: Floating Topographic Strata (Design 02 suspended 1-bit plates)
    // -------------------------------------------------------------------------
    const plateGeo = new THREE.BoxGeometry(1.002, 0.55, 1.002);
    const plateMat = new THREE.MeshBasicMaterial({ color: 0xFFFFFF });
    const plateMesh = new THREE.InstancedMesh(plateGeo, plateMat, COUNT);
    const dummy = new THREE.Object3D();
    const LEVELS = 10;
    const STRATA_H = 38.0;
    const linePos = [];
    for (let i = 0; i < COUNT; i++) {
      const [c, r, hInt] = voxels[i];
      const e = hInt / 1000.0;
      const lvl = Math.min(LEVELS - 1, Math.floor(e * LEVELS));
      const y = (lvl / (LEVELS - 1)) * STRATA_H;
      const x = c - cx, z = r - cz;
      dummy.position.set(x, y, z);
      dummy.updateMatrix();
      plateMesh.setMatrixAt(i, dummy.matrix);
      // Sparse Swiss architectural plumb lines on ~14% of elevated points
      if (lvl >= 2 && ((c * 13 + r * 29) % 7 === 0)) {
        linePos.push(x, 0, z, x, y, z);
      }
    }
    plateMesh.instanceMatrix.needsUpdate = true;
    plateMesh.visible = false;
    scene.add(plateMesh);

    const plumbGeo = new THREE.BufferGeometry();
    plumbGeo.setAttribute('position', new THREE.Float32BufferAttribute(linePos, 3));
    const plumbMat = new THREE.LineBasicMaterial({ color: 0xFFFFFF, transparent: true, opacity: 0.34 });
    const plumbLines = new THREE.LineSegments(plumbGeo, plumbMat);
    plumbLines.visible = false;
    scene.add(plumbLines);

    const sph = new THREE.Spherical();
    const lookTarget = new THREE.Vector3();

    const imgEls = {
      mit: document.getElementById('el-mit'),
      aha: document.getElementById('el-aha'),
      title: document.getElementById('el-title'),
      sub1: document.getElementById('el-sub1'),
      sub2: document.getElementById('el-sub2'),
      sponsor: document.getElementById('el-sponsor'),
    };
    const comp = document.createElement('canvas');
    comp.width = 1080; comp.height = 1920;
    const ctx = comp.getContext('2d');

    window.__COVER__ = {
      render: ({ polarDeg, azDeg, zoom, vBias, targetY, peak = 41.0, waveAmp = 0.0, strataStep = 0.0, mode = 'monolith' }) => {
        monoMesh.visible = (mode !== 'floating');
        plateMesh.visible = (mode === 'floating');
        plumbLines.visible = (mode === 'floating');

        monoUniforms.uPeak.value = peak;
        monoUniforms.uWaveAmp.value = waveAmp;
        monoUniforms.uStrataStep.value = strataStep;
        monoUniforms.uStyle.value = (mode === 'relief') ? 1.0 : 0.0;

        const halfH = BASE_HALF_H / zoom;
        const halfW = halfH * ASPECT;
        const shift = halfH * 2.0 * vBias;
        camera.left = -halfW; camera.right = halfW;
        camera.top = halfH + shift; camera.bottom = -halfH + shift;
        camera.updateProjectionMatrix();

        lookTarget.set(0, targetY, 0);
        sph.set(420.0, THREE.MathUtils.degToRad(polarDeg), THREE.MathUtils.degToRad(azDeg));
        camera.position.setFromSpherical(sph).add(lookTarget);
        camera.lookAt(lookTarget);
        monoUniforms.uViewDir.value.copy(camera.position).sub(lookTarget).normalize();

        renderer.render(scene, camera);

        const W = 1080, H = 1920;
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(renderer.domElement, 0, 0, W, H);

        const padX = W * 0.074;
        const bandW = W * (1 - 2 * 0.074);
        const drawImg = (img, x, y, tw) => {
          const th = img.naturalHeight * (tw / img.naturalWidth);
          ctx.drawImage(img, x, y, tw, th);
          return th;
        };
        drawImg(imgEls.mit, padX, H * 0.126, bandW * 0.235);
        drawImg(imgEls.aha, W - padX - bandW * 0.116, H * 0.126, bandW * 0.116);

        let y = H * 0.622;
        const tw = bandW * 0.75;
        y += drawImg(imgEls.title,   (W - tw) / 2, y, tw) + bandW * 0.020;
        y += drawImg(imgEls.sub1,    (W - tw) / 2, y, tw) + bandW * 0.017;
        y += drawImg(imgEls.sub2,    (W - tw) / 2, y, tw) + bandW * 0.040;
        drawImg(imgEls.sponsor,      (W - tw) / 2, y, tw);

        return comp.toDataURL('image/png');
      },
    };
  </script>
</body>
</html>
"""


def find_chromium_binary() -> str | None:
    for pat in [
        str(Path.home() / ".cache/ms-playwright/chromium-*/chrome-linux*/chrome"),
        str(Path.home() / ".cache/ms-playwright/chromium-*/chrome-mac*/Chromium.app/Contents/MacOS/Chromium"),
    ]:
        hits = sorted(glob.glob(pat), reverse=True)
        if hits:
            return hits[0]
    for name in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    return None


def render_candidates(specs: list[tuple[Path, dict]]) -> None:
    root = Path("/home/stack/repos/temp/fingerprint-qr")
    ref_arr = np.array(Image.open(root / "reference-poster.png").convert("RGB"))
    imgs = {
        "mit":     extract_transparent_crop(ref_arr, (22, 22, 286, 116), pure_white=True)[0],
        "aha":     extract_transparent_crop(ref_arr, (932, 22, 1056, 116), pure_white=True)[0],
        "title":   extract_transparent_crop(ref_arr, (170, 1058, 908, 1148), pure_white=False)[0],
        "sub1":    extract_transparent_crop(ref_arr, (170, 1155, 908, 1203), pure_white=False)[0],
        "sub2":    extract_transparent_crop(ref_arr, (170, 1210, 908, 1262), pure_white=False)[0],
        "sponsor": extract_transparent_crop(ref_arr, (170, 1304, 908, 1384), pure_white=False)[0],
    }
    voxel_data = extract_alpine_voxels(root / "thumbprint_qr_poster.png")

    html = (
        COVER_HTML
        .replace("__DATA_JSON__", json.dumps(voxel_data, separators=(",", ":")))
        .replace("__IMG_MIT__", imgs["mit"])
        .replace("__IMG_AHA__", imgs["aha"])
        .replace("__IMG_TITLE__", imgs["title"])
        .replace("__IMG_SUB1__", imgs["sub1"])
        .replace("__IMG_SUB2__", imgs["sub2"])
        .replace("__IMG_SPONSOR__", imgs["sponsor"])
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "cover.html").write_text(html, encoding="utf-8")

        class QuietHandler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, directory=str(tmp), **kwargs)
            def log_message(self, fmt, *args): pass

        httpd = socketserver.TCPServer(("127.0.0.1", 0), QuietHandler)
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()

        chrome_bin = find_chromium_binary()
        launch_kwargs = dict(
            headless=True,
            args=["--use-gl=angle", "--use-angle=swiftshader-webgl", "--enable-webgl", "--ignore-gpu-blocklist"],
        )
        if chrome_bin:
            launch_kwargs["executable_path"] = chrome_bin

        with sync_playwright() as p:
            browser = p.chromium.launch(**launch_kwargs)
            page = browser.new_page(viewport={"width": 1080, "height": 1920}, device_scale_factor=1)
            page.goto(f"http://127.0.0.1:{port}/cover.html", wait_until="networkidle")
            for out_path, cfg in specs:
                data_url = page.evaluate("(c) => window.__COVER__.render(c)", cfg)
                raw = base64.b64decode(data_url.split(",", 1)[1])
                out_path.write_bytes(raw)
                print(f"Wrote {out_path.name:42s} ({len(raw) / 1024:.1f} KB)")
            browser.close()
        httpd.shutdown()


if __name__ == "__main__":
    root = Path("/home/stack/repos/temp/fingerprint-qr")
    render_candidates([
        # Original balanced 3/4 monolith
        (root / "poster_reel_cover_1080x1920.png",
         dict(polarDeg=49.0, azDeg=-41.0, zoom=1.08, vBias=-0.122, targetY=12.0, peak=41.0, mode="monolith")),
        # Alt 1: High 3/4 — clearest thumbprint spiral + all 3 QR eyes visible in 3D
        (root / "poster_reel_cover_alt1_high_qr.png",
         dict(polarDeg=34.0, azDeg=-26.0, zoom=1.03, vBias=-0.112, targetY=8.0,  peak=36.0, mode="monolith")),
        # Alt 2: Low dramatic alpine mountain peak — bold monumental silhouette hook
        (root / "poster_reel_cover_alt2_alpine_peak.png",
         dict(polarDeg=62.0, azDeg=-48.0, zoom=1.12, vBias=-0.126, targetY=15.0, peak=48.0, mode="monolith")),
        # Alt 3: Right-sweeping opposite 3/4 diagonal — rising visual momentum L -> R
        (root / "poster_reel_cover_alt3_right_3q.png",
         dict(polarDeg=48.0, azDeg=+39.0, zoom=1.08, vBias=-0.122, targetY=12.0, peak=41.0, mode="monolith")),
        # Alt 4: Live sound-wave sculpted 3/4 — rhythmic vocal peaks rippling across the mountain
        (root / "poster_reel_cover_alt4_sound_wave.png",
         dict(polarDeg=51.0, azDeg=-42.0, zoom=1.09, vBias=-0.122, targetY=12.0, peak=36.0, waveAmp=10.5, mode="monolith")),
        # Alt 5: 3-tone Bauhaus stepped relief 3/4 (Design 03 aesthetic — zero wireframe clutter, ultra bold!)
        (root / "poster_reel_cover_alt5_stepped_relief.png",
         dict(polarDeg=49.0, azDeg=-41.0, zoom=1.08, vBias=-0.122, targetY=12.0, peak=41.0, strataStep=12.0, mode="relief")),
        # Alt 6: Floating topographic strata 3/4 (Design 02 aesthetic — airy suspended 1-bit plates!)
        (root / "poster_reel_cover_alt6_floating_strata.png",
         dict(polarDeg=48.0, azDeg=-40.0, zoom=1.08, vBias=-0.122, targetY=12.0, mode="floating")),
    ])
