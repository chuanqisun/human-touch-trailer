"""
Build 3 distinct, ultra-minimalist Three.js 3D anamorphic QR art designs
faithful to the 1-bit cobalt-blue (#1A6DFF) + crisp white (#FFFFFF) geometric
poster aesthetic of `reference-poster.png`:

  1. design_1_blueprint_monolith.html  — Isometric Architecture (pure 2-color #1A6DFF + #FFFFFF
                                         hidden-line wireframe monolith columns + solid white tops)
  2. design_2_floating_strata.html     — Suspended Contours (10 discrete levitating 1-bit white
                                         topographic contour plates + minimal Swiss drafting ticks)
  3. design_3_stepped_relief.html      — Monolithic Relief (hard-edge 3-tone Swiss/Bauhaus stepped
                                         architectural voxel mountain, zero gradients, crisp facets)

All 3 embed the exact 3,147 verified voxels from `thumbprint_qr_poster.png` and
collapse cleanly via optical dolly-zoom (36° -> 2.0° FOV) into the exact 100%
scannable 2D QR code when rotated to top-down zenith.
"""

from __future__ import annotations

import json
from pathlib import Path
from build_3d_html import extract_voxels_and_heightfield


SHARED_CSS = r"""
    * { box-sizing: border-box; margin: 0; padding: 0; }

    html, body {
      width: 100%;
      height: 100%;
      overflow: hidden;
      background: #1A6DFF;
      color: #FFFFFF;
      font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace;
      -webkit-font-smoothing: antialiased;
      user-select: none;
    }

    #canvas-wrap {
      position: fixed;
      inset: 0;
    }

    canvas { display: block; width: 100%; height: 100%; }

    /* Poster-authentic ultra-minimal corner typography — ZERO glass boxes, ZERO rounded pills */
    .corner-tl {
      position: fixed;
      top: 26px;
      left: 30px;
      z-index: 10;
      pointer-events: none;
    }

    .mit-glyph {
      display: inline-flex;
      align-items: flex-end;
      gap: 3px;
      margin-bottom: 10px;
    }

    .mit-glyph span {
      display: block;
      background: #FFFFFF;
    }

    .corner-tl h1 {
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 0.24em;
      text-transform: uppercase;
      line-height: 1.25;
    }

    .corner-tl .sub {
      margin-top: 4px;
      font-size: 10.5px;
      letter-spacing: 0.12em;
      opacity: 0.78;
      text-transform: uppercase;
    }

    .corner-tr {
      position: fixed;
      top: 26px;
      right: 30px;
      z-index: 10;
      text-align: right;
      font-size: 11px;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      line-height: 1.5;
    }

    .angle-readout {
      font-weight: 700;
      transition: opacity 0.25s ease;
    }

    .angle-status {
      font-size: 10px;
      opacity: 0.75;
    }

    .angle-status.ready {
      opacity: 1;
      text-decoration: underline;
      text-underline-offset: 4px;
    }

    /* Series switcher links (01 / 02 / 03) */
    .series-nav {
      position: fixed;
      bottom: 26px;
      left: 30px;
      z-index: 10;
      display: flex;
      gap: 10px;
      font-size: 11px;
      letter-spacing: 0.12em;
      transition: opacity 0.35s ease;
    }

    .series-nav a {
      color: #FFFFFF;
      text-decoration: none;
      opacity: 0.55;
      padding: 4px 6px;
      border: 1px solid transparent;
      transition: opacity 0.2s ease, border-color 0.2s ease;
    }

    .series-nav a:hover { opacity: 1; }
    .series-nav a.current {
      opacity: 1;
      border-color: #FFFFFF;
      background: #FFFFFF;
      color: #1A6DFF;
      font-weight: 700;
    }

    /* Sharp 1-bit orthogonal bottom-right controls (0px border-radius!) */
    .controls {
      position: fixed;
      bottom: 26px;
      right: 30px;
      z-index: 10;
      display: flex;
      flex-wrap: wrap;
      justify-content: flex-end;
      gap: 6px;
      transition: opacity 0.35s ease;
    }

    .quiet-scan {
      opacity: 0.12;
    }
    .quiet-scan:hover {
      opacity: 1;
    }

    button {
      appearance: none;
      border: 1px solid rgba(255, 255, 255, 0.55);
      background: #1A6DFF;
      color: #FFFFFF;
      font-family: inherit;
      font-size: 10.5px;
      font-weight: 600;
      letter-spacing: 0.12em;
      text-transform: uppercase;
      padding: 6px 11px;
      border-radius: 0px;
      cursor: pointer;
      transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease;
    }

    button:hover {
      border-color: #FFFFFF;
      background: rgba(255, 255, 255, 0.14);
    }

    button.active {
      background: #FFFFFF;
      color: #1A6DFF;
      border-color: #FFFFFF;
    }

    @media (max-width: 720px) {
      .corner-tl { top: 16px; left: 16px; }
      .corner-tr { top: 16px; right: 16px; }
      .series-nav { bottom: 60px; left: 16px; }
      .controls { bottom: 16px; right: 16px; left: 16px; justify-content: flex-start; }
    }
"""


def make_html(
    design_num: str,
    title: str,
    subtitle: str,
    extra_buttons_html: str,
    scene_js: str,
    data_json: str,
) -> str:
    nav_links = []
    files = [
        ("01", "design_1_blueprint_monolith.html"),
        ("02", "design_2_floating_strata.html"),
        ("03", "design_3_stepped_relief.html"),
        ("04", "design_4_vertical_monolith.html"),
    ]
    for num, fname in files:
        cls = ' class="current"' if num == design_num else ""
        nav_links.append(f'<a href="{fname}"{cls}>{num}</a>')
    nav_html = "\n    ".join(nav_links)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Human Touch — {design_num} {title}</title>
  <style>{SHARED_CSS}</style>
  <script type="importmap">
    {{
      "imports": {{
        "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
        "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/controls/"
      }}
    }}
  </script>
</head>
<body>
  <div id="canvas-wrap"></div>

  <div class="corner-tl">
    <h1>HUMAN TOUCH</h1>
    <div class="sub">{design_num} / {subtitle}</div>
  </div>

  <div class="corner-tr">
    <div id="angle-readout" class="angle-readout">36° ELEV</div>
    <div id="angle-status" class="angle-status">3D CONTOUR</div>
  </div>

  <nav id="series-nav" class="series-nav" aria-label="Design variations">
    {nav_html}
  </nav>

  <div id="controls" class="controls">
    <button id="btn-3d" class="active">3D</button>
    <button id="btn-qr">TOP-DOWN QR</button>
    <button id="btn-tour">AUTO</button>
    {extra_buttons_html}
  </div>

  <script type="module">
    import * as THREE from 'three';
    import {{ OrbitControls }} from 'three/addons/OrbitControls.js';

    const DATA = {data_json};
    const {{ rows, cols, voxels }} = DATA;
    const COUNT = voxels.length;
    const cx = (cols - 1) * 0.5;
    const cz = (rows - 1) * 0.5;

    // -----------------------------------------------------------------------
    // Core Renderer, Scene, Optical Dolly-Zoom Camera, OrbitControls
    // -----------------------------------------------------------------------
    const BG_HEX = 0x1A6DFF;
    const renderer = new THREE.WebGLRenderer({{
      antialias: true,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true,
    }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    document.getElementById('canvas-wrap').appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(BG_HEX);

    const BASE_FOV = 34.0;
    const SCAN_FOV = 2.0; // Near-orthographic at top-down -> exact 1:1 scannable QR!

    function computeBaseDist() {{
      const aspect = window.innerWidth / Math.max(1, window.innerHeight);
      const neededHalfH = Math.max(76.0, 56.0 / Math.max(0.55, aspect));
      return neededHalfH / Math.tan(THREE.MathUtils.degToRad(BASE_FOV * 0.5));
    }}

    let baseDist = computeBaseDist();
    const camera = new THREE.PerspectiveCamera(BASE_FOV, window.innerWidth / window.innerHeight, 1.0, 16000);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.065;
    controls.enablePan = false;
    controls.minPolarAngle = 0.0005;
    controls.maxPolarAngle = Math.PI * 0.475;
    controls.minDistance = baseDist * 0.55;
    controls.maxDistance = baseDist * 1.85;
    controls.target.set(0, 7, 0);

    const tmpVec = new THREE.Vector3();
    const curSph = new THREE.Spherical();
    function getSph() {{
      tmpVec.copy(camera.position).sub(controls.target);
      curSph.setFromVector3(tmpVec);
      return curSph;
    }}

    function setSph(polar, azimuth, dist) {{
      const s = new THREE.Spherical(dist, Math.max(0.0008, polar), azimuth);
      camera.position.setFromSpherical(s).add(controls.target);
      camera.lookAt(controls.target);
    }}

    function smoothstep(e0, e1, x) {{
      const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
      return t * t * (3 - 2 * t);
    }}

    function applyDollyZoom(scanAlign) {{
      const newFov = THREE.MathUtils.lerp(BASE_FOV, SCAN_FOV, Math.pow(scanAlign, 1.35));
      const s = getSph();
      const curHalfH = s.radius * Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5));
      const clampedHalfH = THREE.MathUtils.clamp(curHalfH, 44.0, 155.0);
      const tanNew = Math.tan(THREE.MathUtils.degToRad(newFov * 0.5));
      const newDist = clampedHalfH / tanNew;
      if (Math.abs(camera.fov - newFov) > 0.0005 || Math.abs(s.radius - newDist) > 0.05) {{
        camera.fov = newFov;
        camera.near = Math.max(0.5, newDist * 0.15);
        camera.far = newDist * 4.0 + 600;
        camera.updateProjectionMatrix();
        const ratio = Math.tan(THREE.MathUtils.degToRad(BASE_FOV * 0.5)) / tanNew;
        controls.minDistance = baseDist * 0.55 * ratio;
        controls.maxDistance = baseDist * 1.85 * ratio;
        s.radius = newDist;
        camera.position.setFromSpherical(s).add(controls.target);
      }}
    }}

    // Start in crisp architectural axonometric mountain angle
    const INIT_POLAR = 0.94;
    const INIT_AZ = -0.58;
    setSph(INIT_POLAR, INIT_AZ, baseDist);
    controls.update();

    // Shared camera choreography state
    let tourOn = false;
    let idleDrift = true;
    let tourTime = 0;
    let glide = null;

    const btn3D = document.getElementById('btn-3d');
    const btnQR = document.getElementById('btn-qr');
    const btnTour = document.getElementById('btn-tour');
    const readoutEl = document.getElementById('angle-readout');
    const statusEl = document.getElementById('angle-status');
    const controlsEl = document.getElementById('controls');
    const seriesNavEl = document.getElementById('series-nav');

    function setViewActive(btn) {{
      [btn3D, btnQR, btnTour].forEach((b) => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
    }}

    function startGlide(endP, endA, dur = 1.35) {{
      tourOn = false;
      idleDrift = false;
      const s = getSph();
      let da = endA - s.theta;
      while (da > Math.PI) da -= Math.PI * 2;
      while (da < -Math.PI) da += Math.PI * 2;
      glide = {{
        startP: s.phi,
        endP: Math.max(0.0008, endP),
        startA: s.theta,
        endA: s.theta + da,
        startT: performance.now(),
        dur: dur * 1000,
      }};
    }}

    controls.addEventListener('start', () => {{
      tourOn = false;
      idleDrift = false;
      glide = null;
      btnTour.classList.remove('active');
    }});

    btn3D.addEventListener('click', () => {{
      setViewActive(btn3D);
      startGlide(INIT_POLAR, INIT_AZ, 1.3);
    }});

    btnQR.addEventListener('click', () => {{
      setViewActive(btnQR);
      startGlide(0.0008, 0.0, 1.4);
    }});

    btnTour.addEventListener('click', () => {{
      tourOn = !tourOn;
      idleDrift = false;
      glide = null;
      setViewActive(tourOn ? btnTour : null);
      if (tourOn) tourTime = 0;
    }});

    window.addEventListener('keydown', (e) => {{
      if (e.code === 'Space') {{
        e.preventDefault();
        const s = getSph();
        if (THREE.MathUtils.radToDeg(s.phi) < 12) btn3D.click();
        else btnQR.click();
      }} else if (e.key === 'a' || e.key === 'A') {{
        btnTour.click();
      }}
    }});

    window.addEventListener('resize', () => {{
      baseDist = computeBaseDist();
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});

    // -----------------------------------------------------------------------
    // Design-Specific Minimalist 3D Geometry & Shaders
    // -----------------------------------------------------------------------
    {scene_js}

    // -----------------------------------------------------------------------
    // Render Loop
    // -----------------------------------------------------------------------
    let lastNow = performance.now();
    function animate(now) {{
      requestAnimationFrame(animate);
      const dt = Math.min(0.05, (now - lastNow) / 1000);
      lastNow = now;

      if (glide) {{
        const u = Math.min(1, (now - glide.startT) / glide.dur);
        const e = u < 0.5 ? 16 * u * u * u * u * u : 1 - Math.pow(-2 * u + 2, 5) / 2;
        const s = getSph();
        setSph(
          THREE.MathUtils.lerp(glide.startP, glide.endP, e),
          THREE.MathUtils.lerp(glide.startA, glide.endA, e),
          s.radius
        );
        if (u >= 1) glide = null;
      }} else if (tourOn) {{
        tourTime = (tourTime + dt) % 15.0;
        const s = getSph();
        let p, a;
        if (tourTime < 6.8) {{
          const t = tourTime / 6.8;
          p = 0.96 + 0.14 * Math.sin(t * Math.PI * 2);
          a = -0.58 + t * 2.15;
        }} else if (tourTime < 9.3) {{
          const t = (tourTime - 6.8) / 2.5;
          const e = t * t * (3 - 2 * t);
          p = THREE.MathUtils.lerp(0.96, 0.0008, e);
          a = THREE.MathUtils.lerp(1.57, 0.0, e);
        }} else if (tourTime < 12.7) {{
          p = 0.0008;
          a = 0.0;
        }} else {{
          const t = (tourTime - 12.7) / 2.3;
          const e = t * t * (3 - 2 * t);
          p = THREE.MathUtils.lerp(0.0008, 0.96, e);
          a = THREE.MathUtils.lerp(0.0, -0.58, e);
        }}
        setSph(p, a, s.radius);
      }} else if (idleDrift) {{
        const s = getSph();
        setSph(s.phi, s.theta + dt * 0.09, s.radius);
      }}

      controls.update();

      const s = getSph();
      const polarDeg = THREE.MathUtils.radToDeg(s.phi);
      const elevDeg = Math.round(90 - polarDeg);
      const scanAlign = smoothstep(20.0, 2.0, polarDeg);

      applyDollyZoom(scanAlign);
      controls.target.y = THREE.MathUtils.lerp(targetCenterY(), 0.0, scanAlign);

      updateDesign(dt, scanAlign);

      const scanReady = scanAlign > 0.92;
      readoutEl.textContent = scanReady ? '90° ZENITH' : `${{elevDeg}}° ELEV`;
      statusEl.textContent = scanReady ? 'QR SCAN READY' : '3D CONTOUR';
      statusEl.classList.toggle('ready', scanReady);
      controlsEl.classList.toggle('quiet-scan', scanReady);
      seriesNavEl.classList.toggle('quiet-scan', scanReady);

      renderer.render(scene, camera);
    }}

    requestAnimationFrame(animate);
  </script>
</body>
</html>
"""


# =============================================================================
# DESIGN 01: ISOMETRIC ARCHITECTURE (Strict 2-Color #1A6DFF + #FFFFFF Hidden-Line Monolith!)
# =============================================================================
DESIGN_1_JS = r"""
    // Pure 2-color (#1A6DFF + #FFFFFF) hidden-line architectural voxel monoliths:
    // - Top caps: 100% flat pure #FFFFFF
    // - Side walls: 100% flat opaque #1A6DFF (occludes behind!) with crisp 1px #FFFFFF
    //   architectural wireframe edges + horizontal contour elevation strata!
    // ZERO gradients, ZERO third colors — pure 1-bit blueprint minimalism.
    const boxGeo = new THREE.BoxGeometry(1.0, 1.0, 1.0);
    boxGeo.translate(0, 0.5, 0);

    const aGridPos = new Float32Array(COUNT * 2);
    const aElev = new Float32Array(COUNT);
    const aDist = new Float32Array(COUNT);
    const aFinder = new Float32Array(COUNT);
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

    const uniforms = {
      uTime: { value: 0 },
      uScanAlign: { value: 0 },
      uMotion: { value: 1.0 },
      uStrata: { value: 1.0 },
    };

    const mat = new THREE.ShaderMaterial({
      uniforms,
      vertexShader: /* glsl */`
        attribute vec2 aGridPos;
        attribute float aElev;
        attribute float aDist;
        attribute float aFinder;

        uniform float uTime;
        uniform float uScanAlign;
        uniform float uMotion;

        varying vec3 vNormal;
        varying vec2 vFaceUV;
        varying float vWorldY;
        varying float vColH;

        void main() {
          // Subtle slow vertical architectural contour wave (XZ stays 100% invariant)
          float wave = sin(aDist * 13.0 - uTime * 1.15) * 0.065 * uMotion * (1.0 - aFinder * 0.85);
          wave *= (1.0 - uScanAlign * 0.8);
          float h = max(0.8, aElev * 30.0 * (1.0 + wave));

          float xyScale = mix(0.996, 1.003, uScanAlign);
          vec3 pos = vec3(
            aGridPos.x + position.x * xyScale,
            position.y * h,
            aGridPos.y + position.z * xyScale
          );

          vNormal = normalize(normal);
          // Side-face horizontal coordinate u in [0,1] for exact screen-space 1px edge drawing
          float sideU = abs(normal.x) > 0.5 ? (position.z + 0.5) : (position.x + 0.5);
          vFaceUV = vec2(sideU, position.y);
          vWorldY = pos.y;
          vColH = h;

          gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
        }
      `,
      fragmentShader: /* glsl */`
        uniform float uScanAlign;
        uniform float uStrata;

        varying vec3 vNormal;
        varying vec2 vFaceUV;
        varying float vWorldY;
        varying float vColH;

        const vec3 COBALT = vec3(26.0/255.0, 109.0/255.0, 1.0);
        const vec3 WHITE  = vec3(1.0);

        void main() {
          // Top cap is ALWAYS 100% pure flat #FFFFFF (authentic 1-bit QR pixel!)
          if (vNormal.y > 0.5) {
            gl_FragColor = vec4(WHITE, 1.0);
            return;
          }

          // Side walls: opaque #1A6DFF cobalt with razor-sharp 1-pixel #FFFFFF wireframe edges!
          float fwU = max(fwidth(vFaceUV.x), 0.002);
          float fwY = max(fwidth(vWorldY), 0.02);

          // Crisp vertical corner lines of each column
          float edgeU = 1.0 - smoothstep(0.0, fwU * 1.25, min(vFaceUV.x, 1.0 - vFaceUV.x));
          // Crisp top & base horizontal rim lines
          float edgeY = 1.0 - smoothstep(0.0, fwY * 1.25, min(vWorldY, vColH - vWorldY));

          // Optional crisp architectural horizontal topographic contour lines every 4 units!
          float sDist = abs(fract(vWorldY / 4.0 + 0.5) - 0.5) * 4.0;
          float strataLine = (1.0 - smoothstep(0.0, fwY * 1.15, sDist)) * uStrata;

          // Subtle directional line weight — crisp horizontal contours + delicate vertical mullions
          float facing = (vNormal.x > 0.5 || vNormal.z > 0.5) ? 1.0 : 0.55;
          float wire = max(max(edgeU * 0.42, edgeY), strataLine * 0.90) * facing;

          // Hide wireframe cleanly as camera reaches top-down zenith -> pure #FFFFFF QR!
          vec3 col = mix(COBALT, WHITE, wire * (1.0 - uScanAlign));
          // Blend side into WHITE right at zenith to eliminate any subpixel cobalt fringe
          col = mix(col, WHITE, smoothstep(0.75, 1.0, uScanAlign));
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

    let motionOn = true;
    let strataOn = true;
    const btnMotion = document.getElementById('btn-motion');
    const btnStrata = document.getElementById('btn-strata');
    btnMotion.addEventListener('click', () => {
      motionOn = !motionOn;
      btnMotion.classList.toggle('active', motionOn);
    });
    btnStrata.addEventListener('click', () => {
      strataOn = !strataOn;
      btnStrata.classList.toggle('active', strataOn);
    });

    function targetCenterY() { return 7.5; }
    function updateDesign(dt, scanAlign) {
      uniforms.uTime.value += dt;
      uniforms.uScanAlign.value = scanAlign;
      const k = 1 - Math.exp(-dt * 7);
      uniforms.uMotion.value = THREE.MathUtils.lerp(uniforms.uMotion.value, motionOn ? 1.0 : 0.0, k);
      uniforms.uStrata.value = THREE.MathUtils.lerp(uniforms.uStrata.value, strataOn ? 1.0 : 0.0, k);
    }
"""


# =============================================================================
# DESIGN 02: SUSPENDED CONTOURS (10 Levitating Pure-White 1-Bit Topographic Plates!)
# =============================================================================
DESIGN_2_JS = r"""
    // Pure 2-color (#1A6DFF + #FFFFFF) levitating topographic contour strata:
    // Each QR/thumbprint pixel is an ultra-crisp, wafer-thin pure #FFFFFF plate
    // floating weightlessly on one of 10 discrete topographic elevation levels!
    // Paired with hairline base-plane survey ticks for architectural clarity.
    const boxGeo = new THREE.BoxGeometry(1.0, 1.0, 1.0);
    boxGeo.translate(0, 0.5, 0);

    const aGridPos = new Float32Array(COUNT * 2);
    const aElev = new Float32Array(COUNT);
    const aDist = new Float32Array(COUNT);
    const aFinder = new Float32Array(COUNT);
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

    const uniforms = {
      uTime: { value: 0 },
      uScanAlign: { value: 0 },
      uExpand: { value: 1.0 },
      uMotion: { value: 1.0 },
      uDiscrete: { value: 1.0 },
    };

    const mat = new THREE.ShaderMaterial({
      uniforms,
      vertexShader: /* glsl */`
        attribute vec2 aGridPos;
        attribute float aElev;
        attribute float aDist;
        attribute float aFinder;

        uniform float uTime;
        uniform float uScanAlign;
        uniform float uExpand;
        uniform float uMotion;
        uniform float uDiscrete;

        varying vec3 vNormal;
        varying float vLayerNorm;

        void main() {
          // 10 crisp quantized architectural elevation strata (or smooth continuous contour field)
          float qElev = floor(aElev * 9.0 + 0.5) / 9.0;
          float hNorm = mix(aElev, qElev, uDiscrete);

          // Meditative vertical accordion breathing along strata
          float wave = sin(hNorm * 6.28318 - uTime * 1.1) * 0.08 * uMotion * (1.0 - aFinder * 0.8);
          wave *= (1.0 - uScanAlign * 0.85);

          float alt = max(0.0, hNorm * 32.0 * uExpand * (1.0 + wave));
          // Razor-thin crisp floating plates (thinner at zenith -> zero overlap edge!)
          float thick = mix(0.28, 0.06, uScanAlign);

          vec3 pos = vec3(
            aGridPos.x + position.x * 1.002,
            alt + position.y * thick,
            aGridPos.y + position.z * 1.002
          );

          vNormal = normalize(normal);
          vLayerNorm = hNorm;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
        }
      `,
      fragmentShader: /* glsl */`
        uniform float uScanAlign;
        varying vec3 vNormal;
        varying float vLayerNorm;

        const vec3 WHITE = vec3(1.0);
        const vec3 EDGE  = vec3(0.76, 0.86, 1.0); // Crisp crisp paper-edge hint only on vertical rim

        void main() {
          float isTop = step(0.5, abs(vNormal.y));
          // Subtle brightness hierarchy by elevation in 3D, snapping to 100% pure #FFFFFF at zenith
          vec3 topCol = mix(mix(vec3(0.92, 0.96, 1.0), WHITE, vLayerNorm), WHITE, uScanAlign);
          vec3 rimCol = mix(EDGE, WHITE, uScanAlign);
          gl_FragColor = vec4(mix(rimCol, topCol, isTop), 1.0);
        }
      `,
    });

    const mesh = new THREE.InstancedMesh(boxGeo, mat, COUNT);
    const id = new THREE.Matrix4();
    for (let i = 0; i < COUNT; i++) mesh.setMatrixAt(i, id);
    mesh.instanceMatrix.needsUpdate = true;
    mesh.frustumCulled = false;
    scene.add(mesh);

    // Ultra-minimal Swiss drafting plumb-lines synchronized dynamically with strata & motion
    const pinPts = [];
    const pinElevs = [];
    const pinDists = [];
    for (let i = 0; i < COUNT; i += 14) {
      const [c, r, hInt, dInt, isF] = voxels[i];
      if (isF === 1 || hInt < 220) continue;
      const x = c - cx;
      const z = r - cz;
      pinPts.push(x, 0, z, x, 1, z);
      pinElevs.push(hInt / 1000, hInt / 1000);
      pinDists.push(dInt / 1000, dInt / 1000);
    }
    const pinGeo = new THREE.BufferGeometry();
    pinGeo.setAttribute('position', new THREE.Float32BufferAttribute(pinPts, 3));
    pinGeo.setAttribute('aElev', new THREE.Float32BufferAttribute(pinElevs, 1));
    pinGeo.setAttribute('aDist', new THREE.Float32BufferAttribute(pinDists, 1));
    const pinMat = new THREE.ShaderMaterial({
      uniforms: {
        uTime: uniforms.uTime,
        uExpand: uniforms.uExpand,
        uScanAlign: uniforms.uScanAlign,
        uMotion: uniforms.uMotion,
        uDiscrete: uniforms.uDiscrete,
      },
      transparent: true,
      depthWrite: false,
      vertexShader: /* glsl */`
        attribute float aElev;
        attribute float aDist;
        uniform float uTime;
        uniform float uExpand;
        uniform float uScanAlign;
        uniform float uMotion;
        uniform float uDiscrete;
        varying float vY;
        void main() {
          vY = position.y;
          float qElev = floor(aElev * 9.0 + 0.5) / 9.0;
          float hNorm = mix(aElev, qElev, uDiscrete);
          float wave = sin(hNorm * 6.28318 - uTime * 1.1) * 0.08 * uMotion * (1.0 - uScanAlign * 0.85);
          float alt = max(0.0, hNorm * 32.0 * uExpand * (1.0 + wave));
          vec3 p = vec3(position.x, position.y * alt, position.z);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
        }
      `,
      fragmentShader: /* glsl */`
        uniform float uScanAlign;
        varying float vY;
        void main() {
          float a = (1.0 - smoothstep(0.0, 0.55, uScanAlign)) * mix(0.06, 0.28, vY);
          if (a < 0.004) discard;
          gl_FragColor = vec4(1.0, 1.0, 1.0, a);
        }
      `,
    });
    scene.add(new THREE.LineSegments(pinGeo, pinMat));

    // Crisp minimal ground-plane datum crosshairs at 4 cardinal points (pure Swiss drafting mark!)
    const tickPts = [];
    const rx = cols * 0.56, rz = rows * 0.54, tl = 3.0;
    for (const [tx, tz] of [[-rx, 0], [rx, 0], [0, -rz], [0, rz]]) {
      tickPts.push(tx - tl, 0, tz, tx + tl, 0, tz, tx, 0, tz - tl, tx, 0, tz + tl);
    }
    const tickGeo = new THREE.BufferGeometry();
    tickGeo.setAttribute('position', new THREE.Float32BufferAttribute(tickPts, 3));
    const tickMat = new THREE.LineBasicMaterial({ color: 0xFFFFFF, transparent: true, opacity: 0.45 });
    scene.add(new THREE.LineSegments(tickGeo, tickMat));

    let discreteOn = true;
    let motionOn = true;
    const btnStrata = document.getElementById('btn-strata');
    const btnMotion = document.getElementById('btn-motion');
    btnStrata.addEventListener('click', () => {
      discreteOn = !discreteOn;
      btnStrata.textContent = discreteOn ? '10 STRATA' : 'CONTINUOUS';
      btnStrata.classList.toggle('active', discreteOn);
    });
    btnMotion.addEventListener('click', () => {
      motionOn = !motionOn;
      btnMotion.classList.toggle('active', motionOn);
    });

    function targetCenterY() { return 9.0; }
    function updateDesign(dt, scanAlign) {
      uniforms.uTime.value += dt;
      uniforms.uScanAlign.value = scanAlign;
      const k = 1 - Math.exp(-dt * 7);
      uniforms.uDiscrete.value = THREE.MathUtils.lerp(uniforms.uDiscrete.value, discreteOn ? 1.0 : 0.0, k);
      uniforms.uMotion.value = THREE.MathUtils.lerp(uniforms.uMotion.value, motionOn ? 1.0 : 0.0, k);
      tickMat.opacity = 0.45 * (1 - scanAlign);
    }
"""


# =============================================================================
# DESIGN 03: MONOLITHIC RELIEF (Stark Swiss Hard-Edge 3-Tone Stepped Pixel Sculpture!)
# =============================================================================
DESIGN_3_JS = r"""
    // Stark Swiss/Bauhaus hard-edge 3-tone orthogonal stepped sculpture:
    // ZERO smooth gradients, ZERO gloss, ZERO soft shadows — ONLY 3 crisp flat ink planes:
    //   - Top face (+Y):      Pure #FFFFFF (identical to reference-poster.png!)
    //   - Lit cliff (+X/+Z):  Flat deep cobalt #1152D4
    //   - Shadow cliff (-X/-Z): Flat midnight cobalt #082B8A
    // Plus crisp 1px horizontal white contour step creases and kinetic mechanical piston wave!
    const boxGeo = new THREE.BoxGeometry(1.0, 1.0, 1.0);
    boxGeo.translate(0, 0.5, 0);

    const aGridPos = new Float32Array(COUNT * 2);
    const aElev = new Float32Array(COUNT);
    const aDist = new Float32Array(COUNT);
    const aFinder = new Float32Array(COUNT);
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

    const uniforms = {
      uTime: { value: 0 },
      uScanAlign: { value: 0 },
      uMotion: { value: 1.0 },
      uQuantize: { value: 1.0 },
    };

    const mat = new THREE.ShaderMaterial({
      uniforms,
      vertexShader: /* glsl */`
        attribute vec2 aGridPos;
        attribute float aElev;
        attribute float aDist;
        attribute float aFinder;

        uniform float uTime;
        uniform float uScanAlign;
        uniform float uMotion;
        uniform float uQuantize;

        varying vec3 vNormal;
        varying float vWorldY;
        varying float vColH;

        void main() {
          // 12 crisp architectural stair-step terraces (or smooth alpine peak)
          float stepped = floor(aElev * 12.0 + 0.5) / 12.0;
          float hNorm = mix(aElev, max(0.06, stepped), uQuantize);

          // Tactile vertical contour-ring swell (strictly along Y -> top-down QR invariant)
          float wave = sin(aDist * 14.0 - uTime * 1.35) * 0.075 * uMotion * (1.0 - aFinder * 0.85);
          wave *= (1.0 - uScanAlign * 0.8);

          float h = max(1.0, hNorm * 31.0 * (1.0 + wave));
          float xyScale = mix(0.996, 1.003, uScanAlign);
          vec3 pos = vec3(
            aGridPos.x + position.x * xyScale,
            position.y * h,
            aGridPos.y + position.z * xyScale
          );

          vNormal = normalize(normal);
          vWorldY = pos.y;
          vColH = h;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
        }
      `,
      fragmentShader: /* glsl */`
        uniform float uScanAlign;

        varying vec3 vNormal;
        varying float vWorldY;
        varying float vColH;

        const vec3 TOP_WHITE = vec3(1.0);
        const vec3 LIT_SIDE  = vec3(17.0/255.0, 82.0/255.0, 212.0/255.0);  // #1152D4 flat lit face
        const vec3 SHD_SIDE  = vec3(8.0/255.0,  43.0/255.0, 138.0/255.0);  // #082B8A flat shadow face
        const vec3 ACCENT_X  = vec3(12.0/255.0, 62.0/255.0, 178.0/255.0);  // #0C3EB2 flat mid face

        void main() {
          if (vNormal.y > 0.5) {
            gl_FragColor = vec4(TOP_WHITE, 1.0);
            return;
          }

          // Pure flat Swiss axonometric plane colors by cardinal normal — ZERO gradients!
          vec3 sideCol = SHD_SIDE;
          if (vNormal.z > 0.5) sideCol = LIT_SIDE;
          else if (vNormal.x > 0.5) sideCol = ACCENT_X;

          // Subtle crisp 1px horizontal contour crease every 5 units + crisp white top lip
          float fwY = max(fwidth(vWorldY), 0.02);
          float topLip = 1.0 - smoothstep(0.0, fwY * 1.1, vColH - vWorldY);
          float creaseDist = abs(fract(vWorldY / 5.0 + 0.5) - 0.5) * 5.0;
          float crease = (1.0 - smoothstep(0.0, fwY * 1.0, creaseDist)) * 0.22;

          sideCol = mix(sideCol, TOP_WHITE, max(topLip * 0.45, crease) * (1.0 - uScanAlign));

          // Disappear seamlessly behind pure #FFFFFF top caps at zenith
          sideCol = mix(sideCol, TOP_WHITE, smoothstep(0.7, 1.0, uScanAlign));
          gl_FragColor = vec4(sideCol, 1.0);
        }
      `,
    });

    const mesh = new THREE.InstancedMesh(boxGeo, mat, COUNT);
    const id = new THREE.Matrix4();
    for (let i = 0; i < COUNT; i++) mesh.setMatrixAt(i, id);
    mesh.instanceMatrix.needsUpdate = true;
    mesh.frustumCulled = false;
    scene.add(mesh);

    let quantOn = true;
    let motionOn = true;
    const btnStep = document.getElementById('btn-step');
    const btnMotion = document.getElementById('btn-motion');
    btnStep.addEventListener('click', () => {
      quantOn = !quantOn;
      btnStep.textContent = quantOn ? 'TERRACED' : 'SMOOTH';
      btnStep.classList.toggle('active', quantOn);
    });
    btnMotion.addEventListener('click', () => {
      motionOn = !motionOn;
      btnMotion.classList.toggle('active', motionOn);
    });

    function targetCenterY() { return 8.0; }
    function updateDesign(dt, scanAlign) {
      uniforms.uTime.value += dt;
      uniforms.uScanAlign.value = scanAlign;
      const k = 1 - Math.exp(-dt * 7);
      uniforms.uQuantize.value = THREE.MathUtils.lerp(uniforms.uQuantize.value, quantOn ? 1.0 : 0.0, k);
      uniforms.uMotion.value = THREE.MathUtils.lerp(uniforms.uMotion.value, motionOn ? 1.0 : 0.0, k);
    }
"""


# =============================================================================
# DESIGN 04: VERTICAL ARCHITECTURE (Design 01 without mid-wall horizontal lines;
#            ONLY horizontal line is the crisp ground-level baseline at y = 0!)
# =============================================================================
DESIGN_4_JS = r"""
    // Pure 2-color (#1A6DFF + #FFFFFF) hidden-line vertical monoliths:
    // - Top caps: 100% flat pure #FFFFFF
    // - Side walls: 100% flat opaque #1A6DFF with crisp 1px #FFFFFF vertical edges
    // - ZERO mid-wall horizontal contour lines; the ONLY horizontal line is strictly
    //   at ground level (y = 0)!
    // - Includes a 1-click toggle between full voxel verticals and merged ridge corners
    //   (suppresses internal vertical seams where adjacent same-ridge pillars meet).
    const boxGeo = new THREE.BoxGeometry(1.0, 1.0, 1.0);
    boxGeo.translate(0, 0.5, 0);

    // Build quick lookup grid to detect immediate 4-neighbors for merged-wall mode
    const elevGrid = new Map();
    for (let i = 0; i < COUNT; i++) {
      const [c, r, hInt] = voxels[i];
      elevGrid.set(`${c},${r}`, hInt / 1000.0);
    }

    const aGridPos = new Float32Array(COUNT * 2);
    const aElev = new Float32Array(COUNT);
    const aDist = new Float32Array(COUNT);
    const aFinder = new Float32Array(COUNT);
    // Exact coplanar seam flags (suppress internal vertical seam ONLY when flat wall continues,
    // preserving both convex and concave 90-degree architectural vertical corners!):
    // aHideZ: (+Z face hide -X, +Z face hide +X, -Z face hide -X, -Z face hide +X)
    // aHideX: (+X face hide -Z, +X face hide +Z, -X face hide -Z, -X face hide +Z)
    const aHideZ = new Float32Array(COUNT * 4);
    const aHideX = new Float32Array(COUNT * 4);

    const tol = 0.065;
    function sameH(c, r, h) {
      const nh = elevGrid.get(`${c},${r}`);
      return nh !== undefined && Math.abs(nh - h) < tol;
    }
    function hasAny(c, r) {
      return elevGrid.has(`${c},${r}`);
    }

    for (let i = 0; i < COUNT; i++) {
      const [c, r, hInt, dInt, isF] = voxels[i];
      const h = hInt / 1000.0;
      aGridPos[i * 2] = c - cx;
      aGridPos[i * 2 + 1] = r - cz;
      aElev[i] = h;
      aDist[i] = dInt / 1000.0;
      aFinder[i] = isF;

      // +Z face (front, r+1 side): flat seam with c-1 if sameH(c-1,r) && !hasAny(c-1,r+1)
      aHideZ[i * 4 + 0] = (sameH(c - 1, r, h) && !hasAny(c - 1, r + 1)) ? 1.0 : 0.0;
      aHideZ[i * 4 + 1] = (sameH(c + 1, r, h) && !hasAny(c + 1, r + 1)) ? 1.0 : 0.0;
      // -Z face (back, r-1 side)
      aHideZ[i * 4 + 2] = (sameH(c - 1, r, h) && !hasAny(c - 1, r - 1)) ? 1.0 : 0.0;
      aHideZ[i * 4 + 3] = (sameH(c + 1, r, h) && !hasAny(c + 1, r - 1)) ? 1.0 : 0.0;
      // +X face (right, c+1 side)
      aHideX[i * 4 + 0] = (sameH(c, r - 1, h) && !hasAny(c + 1, r - 1)) ? 1.0 : 0.0;
      aHideX[i * 4 + 1] = (sameH(c, r + 1, h) && !hasAny(c + 1, r + 1)) ? 1.0 : 0.0;
      // -X face (left, c-1 side)
      aHideX[i * 4 + 2] = (sameH(c, r - 1, h) && !hasAny(c - 1, r - 1)) ? 1.0 : 0.0;
      aHideX[i * 4 + 3] = (sameH(c, r + 1, h) && !hasAny(c - 1, r + 1)) ? 1.0 : 0.0;
    }

    boxGeo.setAttribute('aGridPos', new THREE.InstancedBufferAttribute(aGridPos, 2));
    boxGeo.setAttribute('aElev', new THREE.InstancedBufferAttribute(aElev, 1));
    boxGeo.setAttribute('aDist', new THREE.InstancedBufferAttribute(aDist, 1));
    boxGeo.setAttribute('aFinder', new THREE.InstancedBufferAttribute(aFinder, 1));
    boxGeo.setAttribute('aHideZ', new THREE.InstancedBufferAttribute(aHideZ, 4));
    boxGeo.setAttribute('aHideX', new THREE.InstancedBufferAttribute(aHideX, 4));

    const uniforms = {
      uTime: { value: 0 },
      uScanAlign: { value: 0 },
      uMotion: { value: 1.0 },
      uMergeSeams: { value: 0.0 },   // 0 = all crisp pixel verticals, 1 = merged coplanar ridge walls
      uGroundLine: { value: 1.0 },   // Single horizontal baseline strictly at y = 0
    };

    const mat = new THREE.ShaderMaterial({
      uniforms,
      vertexShader: /* glsl */`
        attribute vec2 aGridPos;
        attribute float aElev;
        attribute float aDist;
        attribute float aFinder;
        attribute vec4 aHideZ;
        attribute vec4 aHideX;

        uniform float uTime;
        uniform float uScanAlign;
        uniform float uMotion;

        varying vec3 vNormal;
        varying float vSideU;
        varying vec2 vHideSideEdges;
        varying float vWorldY;

        void main() {
          float wave = sin(aDist * 13.0 - uTime * 1.15) * 0.065 * uMotion * (1.0 - aFinder * 0.85);
          wave *= (1.0 - uScanAlign * 0.8);
          float h = max(0.8, aElev * 30.0 * (1.0 + wave));

          float xyScale = mix(0.996, 1.003, uScanAlign);
          vec3 pos = vec3(
            aGridPos.x + position.x * xyScale,
            position.y * h,
            aGridPos.y + position.z * xyScale
          );

          vNormal = normalize(normal);
          if (normal.x > 0.5) {
            vSideU = position.z + 0.5;
            vHideSideEdges = aHideX.xy;
          } else if (normal.x < -0.5) {
            vSideU = position.z + 0.5;
            vHideSideEdges = aHideX.zw;
          } else if (normal.z > 0.5) {
            vSideU = position.x + 0.5;
            vHideSideEdges = aHideZ.xy;
          } else {
            vSideU = position.x + 0.5;
            vHideSideEdges = aHideZ.zw;
          }
          vWorldY = pos.y;

          gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
        }
      `,
      fragmentShader: /* glsl */`
        uniform float uScanAlign;
        uniform float uMergeSeams;
        uniform float uGroundLine;

        varying vec3 vNormal;
        varying float vSideU;
        varying vec2 vHideSideEdges;
        varying float vWorldY;

        const vec3 COBALT = vec3(26.0/255.0, 109.0/255.0, 1.0);
        const vec3 WHITE  = vec3(1.0);

        void main() {
          // Top cap is ALWAYS 100% pure flat #FFFFFF (authentic 1-bit QR pixel!)
          if (vNormal.y > 0.5) {
            gl_FragColor = vec4(WHITE, 1.0);
            return;
          }

          float fwU = max(fwidth(vSideU), 0.002);
          float fwY = max(fwidth(vWorldY), 0.02);

          // Left (u=0) and right (u=1) vertical architectural column edges
          float eLeft  = (1.0 - smoothstep(0.0, fwU * 1.25, vSideU)) * (1.0 - uMergeSeams * vHideSideEdges.x);
          float eRight = (1.0 - smoothstep(0.0, fwU * 1.25, 1.0 - vSideU)) * (1.0 - uMergeSeams * vHideSideEdges.y);
          float vertEdge = max(eLeft, eRight);

          // ONLY horizontal line: strictly at ground level (y = 0)!
          // Zero mid-wall contour lines, zero artificial top rim line on side faces.
          float groundEdge = (1.0 - smoothstep(0.0, fwY * 1.45, vWorldY)) * uGroundLine;

          // Directional vertical line weight for effortless 3D depth using only 2 colors
          float facing = (vNormal.x > 0.5 || vNormal.z > 0.5) ? 0.85 : 0.48;
          float wire = max(vertEdge * facing, groundEdge);

          vec3 col = mix(COBALT, WHITE, wire * (1.0 - uScanAlign));
          col = mix(col, WHITE, smoothstep(0.75, 1.0, uScanAlign));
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

    let mergeOn = false;
    let groundOn = true;
    let motionOn = true;
    const btnSeams = document.getElementById('btn-seams');
    const btnGround = document.getElementById('btn-ground');
    const btnMotion = document.getElementById('btn-motion');

    btnSeams.addEventListener('click', () => {
      mergeOn = !mergeOn;
      btnSeams.textContent = mergeOn ? 'MERGED WALLS' : 'ALL VERTICALS';
      btnSeams.classList.toggle('active', mergeOn);
    });
    btnGround.addEventListener('click', () => {
      groundOn = !groundOn;
      btnGround.classList.toggle('active', groundOn);
    });
    btnMotion.addEventListener('click', () => {
      motionOn = !motionOn;
      btnMotion.classList.toggle('active', motionOn);
    });

    function targetCenterY() { return 7.5; }
    function updateDesign(dt, scanAlign) {
      uniforms.uTime.value += dt;
      uniforms.uScanAlign.value = scanAlign;
      const k = 1 - Math.exp(-dt * 7);
      uniforms.uMergeSeams.value = THREE.MathUtils.lerp(uniforms.uMergeSeams.value, mergeOn ? 1.0 : 0.0, k);
      uniforms.uGroundLine.value = THREE.MathUtils.lerp(uniforms.uGroundLine.value, groundOn ? 1.0 : 0.0, k);
      uniforms.uMotion.value = THREE.MathUtils.lerp(uniforms.uMotion.value, motionOn ? 1.0 : 0.0, k);
    }
"""


def main():
    root = Path("/home/stack/repos/temp/fingerprint-qr")
    full_data = extract_voxels_and_heightfield(root / "thumbprint_qr_poster.png")
    # Keep only the exact voxel payload (no terrain mesh blob needed -> leaner, crisper!)
    minimal_data = {
        "rows": full_data["rows"],
        "cols": full_data["cols"],
        "voxels": full_data["voxels"],
    }
    data_json = json.dumps(minimal_data, separators=(",", ":"))

    designs = [
        (
            "design_1_blueprint_monolith.html",
            "01",
            "Isometric Architecture",
            "ISOMETRIC ARCHITECTURE · 2-COLOR WIREFRAME",
            '<button id="btn-strata" class="active">CONTOURS</button><button id="btn-motion" class="active">MOTION</button>',
            DESIGN_1_JS,
        ),
        (
            "design_2_floating_strata.html",
            "02",
            "Suspended Contours",
            "SUSPENDED CONTOURS · 10 ELEVATION PLATES",
            '<button id="btn-strata" class="active">10 STRATA</button><button id="btn-motion" class="active">MOTION</button>',
            DESIGN_2_JS,
        ),
        (
            "design_3_stepped_relief.html",
            "03",
            "Monolithic Relief",
            "MONOLITHIC RELIEF · 3-TONE AXONOMETRIC",
            '<button id="btn-step" class="active">TERRACED</button><button id="btn-motion" class="active">MOTION</button>',
            DESIGN_3_JS,
        ),
        (
            "design_4_vertical_monolith.html",
            "04",
            "Vertical Monolith",
            "VERTICAL MONOLITH · GROUND BASELINE ONLY",
            '<button id="btn-seams">ALL VERTICALS</button><button id="btn-ground" class="active">GROUND LINE</button><button id="btn-motion" class="active">MOTION</button>',
            DESIGN_4_JS,
        ),
    ]

    for fname, num, title, sub, extra_btns, js in designs:
        html = make_html(num, title, sub, extra_btns, js, data_json)
        out = root / fname
        out.write_text(html, encoding="utf-8")
        print(f"Wrote {fname:36s} ({len(html)/1024:5.1f} KB, {len(minimal_data['voxels'])} voxels)")


if __name__ == "__main__":
    main()
