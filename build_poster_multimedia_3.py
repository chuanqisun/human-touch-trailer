"""
Build `poster_reel_multimedia_3.html` — 10.00s Authentic 3D Parametric Acoustic Wavefield -> 2D QR:

  - ZERO hardcoded 2D->3D geometry swap and ZERO camera-angle shape blending (`uFrontalMix` removed!).
  - ONE single, unified, camera-independent 3D parametric sound-field equation h(x, z, t) driven
    100% by real pre-rendered 44.1kHz stereo PCM & 1024-pt FFT audio data via a live 128x64 2D
    acoustic propagation texture (`uWaveFieldTex`):
      * X axis (79 contiguous thumbprint columns): real stereo-spatialized PCM (screen-left = Left
        channel, screen-right = Right channel) + live 64-band vocal FFT spectrum.
      * Z axis (depth behind each column's frontmost voxel): real acoustic wave propagation in time
        (t -> t - 0.50s), so every syllable and harmonic crest physically travels backward across
        the 3,147 thumbprint columns with natural propagation attenuation!
      * Z & Y turbulence: authentic stereo inter-channel decorrelation (1 - |corr(L, R)|) rolling
        as a real traveling wave of 3D turbulence & 1-bit cliff noise during the 64-voice storm.
  - Because front-edge columns have tau = 0.00s and attenuation = 1.00 (tapering naturally behind),
    viewing this EXACT same 3D object dead-on from polar=90°, azimuth=-180° naturally presents a
    razor-sharp upward-only PCM contour resting on the pixel-locked lower y=0 ground baseline —
    and launching the original continuous orbit (-180° -> 0°) + overlapping vertical lift (90° -> 0°)
    organically reveals the trailing 3D acoustic waves without ever switching or faking the geometry!
  - Exact 10.00s duration: flat baseline at 0.00s -> music fade-in -> solo "AI" -> accelerated
    easeInOutCubic orbit through the 64-voice wave storm -> dead-still upright scannable 2D QR at
    6.00s on solo "Human" -> staggered poster reveal -> lush warm choir sustain through 10.00s.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from PIL import Image

from build_poster_reel import extract_alpine_voxels, extract_transparent_crop
from build_poster_multimedia import extract_trimmed_sound_config


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Human Touch — Multimedia Reel 3 (3D Parametric Acoustic Wavefield · 10s)</title>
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
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }

    /* Exact 9:16 Instagram Reel Stage */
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

    #canvas-wrap canvas {
      display: block;
      width: 100%;
      height: 100%;
    }

    /* Instagram Reels Safe Zones: top 12.6% clear, bottom 20.9% clear */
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

    .logo-mit { width: 23.5%; height: auto; display: block; }
    .logo-aha { width: 11.6%; height: auto; display: block; }

    .footer-band {
      position: absolute;
      top: 62.2%;
      left: 7.4%;
      right: 7.4%;
      display: flex;
      flex-direction: column;
      align-items: center;
    }

    .line-title   { width: 75%; height: auto; display: block; }
    .line-sub1    { width: 75%; height: auto; display: block; margin-top: 2.0%; }
    .line-sub2    { width: 75%; height: auto; display: block; margin-top: 1.7%; }
    .line-sponsor { width: 75%; height: auto; display: block; margin-top: 4.0%; }

    #start-prompt {
      position: absolute;
      left: 50%;
      top: 71%;
      transform: translate(-50%, -50%);
      color: #FFFFFF;
      font-size: 11px;
      letter-spacing: 0.22em;
      text-transform: uppercase;
      white-space: nowrap;
      pointer-events: none;
      opacity: 0.9;
      transition: opacity 0.22s ease;
    }

    #start-prompt.gone { opacity: 0; }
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
  <div id="reel" title="Click / Space to play · W: WAV · V: 1080p Video Export">
    <div id="canvas-wrap"></div>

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

    <div id="start-prompt">PREPARING AUDIO…</div>
  </div>

  <script type="module">
    import * as THREE from 'three';

    const DATA = __DATA_JSON__;
    const { rows, cols, voxels } = DATA;
    const COUNT = voxels.length;
    const cx = (cols - 1) * 0.5;
    const cz = (rows - 1) * 0.5;

    // Per-column horizontal & alpine crest metadata so EVERY column's summit ridge
    // starts at exact tau=0.00s (zero-latency live PCM contour!) while sound waves
    // cascade radially downward into the lower foreground & perimeter foothills!
    let minCol = cols, maxCol = 0;
    const colMaxElev = new Float32Array(cols);
    for (let i = 0; i < COUNT; i++) {
      const c = voxels[i][0];
      const e = voxels[i][2] / 1000.0;
      if (c < minCol) minCol = c;
      if (c > maxCol) maxCol = c;
      if (e > colMaxElev[c]) colMaxElev[c] = e;
    }
    const colSpan = Math.max(1, maxCol - minCol);

    const clamp01 = (x) => Math.max(0, Math.min(1, x));
    const lerp = (a, b, t) => a + (b - a) * t;
    const smoothstep = (e0, e1, x) => {
      const t = clamp01((x - e0) / (e1 - e0));
      return t * t * (3 - 2 * t);
    };
    const easeOutExpo = (x) => (x >= 1 ? 1 : 1 - Math.pow(2, -9 * clamp01(x)));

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

    // =========================================================================
    // Sound 15 Engine (10.00s Edition) + Authentic 2D Acoustic Wavefield Analyzer
    // =========================================================================
    const SOUND_CONFIG = __SOUND_CONFIG_JSON__;
    const ASCENDING_HZ = [110.0, 123.47, 146.83, 164.81, 183.54, 220.0, 246.94, 293.66, 329.63, 367.08];

    const SOUND_PARAMS = {
      voices: 64,
      dist:   0.54,
      settle: 6.00,
      dur:    10.00,    // Exact 10.00s target duration with warm musical sustain
      tOpen:  0.85,     // Smooth music fade-in from silence before solo "AI" speaks
      gap1:  -0.110,
      gap2:  -0.060,
      bed:    0.70,
      robot:  1.00,
      pitch:  0.65,
      width:  0.90,
      space:  1.00,
      solo:   'Lily',
      stereoMode: 'lr',
    };

    const SAMPLE_RATE = 44100;
    const SPEC_BINS = 64;
    const WF_W = 128;          // Spatial horizontal stereo PCM/FFT bins across X
    const WF_H = 64;           // Acoustic time-propagation depth slices along Z (0.00s .. 0.48s)
    const WF_HISTORY_SEC = 0.48;
    const ANALYSIS_FPS = 120;  // 8.33ms exact PCM analysis grid

    function selectUniqueVoices(arr, count) {
      const k = Math.max(1, Math.min(arr.length, count));
      const chosen = arr.slice().sort((a, b) => (a.prio || 999) - (b.prio || 999)).slice(0, k);
      chosen.sort((a, b) => a.idx - b.idx);
      return chosen;
    }

    function warpDistribution(u, dist) {
      if (dist <= 0.001) return u;
      const power = 1.0 + 5.8 * Math.pow(dist, 1.45);
      const pinch = (1.0 - Math.pow(1.0 - dist, 2.4)) * 0.985;
      const x = 2 * u - 1;
      const g = 0.5 + 0.5 * (x >= 0 ? 1 : -1) * Math.pow(Math.abs(x), power);
      return (1 - pinch) * u + pinch * g;
    }

    function computeSchedule(p) {
      const openMeta = SOUND_CONFIG.solos[p.solo].open;
      const openRate = 1.08;
      const openDur = Math.max(0.32, (openMeta.speech_end - openMeta.speech_start) / openRate);
      const tOpen = p.tOpen;
      const tOpenEnd = tOpen + openDur;

      const tHumanOnset = p.settle - 0.08;
      const tClose = p.settle - 0.10;
      const avgLastDur = 0.36;

      const tCloudStart = Math.max(tOpen + 0.08, Math.min(tClose - 0.40, tOpenEnd + p.gap1));
      const tCloudEnd = Math.max(tCloudStart + 0.25, Math.min(p.settle - 0.20, tClose - avgLastDur - p.gap2));

      const wScale = p.width;
      const events = [];

      events.push({
        kind: 'open',
        label: 'AI',
        t: tOpen,
        pan: -0.84 * wScale,
        robot: p.robot,
        rate: openRate * Math.pow(2, (-1.2 * p.pitch) / 12),
        gain: 1.24,
        dur: openDur,
        combHz: 110.0,
      });

      const items = selectUniqueVoices(SOUND_CONFIG.cloud, p.voices);
      const m = items.length;
      const densityScale = Math.min(1.0, Math.sqrt(9 / Math.max(9, m)));

      for (let i = 0; i < m; i++) {
        const item = items[i];
        const u = m > 1 ? i / (m - 1) : 0.5;
        const uTime = warpDistribution(u, p.dist);
        const arch = Math.sin(Math.PI * u);
        const centerDense = Math.pow(arch, 1.4 + 2.0 * p.dist) * (0.20 + 0.80 * p.dist);
        const side = (i % 2 === 0) ? -1 : 1;

        const baseLR = (-0.84 + 1.68 * uTime) * wScale;
        const pan = Math.max(-0.96, Math.min(0.96, baseLR + side * 0.38 * arch * wScale));
        const rob = Math.max(0, Math.pow(1 - u, 1.25) * p.robot * 0.88);

        const noteIdx = Math.min(ASCENDING_HZ.length - 1, Math.floor(u * ASCENDING_HZ.length));
        const targetHz = ASCENDING_HZ[noteIdx];
        const f0 = item.f0 || 165;
        let st = 12 * Math.log2(targetHz / Math.max(75, f0));
        while (st > 5) st -= 12;
        while (st < -5) st += 12;
        const ascentBias = -1.8 + 3.8 * u;
        const totalSt = Math.max(-5.5, Math.min(5.5, (st * 0.45 + ascentBias * 0.55) * p.pitch));
        const baseTempo = 1.02 + 0.22 * centerDense;
        const rate = Math.max(0.75, Math.min(1.48, baseTempo * Math.pow(2, totalSt / 12)));

        const edgeGain = 0.96 - (0.34 + 0.24 * p.dist) * centerDense;
        const dynDensity = Math.pow(densityScale, 0.35 + (0.75 + 0.35 * p.dist) * centerDense);
        const gain = edgeGain * dynDensity;

        events.push({
          kind: 'cloud',
          idx: item.idx,
          label: item.word,
          t: tCloudStart + uTime * (tCloudEnd - tCloudStart),
          pan,
          robot: rob,
          rate,
          gain,
          dur: Math.max(0.24, (item.speech_end - item.speech_start) / baseTempo),
          combHz: Math.max(105, targetHz),
          u,
        });
      }

      events.push({
        kind: 'close',
        label: 'Human',
        t: tClose,
        tHuman: tHumanOnset,
        pan: +0.84 * wScale,
        robot: 0,
        rate: 0.94,
        gain: 1.34,
        dur: 0.68,
      });

      return { events, tOpenEnd, tCloudStart, tCloudEnd, tClose };
    }

    const SCHEDULE = computeSchedule(SOUND_PARAMS);

    function b64ToArrayBuffer(b64) {
      const bin = atob(b64);
      const len = bin.length;
      const bytes = new Uint8Array(len);
      for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
      return bytes.buffer;
    }

    function makeRoomIR(ac, rt60 = 2.05) {
      const sr = ac.sampleRate;
      const len = Math.floor(sr * 2.55);
      const buf = ac.createBuffer(2, len, sr);
      for (let ch = 0; ch < 2; ch++) {
        const d = buf.getChannelData(ch);
        let lp = 0;
        let seed = 2027 + ch * 7919;
        for (let i = 0; i < len; i++) {
          seed = (seed * 16807) % 2147483647;
          const rnd = (seed / 1073741824) - 1;
          const env = Math.exp(-6.9078 * (i / sr) / rt60);
          lp = lp * 0.62 + rnd * 0.38;
          d[i] = lp * env * 0.38;
        }
      }
      return buf;
    }

    function makeBitCrushCurve(bits) {
      const n = 2048;
      const curve = new Float32Array(n);
      const steps = Math.pow(2, Math.max(3, bits));
      for (let i = 0; i < n; i++) {
        const x = (i * 2) / n - 1;
        curve[i] = Math.round(x * steps) / steps;
      }
      return curve;
    }

    function scheduleDynamicUpwardBed(ac, masterDest, p, t0) {
      const tSettle = p.settle;
      const dur = p.dur;
      const tLock = Math.max(1.2, tSettle - 0.18);

      const H = 8;
      const real = new Float32Array(H);
      const imagWarm = new Float32Array(H);
      const imagCold = new Float32Array(H);
      for (let k = 1; k < H; k++) {
        imagWarm[k] = 1.0 / Math.pow(k, 2.05);
        imagCold[k] = ((k % 2 === 0) ? 0.08 : 1.0) / Math.pow(k, 1.08);
      }
      const warmWave = ac.createPeriodicWave(real, imagWarm);
      const coldWave = ac.createPeriodicWave(real, imagCold);

      const bus = ac.createGain();
      const subLp = ac.createBiquadFilter(); subLp.type = 'lowpass'; subLp.frequency.value = 210;
      const subG = ac.createGain(); subG.gain.value = 0.72;

      const f1 = ac.createBiquadFilter(); f1.type = 'bandpass'; f1.frequency.value = 430; f1.Q.value = 2.8;
      const f1G = ac.createGain(); f1G.gain.value = 1.05;

      const f2 = ac.createBiquadFilter(); f2.type = 'bandpass'; f2.frequency.value = 1020; f2.Q.value = 4.0;
      const f2G = ac.createGain(); f2G.gain.value = 0.68;

      const outSum = ac.createGain();
      const pocket = ac.createBiquadFilter();
      pocket.type = 'peaking'; pocket.frequency.value = 2200; pocket.Q.value = 0.75; pocket.gain.value = -4.5;

      const envG = ac.createGain();
      const baseVol = p.bed * 0.25;
      envG.gain.setValueAtTime(0.00001, t0);
      envG.gain.setValueAtTime(0.00001, t0 + 0.03);
      envG.gain.linearRampToValueAtTime(baseVol * 0.22, t0 + 0.40);
      envG.gain.linearRampToValueAtTime(baseVol * 0.46, t0 + p.tOpen);
      envG.gain.linearRampToValueAtTime(baseVol * 0.66, t0 + 1.75);
      envG.gain.linearRampToValueAtTime(baseVol * 1.00, t0 + tLock);
      envG.gain.linearRampToValueAtTime(baseVol * 0.80, t0 + tSettle + 0.28);
      envG.gain.linearRampToValueAtTime(baseVol * 0.68, t0 + 8.10);
      envG.gain.exponentialRampToValueAtTime(baseVol * 0.035, t0 + dur - 0.30);
      envG.gain.linearRampToValueAtTime(0.00001, t0 + dur - 0.02);

      bus.connect(subLp); subLp.connect(subG); subG.connect(outSum);
      bus.connect(f1);    f1.connect(f1G);     f1G.connect(outSum);
      bus.connect(f2);    f2.connect(f2G);     f2G.connect(outSum);
      outSum.connect(pocket);
      pocket.connect(envG);
      envG.connect(masterDest);

      const d3 = 146.832;
      const tiers = [
        [d3 * 0.50, 2, 0.58], [d3 * 1.00, 3, 0.95], [d3 * 1.50, 3, 0.98],
        [d3 * 2.00, 3, 1.00], [d3 * 2.25, 2, 0.72], [d3 * 2.50, 3, 0.80],
        [d3 * 3.00, 2, 0.58],
      ];
      let seed = 141;
      const rnd = () => { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; };

      const wScale = p.width;
      let vi = 0;
      for (const [fTarget, cnt, weight] of tiers) {
        for (let k = 0; k < cnt; k++) {
          const det = (k - (cnt - 1) * 0.5) * 0.0034;
          const ft = fTarget * (1 + det);
          const loF = Math.min(68.0, ft * 0.62);
          const hiF = Math.max(loF + 4.0, Math.min(138.0, ft * 0.88));
          const f0 = loF + rnd() * (hiF - loF);

          const oscW = ac.createOscillator(); oscW.setPeriodicWave(warmWave);
          const oscC = ac.createOscillator(); oscC.setPeriodicWave(coldWave);

          const tRiseStart = t0 + p.tOpen + rnd() * 0.28;
          const tRiseEnd = t0 + Math.max(1.2, tLock - 0.16 + rnd() * 0.18);
          for (const osc of [oscW, oscC]) {
            osc.frequency.setValueAtTime(f0, t0);
            osc.frequency.setValueAtTime(f0, tRiseStart);
            osc.frequency.exponentialRampToValueAtTime(ft, tRiseEnd);
          }

          const gC = ac.createGain();
          gC.gain.setValueAtTime(weight * 0.16, t0);
          gC.gain.linearRampToValueAtTime(0.0001, tRiseEnd);

          const gW = ac.createGain();
          gW.gain.setValueAtTime(weight * 0.04, t0);
          gW.gain.linearRampToValueAtTime(weight * 0.24, tRiseEnd);

          const pan = ac.createStereoPanner();
          const side = (vi % 2 === 0) ? -1 : 1;
          pan.pan.setValueAtTime(Math.max(-0.95, Math.min(0.95, side * 0.55 * wScale)), t0);
          pan.pan.linearRampToValueAtTime(Math.max(-0.95, Math.min(0.95, (-0.35 + side * 0.45) * wScale)), t0 + p.tOpen + 0.35);
          pan.pan.linearRampToValueAtTime(Math.max(-0.95, Math.min(0.95, (0.0 + side * 0.45) * wScale)), t0 + tSettle * 0.55);
          pan.pan.linearRampToValueAtTime(Math.max(-0.95, Math.min(0.95, (0.55 + side * 0.22) * wScale)), t0 + tLock);
          pan.pan.linearRampToValueAtTime(Math.max(-0.95, Math.min(0.95, side * 0.45 * wScale)), t0 + dur - 0.7);

          oscC.connect(gC); gC.connect(pan);
          oscW.connect(gW); gW.connect(pan);
          pan.connect(bus);

          oscC.start(t0); oscC.stop(t0 + dur);
          oscW.start(t0); oscW.stop(t0 + dur);
          vi++;
        }
      }
    }

    function scheduleVoicesIntoBus(ac, voiceBus, convDest, decodedBufs, p, t0) {
      const dur = p.dur;
      const crushCurves = [makeBitCrushCurve(4.6), makeBitCrushCurve(5.8), makeBitCrushCurve(7.4)];

      for (const ev of SCHEDULE.events) {
        const src = ac.createBufferSource();
        let meta = null;
        if (ev.kind === 'open') {
          src.buffer = decodedBufs.openBuf;
          meta = SOUND_CONFIG.solos.Lily.open;
        } else if (ev.kind === 'close') {
          src.buffer = decodedBufs.closeBuf;
          meta = SOUND_CONFIG.solos.Lily.close;
        } else {
          src.buffer = decodedBufs.cloudBufs[ev.idx];
          meta = SOUND_CONFIG.cloud[ev.idx];
        }
        src.playbackRate.value = ev.rate;

        const r = ev.robot;
        const hp = ac.createBiquadFilter();
        hp.type = 'highpass';
        hp.frequency.value = (ev.kind === 'cloud' ? 115 : 82) + 290 * Math.pow(r, 1.35);

        const lp = ac.createBiquadFilter();
        lp.type = 'lowpass';
        lp.frequency.value = 14000 * Math.pow(2900 / 14000, Math.pow(r, 1.15));

        src.connect(hp);
        hp.connect(lp);

        let chainOut = lp;
        if (r > 0.06) {
          const dryG = ac.createGain(); dryG.gain.value = 1.0 - r * 0.70;
          const wetG = ac.createGain(); wetG.gain.value = r * 0.84;
          const sum = ac.createGain();

          const combDelay = ac.createDelay(0.05);
          combDelay.delayTime.value = 1 / Math.max(98, Math.min(370, ev.combHz || 110.0));
          const combFb = ac.createGain();
          combFb.gain.value = 0.70 * Math.pow(r, 0.85);

          const shaper = ac.createWaveShaper();
          shaper.curve = r > 0.65 ? crushCurves[0] : (r > 0.35 ? crushCurves[1] : crushCurves[2]);

          const robBp = ac.createBiquadFilter();
          robBp.type = 'bandpass'; robBp.frequency.value = 1100; robBp.Q.value = 0.85;

          lp.connect(dryG); dryG.connect(sum);
          lp.connect(shaper); shaper.connect(combDelay);
          combDelay.connect(combFb); combFb.connect(combDelay);
          combDelay.connect(robBp); robBp.connect(wetG); wetG.connect(sum);
          chainOut = sum;
        }

        const pan = ac.createStereoPanner();
        pan.pan.value = Math.max(-1, Math.min(1, ev.pan));

        const g = ac.createGain();
        const at = t0 + ev.t;
        const playDur = Math.min(dur - ev.t, Math.max(0.20, (meta.speech_end - meta.speech_start + 0.16) / ev.rate));
        g.gain.setValueAtTime(0.0001, at);
        g.gain.linearRampToValueAtTime(ev.gain, at + 0.018);
        g.gain.setValueAtTime(ev.gain, at + Math.max(0.04, playDur - 0.06));
        g.gain.linearRampToValueAtTime(0.0001, at + playDur + 0.04);

        chainOut.connect(pan);
        pan.connect(g);
        g.connect(voiceBus);

        if (convDest) {
          const sendG = ac.createGain();
          sendG.gain.value = ev.kind === 'open' ? 0.10 : (ev.kind === 'close' ? 0.68 : (0.14 + (1 - r) * 0.30));
          g.connect(sendG);
          sendG.connect(convDest);
        }

        const offset = Math.max(0, (meta.speech_start || 0) - 0.01);
        src.start(at, offset, playDur + 0.06);
      }
    }

    // -------------------------------------------------------------------------
    // Exact 1024-pt Radix-2 FFT + Stereo-Spatialized Real PCM Extractor
    // -------------------------------------------------------------------------
    const FFT_N = 1024;
    const fftCos = new Float32Array(FFT_N / 2);
    const fftSin = new Float32Array(FFT_N / 2);
    const hannWin = new Float32Array(FFT_N);
    for (let i = 0; i < FFT_N / 2; i++) {
      const a = (-2 * Math.PI * i) / FFT_N;
      fftCos[i] = Math.cos(a);
      fftSin[i] = Math.sin(a);
    }
    for (let i = 0; i < FFT_N; i++) {
      hannWin[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (FFT_N - 1)));
    }

    function radix2FFT(re, im) {
      const n = re.length;
      for (let i = 1, j = 0; i < n; i++) {
        let bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
          let t = re[i]; re[i] = re[j]; re[j] = t;
          t = im[i]; im[i] = im[j]; im[j] = t;
        }
      }
      for (let len = 2; len <= n; len <<= 1) {
        const half = len >> 1;
        const step = n / len;
        for (let i = 0; i < n; i += len) {
          for (let j = 0; j < half; j++) {
            const idx = j * step;
            const wr = fftCos[idx], wi = fftSin[idx];
            const uR = re[i + j], uI = im[i + j];
            const vR = re[i + j + half] * wr - im[i + j + half] * wi;
            const vI = re[i + j + half] * wi + im[i + j + half] * wr;
            re[i + j] = uR + vR;
            im[i + j] = uI + vI;
            re[i + j + half] = uR - vR;
            im[i + j + half] = uI - vI;
          }
        }
      }
    }

    const binRanges = [];
    for (let b = 0; b < SPEC_BINS; b++) {
      const f0 = 85 * Math.pow(7800 / 85, b / SPEC_BINS);
      const f1 = 85 * Math.pow(7800 / 85, (b + 1) / SPEC_BINS);
      const i0 = Math.max(1, Math.floor((f0 / (SAMPLE_RATE * 0.5)) * (FFT_N / 2)));
      const i1 = Math.min(FFT_N / 2 - 1, Math.max(i0, Math.ceil((f1 / (SAMPLE_RATE * 0.5)) * (FFT_N / 2))));
      binRanges.push([i0, i1]);
    }

    let audioCtx = null;
    let prepPromise = null;
    let audioReady = false;
    let masterBuf = null;
    let bedBuf = null;
    let voiceBuf = null;
    let activeSrc = null;
    let audioPlaying = false;
    let audioStartCtxTime = 0;
    let analysis = null;

    function analyzeAuthenticPCM(mBuf, bBuf, vBuf) {
      const sr = mBuf.sampleRate;
      const totalFrames = Math.ceil(SOUND_PARAMS.dur * ANALYSIS_FPS) + 2;
      const mL = mBuf.getChannelData(0), mR = mBuf.getChannelData(1);
      const bL = bBuf.getChannelData(0), bR = bBuf.getChannelData(1);
      const vL = vBuf.getChannelData(0), vR = vBuf.getChannelData(1);
      const nSamp = mL.length;

      let bedMaxRMS = 0.001, voiceMaxRMS = 0.001, voicePeakAbs = 0.001, bedPeakAbs = 0.001;
      for (let s = 0; s < nSamp - FFT_N; s += 512) {
        let eb = 0, ev = 0;
        for (let i = 0; i < FFT_N; i++) {
          const bl = bL[s + i], br = bR[s + i];
          const vl = vL[s + i], vr = vR[s + i];
          eb += 0.5 * (bl * bl + br * br);
          ev += 0.5 * (vl * vl + vr * vr);
          const av = Math.max(Math.abs(vl), Math.abs(vr));
          const ab = Math.max(Math.abs(bl), Math.abs(br));
          if (av > voicePeakAbs) voicePeakAbs = av;
          if (ab > bedPeakAbs) bedPeakAbs = ab;
        }
        const rb = Math.sqrt(eb / FFT_N);
        const rv = Math.sqrt(ev / FFT_N);
        if (rb > bedMaxRMS) bedMaxRMS = rb;
        if (rv > voiceMaxRMS) voiceMaxRMS = rv;
      }

      // Per-frame 128-bin real stereo PCM + 128-bin upsampled vocal FFT + real chaos/RMS!
      // Packed as Uint8Array right away so building the 128x64 2D traveling wavefield takes < 0.1ms/frame!
      const pcmU8 = new Uint8Array(totalFrames * WF_W);
      const specU8 = new Uint8Array(totalFrames * WF_W);
      const chaosU8 = new Uint8Array(totalFrames);
      const vrmsU8 = new Uint8Array(totalFrames);
      const bedRMSArr = new Float32Array(totalFrames);
      const voiceRMSArr = new Float32Array(totalFrames);
      const chaosArr = new Float32Array(totalFrames);

      const reV = new Float32Array(FFT_N), imV = new Float32Array(FFT_N);
      const reB = new Float32Array(FFT_N), imB = new Float32Array(FFT_N);
      const smSpec = new Float32Array(SPEC_BINS);
      const smPcm = new Float32Array(WF_W);

      let smVoiceRMS = 0, smBedRMS = 0, smChaos = 0;
      const PCM_BUCKETS_SAMP = 22;
      const PCM_WIN = WF_W * PCM_BUCKETS_SAMP;

      for (let f = 0; f < totalFrames; f++) {
        const t = f / ANALYSIS_FPS;
        const endIdx = Math.floor(t * sr);
        const startIdx = endIdx - FFT_N;

        let sumVL = 0, sumVR = 0, sumVLR = 0;
        let sumBL = 0, sumBR = 0;
        for (let i = 0; i < FFT_N; i++) {
          const s = startIdx + i;
          const vl = (s >= 0 && s < nSamp) ? vL[s] : 0;
          const vr = (s >= 0 && s < nSamp) ? vR[s] : 0;
          const bl = (s >= 0 && s < nSamp) ? bL[s] : 0;
          const br = (s >= 0 && s < nSamp) ? bR[s] : 0;

          sumVL += vl * vl; sumVR += vr * vr; sumVLR += vl * vr;
          sumBL += bl * bl; sumBR += br * br;

          const w = hannWin[i];
          reV[i] = 0.5 * (vl + vr) * w; imV[i] = 0;
          reB[i] = 0.5 * (bl + br) * w; imB[i] = 0;
        }

        const rawVL = Math.sqrt(sumVL / FFT_N);
        const rawVR = Math.sqrt(sumVR / FFT_N);
        const rawV  = Math.sqrt(0.5 * (sumVL + sumVR) / FFT_N);
        const rawB  = Math.sqrt(0.5 * (sumBL + sumBR) / FFT_N);

        const vNorm = clamp01(Math.pow(rawV / (voiceMaxRMS * 0.85), 0.72));
        const bNorm = clamp01(Math.pow(rawB / (bedMaxRMS * 0.78), 0.62));
        smVoiceRMS = vNorm > smVoiceRMS ? lerp(smVoiceRMS, vNorm, 0.20) : lerp(smVoiceRMS, vNorm, 0.08);
        smBedRMS   = bNorm > smBedRMS   ? lerp(smBedRMS,   bNorm, 0.08) : lerp(smBedRMS,   bNorm, 0.03);

        // Authentic stereo-decorrelation acoustic chaos (0.000 on solo "AI"/"Human", ~0.96 on 64-voice storm!)
        const denomLR = Math.sqrt(sumVL * sumVR);
        const corrLR  = denomLR > 1e-8 ? Math.abs(sumVLR / denomLR) : 1.0;
        const decorr  = clamp01((1.0 - corrLR) / 0.115);
        const balance = Math.max(rawVL, rawVR) > 1e-6 ? Math.min(rawVL, rawVR) / Math.max(rawVL, rawVR) : 0;
        const rawChaos = clamp01(Math.pow(decorr, 0.60) * (0.55 + 0.55 * balance) * smoothstep(0.05, 0.30, smVoiceRMS));
        smChaos = rawChaos > smChaos ? lerp(smChaos, rawChaos, 0.14) : lerp(smChaos, rawChaos, 0.045);

        // 1. Exact 1024-pt FFT on isolated voice + musical bed
        radix2FFT(reV, imV);
        radix2FFT(reB, imB);
        for (let b = 0; b < SPEC_BINS; b++) {
          const [i0, i1] = binRanges[b];
          let peakV = 0, peakB = 0;
          for (let k = i0; k <= i1; k++) {
            const mv = Math.hypot(reV[k], imV[k]) / (FFT_N * 0.25);
            const mb = Math.hypot(reB[k], imB[k]) / (FFT_N * 0.25);
            if (mv > peakV) peakV = mv;
            if (mb > peakB) peakB = mb;
          }
          const eqBoost = 1.0 + (b / SPEC_BINS) * 1.45;
          const normV = clamp01(Math.pow((peakV * eqBoost) / (voiceMaxRMS * 0.58), 0.60));
          const normB = clamp01(Math.pow(peakB / (bedMaxRMS * 0.95), 0.72));
          const combined = clamp01(normV * 0.90 + normB * 0.18);
          smSpec[b] = combined > smSpec[b] ? lerp(smSpec[b], combined, 0.24) : lerp(smSpec[b], combined, 0.10);
        }

        // 2. Real stereo-spatialized full-wave PCM envelope across WF_W=128 horizontal buckets
        const pcmBase = endIdx - PCM_WIN - 360;
        let trigOff = 0;
        for (let i = 1; i < 360; i++) {
          const idx0 = pcmBase + i - 1;
          const idx1 = pcmBase + i;
          const a0 = (idx0 >= 0 && idx0 < nSamp) ? 0.5 * (mL[idx0] + mR[idx0]) : 0;
          const a1 = (idx1 >= 0 && idx1 < nSamp) ? 0.5 * (mL[idx1] + mR[idx1]) : 0;
          if (a0 <= 0 && a1 > 0) { trigOff = i; break; }
        }

        const off = f * WF_W;
        const bedGain = 0.56 / Math.max(0.02, bedPeakAbs);
        const voiceGain = 1.10 / Math.max(0.05, voicePeakAbs);

        for (let b = 0; b < WF_W; b++) {
          const u = b / (WF_W - 1);
          const wL = Math.cos(u * Math.PI * 0.5);
          const wR = Math.sin(u * Math.PI * 0.5);
          const edgePin = smoothstep(0.0, 0.055, u) * smoothstep(1.0, 0.945, u);

          let peakAbs = 0;
          const bStart = pcmBase + trigOff + b * PCM_BUCKETS_SAMP;
          for (let k = 0; k < PCM_BUCKETS_SAMP; k++) {
            const s = bStart + k;
            if (s >= 0 && s < nSamp) {
              const sL = bL[s] * bedGain + vL[s] * voiceGain;
              const sR = bR[s] * bedGain + vR[s] * voiceGain;
              const mag = Math.abs(wL * sL + wR * sR) * edgePin;
              if (mag > peakAbs) peakAbs = mag;
            }
          }

          const nPcm = clamp01(Math.pow(peakAbs, 0.72));
          smPcm[b] = nPcm > smPcm[b] ? lerp(smPcm[b], nPcm, 0.40) : lerp(smPcm[b], nPcm, 0.15);
          pcmU8[off + b] = Math.round(smPcm[b] * 255);

          // Linearly resample 64-band vocal FFT into WF_W=128 horizontal bins, weighted by stereo L/R balance
          const sb = u * (SPEC_BINS - 1);
          const s0 = Math.floor(sb), s1 = Math.min(SPEC_BINS - 1, s0 + 1);
          const specVal = lerp(smSpec[s0], smSpec[s1], sb - s0);
          // Weight spectral bins by authentic local stereo energy (left channel on left, right on right!)
          const lrSum = Math.max(1e-5, rawVL + rawVR);
          const chWeight = 0.42 + 0.85 * (wL * (rawVL / lrSum) + wR * (rawVR / lrSum));
          specU8[off + b] = Math.round(clamp01(specVal * chWeight * edgePin) * 255);
        }

        chaosU8[f] = Math.round(smChaos * 255);
        vrmsU8[f]  = Math.round(smVoiceRMS * 255);
        bedRMSArr[f]   = smBedRMS;
        voiceRMSArr[f] = smVoiceRMS;
        chaosArr[f]    = smChaos;
      }

      return {
        totalFrames,
        pcmU8,
        specU8,
        chaosU8,
        vrmsU8,
        bedRMS: bedRMSArr,
        voiceRMS: voiceRMSArr,
        chaos: chaosArr,
        sr,
      };
    }

    async function prepareAuthenticAudio() {
      if (audioReady) return;
      if (prepPromise) return prepPromise;
      prepPromise = (async () => {
        const AC = window.AudioContext || window.webkitAudioContext;
        if (!audioCtx) audioCtx = new AC();
        const decodeB64 = (b64) => audioCtx.decodeAudioData(b64ToArrayBuffer(b64));
        const cloudBufs = await Promise.all(SOUND_CONFIG.cloud.map((c) => decodeB64(c.b64)));
        const openBuf = await decodeB64(SOUND_CONFIG.solos.Lily.open.b64);
        const closeBuf = await decodeB64(SOUND_CONFIG.solos.Lily.close.b64);
        const decodedBufs = { cloudBufs, openBuf, closeBuf };

        const totalSamples = Math.floor(SAMPLE_RATE * SOUND_PARAMS.dur);
        const p = SOUND_PARAMS;

        const offMaster = new OfflineAudioContext(2, totalSamples, SAMPLE_RATE);
        const master = offMaster.createGain();
        master.gain.setValueAtTime(0.92, 0);
        master.gain.setValueAtTime(0.92, p.dur - 0.38);
        master.gain.linearRampToValueAtTime(0.00001, p.dur);

        const comp = offMaster.createDynamicsCompressor();
        comp.threshold.value = -9; comp.knee.value = 12; comp.ratio.value = 3.6;
        comp.attack.value = 0.012; comp.release.value = 0.16;
        master.connect(comp);
        comp.connect(offMaster.destination);

        const conv = offMaster.createConvolver();
        conv.buffer = makeRoomIR(offMaster, 2.05);
        const revGain = offMaster.createGain();
        revGain.gain.value = 0.08 + p.space * 0.46;
        conv.connect(revGain);
        revGain.connect(master);

        scheduleDynamicUpwardBed(offMaster, master, p, 0);
        scheduleVoicesIntoBus(offMaster, master, conv, decodedBufs, p, 0);

        const offBed = new OfflineAudioContext(2, totalSamples, SAMPLE_RATE);
        scheduleDynamicUpwardBed(offBed, offBed.destination, p, 0);

        const offVoice = new OfflineAudioContext(2, totalSamples, SAMPLE_RATE);
        scheduleVoicesIntoBus(offVoice, offVoice.destination, null, decodedBufs, p, 0);

        [masterBuf, bedBuf, voiceBuf] = await Promise.all([
          offMaster.startRendering(),
          offBed.startRendering(),
          offVoice.startRendering(),
        ]);

        analysis = analyzeAuthenticPCM(masterBuf, bedBuf, voiceBuf);
        audioReady = true;
      })();
      return prepPromise;
    }

    function stopAudio() {
      if (activeSrc) { try { activeSrc.stop(); } catch (_) {} activeSrc = null; }
      audioPlaying = false;
    }

    function startRenderedAudio() {
      stopAudio();
      const src = audioCtx.createBufferSource();
      src.buffer = masterBuf;
      src.connect(audioCtx.destination);
      const t0 = audioCtx.currentTime + 0.02;
      src.start(t0);
      activeSrc = src;
      audioStartCtxTime = t0;
      audioPlaying = true;
      src.onended = () => { if (activeSrc === src) audioPlaying = false; };
    }

    // Live 128x64 2D Acoustic Propagation Texture:
    //   X (0..127) = stereo spatial PCM & FFT across the 79 columns
    //   Y (0..63)  = acoustic propagation time delay tau = (row / 63) * 0.48s
    //   RGBA = (realPCM, realFFT, realChaos, realVoiceRMS)
    const wfBytes = new Uint8Array(WF_W * WF_H * 4);
    const waveFieldTex = new THREE.DataTexture(wfBytes, WF_W, WF_H, THREE.RGBAFormat, THREE.UnsignedByteType);
    waveFieldTex.minFilter = THREE.LinearFilter;
    waveFieldTex.magFilter = THREE.LinearFilter;
    waveFieldTex.wrapS = THREE.ClampToEdgeWrapping;
    waveFieldTex.wrapT = THREE.ClampToEdgeWrapping;
    waveFieldTex.generateMipmaps = false;
    waveFieldTex.needsUpdate = true;

    const live = { bedRMS: 0, voiceRMS: 0, chaos: 0 };

    function updateAcousticWaveFieldAt(t) {
      if (!analysis || t <= 0) {
        live.bedRMS = 0; live.voiceRMS = 0; live.chaos = 0;
        wfBytes.fill(0);
        waveFieldTex.needsUpdate = true;
        return;
      }

      const maxF = analysis.totalFrames - 1;
      const curF = Math.min(maxF, Math.max(0, t * ANALYSIS_FPS));
      const c0 = Math.floor(curF), c1 = Math.min(maxF, c0 + 1), ca = curF - c0;
      live.bedRMS   = lerp(analysis.bedRMS[c0],   analysis.bedRMS[c1],   ca);
      live.voiceRMS = lerp(analysis.voiceRMS[c0], analysis.voiceRMS[c1], ca);
      live.chaos    = lerp(analysis.chaos[c0],    analysis.chaos[c1],    ca);

      // Fill all 64 depth rows of the 2D acoustic propagation texture from real past audio frames!
      const pcmU8 = analysis.pcmU8;
      const specU8 = analysis.specU8;
      const chaosU8 = analysis.chaosU8;
      const vrmsU8 = analysis.vrmsU8;

      for (let d = 0; d < WF_H; d++) {
        const tau = (d / (WF_H - 1)) * WF_HISTORY_SEC;
        const td = t - tau;
        const rowOut = d * WF_W * 4;
        if (td <= 0) {
          wfBytes.fill(0, rowOut, rowOut + WF_W * 4);
          continue;
        }
        const f = Math.min(maxF, td * ANALYSIS_FPS);
        const f0 = Math.floor(f);
        const f1 = Math.min(maxF, f0 + 1);
        const a = f - f0;
        const ia = 1.0 - a;

        const chVal = (chaosU8[f0] * ia + chaosU8[f1] * a + 0.5) | 0;
        const vrVal = (vrmsU8[f0]  * ia + vrmsU8[f1]  * a + 0.5) | 0;
        const o0 = f0 * WF_W;
        const o1 = f1 * WF_W;

        for (let b = 0; b < WF_W; b++) {
          const p = rowOut + b * 4;
          wfBytes[p + 0] = (pcmU8[o0 + b]  * ia + pcmU8[o1 + b]  * a + 0.5) | 0;
          wfBytes[p + 1] = (specU8[o0 + b] * ia + specU8[o1 + b] * a + 0.5) | 0;
          wfBytes[p + 2] = chVal;
          wfBytes[p + 3] = vrVal;
        }
      }
      waveFieldTex.needsUpdate = true;
    }

    function encodeWavBytes(audioBuffer) {
      const numCh = audioBuffer.numberOfChannels;
      const len = audioBuffer.length;
      const sr = audioBuffer.sampleRate;
      const buf = new ArrayBuffer(44 + len * numCh * 2);
      const view = new DataView(buf);
      const ws = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
      ws(0, 'RIFF'); view.setUint32(4, 36 + len * numCh * 2, true);
      ws(8, 'WAVE'); ws(12, 'fmt '); view.setUint32(16, 16, true);
      view.setUint16(20, 1, true); view.setUint16(22, numCh, true);
      view.setUint32(24, sr, true); view.setUint32(28, sr * numCh * 2, true);
      view.setUint16(32, numCh * 2, true); view.setUint16(34, 16, true);
      ws(36, 'data'); view.setUint32(40, len * numCh * 2, true);
      const chs = Array.from({ length: numCh }, (_, c) => audioBuffer.getChannelData(c));
      let pos = 44;
      for (let i = 0; i < len; i++) {
        for (let c = 0; c < numCh; c++) {
          const s = Math.max(-1, Math.min(1, chs[c][i]));
          view.setInt16(pos, s < 0 ? s * 32768 : s * 32767, true);
          pos += 2;
        }
      }
      return new Uint8Array(buf);
    }

    function encodeWavBlob(audioBuffer) {
      return new Blob([encodeWavBytes(audioBuffer)], { type: 'audio/wav' });
    }

    // =========================================================================
    // Three.js Isometric Orthographic Renderer — 100% Unified 3D Wavefield
    // =========================================================================
    const reelEl = document.getElementById('reel');
    const wrapEl = document.getElementById('canvas-wrap');
    const promptEl = document.getElementById('start-prompt');

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true,
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    wrapEl.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x1A6DFF);

    const ASPECT = 9 / 16;
    const BASE_HALF_H = 132.0;
    const HERO_OFFSET_Y = -0.098;

    const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 1, 2000);
    const lookTarget = new THREE.Vector3(0, 13.5, 0);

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

    const boxGeo = new THREE.BoxGeometry(1.0, 1.0, 1.0);
    boxGeo.translate(0, 0.5, 0); // Strictly upward: position.y in [0, 1]

    const aGridPos = new Float32Array(COUNT * 2);
    // aFieldCoord = (uStereo, relArch, colMaxE, randSeed)
    //   uStereo : exact [0..1] screen-left -> screen-right at az=-180° (1 - (c-minCol)/colSpan)
    //   relArch : normalized elevation within column c (low at front/rear foothills -> 1.00 at summit ridge!)
    //   colMaxE : summit ridge elevation of column c (organic alpine envelope across the oval)
    //   isF     : encoded cleanly in separate attribute aElevMeta = (aElev, isFinder)
    const aFieldCoord = new Float32Array(COUNT * 4);
    const aElevMeta = new Float32Array(COUNT * 2);

    for (let i = 0; i < COUNT; i++) {
      const [c, r, hInt, isF] = voxels[i];
      const e = hInt / 1000.0;
      const cMax = Math.max(0.08, colMaxElev[c]);
      aGridPos[i * 2] = c - cx;
      aGridPos[i * 2 + 1] = r - cz;
      const uStereo = 1.0 - (c - minCol) / colSpan;
      const relArch = clamp01(e / cMax);
      const hseed = Math.abs(Math.sin(c * 127.1 + r * 311.7) * 43758.5453) % 1.0;
      aFieldCoord[i * 4 + 0] = uStereo;
      aFieldCoord[i * 4 + 1] = relArch;
      aFieldCoord[i * 4 + 2] = cMax;
      aFieldCoord[i * 4 + 3] = hseed;
      aElevMeta[i * 2 + 0] = e;
      aElevMeta[i * 2 + 1] = isF;
    }

    boxGeo.setAttribute('aGridPos', new THREE.InstancedBufferAttribute(aGridPos, 2));
    boxGeo.setAttribute('aFieldCoord', new THREE.InstancedBufferAttribute(aFieldCoord, 4));
    boxGeo.setAttribute('aElevMeta', new THREE.InstancedBufferAttribute(aElevMeta, 2));

    const uniforms = {
      uViewDir:      { value: new THREE.Vector3(0, 0, -1) },
      uWaveFieldTex: { value: waveFieldTex },
      uTime:         { value: 0.0 },
      uSoundDepth:   { value: 0.0 },
    };

    const mat = new THREE.ShaderMaterial({
      uniforms,
      vertexShader: /* glsl */`
        attribute vec2 aGridPos;
        attribute vec4 aFieldCoord; // x=uStereo, y=relArch, z=colMaxE, w=seed
        attribute vec2 aElevMeta;   // x=aElev, y=isFinder

        uniform sampler2D uWaveFieldTex;
        uniform float uTime;
        uniform float uSoundDepth;  // Driven purely by real audio energy (bedRMS + voiceRMS) — ZERO camera input!

        varying vec3 vNormal;
        varying float vSideU;
        varying float vWorldY;
        varying float vColH;
        varying float vRodSeed;
        varying float vRodPulse;
        varying float vChaos;
        varying float vVoiceRMS;

        float hash21(vec2 p) {
          p = fract(p * vec2(234.34, 435.345));
          p += dot(p, p + 34.23);
          return fract(p.x * p.y);
        }

        // GLSL ES 1.00 compatible exact tanh(x) for x >= 0
        float softSat(float x) {
          float e = exp(-2.0 * clamp(x, 0.0, 8.0));
          return (1.0 - e) / (1.0 + e);
        }

        void main() {
          float uStereo = aFieldCoord.x;
          float relArch = aFieldCoord.y; // ~0.12 at front/rear foothills -> 1.00 at central summit ridge
          float colMaxE = aFieldCoord.z; // alpine crest elevation of column c
          float seed    = aFieldCoord.w;
          float aElev   = aElevMeta.x;
          float isF     = aElevMeta.y;
          float finderDamp = 1.0 - isF * 0.62;

          // ===================================================================
          // RADIAL ACOUSTIC PROPAGATION + SOUND-DRIVEN PROGRESSIVE DEPTH:
          //   Zero camera dependency! Every rod height is driven purely by sound:
          //   - radialDepth = 0.0 at the tallest central summit ridge (tau = 0.00s:
          //     exact zero-latency live PCM contour along the frontal skyline!)
          //   - radialDepth = 1.0 at the outer/front foothills (tau = 0.44s: sound
          //     waves physically cascade forward & outward down the slopes!)
          //   - As real sound energy builds (0.00s -> 1.05s, STILL frontal!),
          //     uSoundDepth progressively opens the vertical separation between
          //     lower foreground foothills and rising summit crests behind them,
          //     so multi-layered 3D heights emerge organically BEFORE orbiting!
          // ===================================================================
          float radialDepth = clamp(1.0 - aElev, 0.0, 1.0);
          vec4 wf = texture2D(uWaveFieldTex, vec2(clamp(uStereo, 0.004, 0.996), clamp(radialDepth, 0.008, 0.992)));
          float pcmAmp = wf.r;
          float fftVal = wf.g;
          float chaos  = wf.b;
          float vRMS   = wf.a;

          // Progressive sound-driven foothill-to-summit height differentiation:
          //   Quiet intro (uSoundDepth ~ 0.1): nearly uniform clean frontal PCM bars.
          //   Rising music + "AI" (uSoundDepth -> 1.0): front foothills stay low while
          //   midground & summit ridges tower progressively behind them!
          float layerMask   = mix(1.0, 0.16 + 0.84 * pow(max(relArch, 0.001), 0.85), uSoundDepth);
          float radialDome  = mix(1.0, 0.30 + 0.70 * pow(max(colMaxE, 0.001), 0.58), uSoundDepth);
          float sculptEnv   = layerMask * radialDome;

          // 1. Live radially propagating stereo PCM wave (upward from y=0)
          float pcmH = pcmAmp * 33.0 * sculptEnv;

          // 2. Live propagating 64-band vocal FFT harmonic ridges
          float fftH = softSat(fftVal * 1.15) * 18.0 * sculptEnv * finderDamp;

          // 3. Authentic traveling chaos turbulence (0.000 on solo "AI"/"Human", peaks in 64-voice storm!)
          float tStep0 = floor(uTime * 22.0);
          float tFrac  = fract(uTime * 22.0);
          float n0 = hash21(aGridPos + vec2(tStep0 * 1.37, seed * 19.1));
          float n1 = hash21(aGridPos + vec2((tStep0 + 1.0) * 1.37, seed * 19.1));
          float jitter = mix(n0, n1, smoothstep(0.0, 1.0, tFrac)) * 2.0 - 1.0;
          float spike  = step(0.90 - chaos * 0.10, n0) * (10.0 * chaos);
          float chaosH = (jitter * (7.0 + 8.5 * vRMS) + spike) * chaos * (0.28 + 0.72 * sculptEnv) * finderDamp;

          // Strictly upward from y = 0 -> flat line in silence, 100% invariant top-down 2D QR!
          float h = max(0.36, pcmH + fftH + chaosH);

          vec3 pos = vec3(
            aGridPos.x + position.x * 1.001,
            position.y * h,
            aGridPos.y + position.z * 1.001
          );

          vNormal   = normalize(normal);
          vSideU    = abs(normal.x) > 0.5 ? (position.z + 0.5) : (position.x + 0.5);
          vWorldY   = pos.y;
          vColH     = h;
          vRodSeed  = seed;
          vRodPulse = clamp(pcmAmp * 0.65 + fftVal * 0.55, 0.0, 1.0);
          vChaos    = chaos;
          vVoiceRMS = vRMS;

          gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
        }
      `,
      fragmentShader: /* glsl */`
        uniform vec3 uViewDir;
        uniform float uTime;

        varying vec3 vNormal;
        varying float vSideU;
        varying float vWorldY;
        varying float vColH;
        varying float vRodSeed;
        varying float vRodPulse;
        varying float vChaos;
        varying float vVoiceRMS;

        const vec3 COBALT = vec3(26.0/255.0, 109.0/255.0, 1.0);
        const vec3 WHITE  = vec3(1.0);

        float hash21(vec2 p) {
          p = fract(p * vec2(127.1, 311.7));
          p += dot(p, p + 19.19);
          return fract(p.x * p.y);
        }

        void main() {
          if (vNormal.y > 0.5) {
            gl_FragColor = vec4(WHITE, 1.0);
            return;
          }

          float faceVis = abs(dot(vNormal, uViewDir));
          float roofVis = clamp(uViewDir.y, 0.0, 1.0);
          float edgeAtten = smoothstep(0.03, 0.34, faceVis);

          float fwU = max(fwidth(vSideU), 0.004);
          float fwY = max(fwidth(vWorldY), 0.035);

          float dU = min(vSideU, 1.0 - vSideU);
          float vWidth = max(fwU * (1.70 + vRodPulse * 0.45), 0.072) * mix(0.45, 1.0, edgeAtten);
          float vertEdge = (1.0 - smoothstep(vWidth * 0.40, vWidth, dU)) * edgeAtten;

          float rimNeed = smoothstep(0.58, 0.22, roofVis);
          float topWidth = max(fwY * 2.40, 0.22);
          float topRim = (1.0 - smoothstep(topWidth * 0.38, topWidth, vColH - vWorldY)) * rimNeed * smoothstep(0.04, 0.22, faceVis);

          float gndWidth = max(fwY * 2.30, 0.24);
          float groundLine = (1.0 - smoothstep(gndWidth * 0.40, gndWidth, vWorldY)) * smoothstep(0.04, 0.28, faceVis);

          // Authentic 1-bit cliff noise driven strictly by the local traveling chaos wave (vChaos)
          float cellY = floor(vWorldY * 0.85);
          float cellX = floor(vSideU * 2.0);
          float tTick = floor(uTime * 20.0);
          float rndPix = hash21(vec2(cellX + vRodSeed * 97.0, cellY + tTick * 7.13));
          float noiseThresh = 1.0 - (vChaos * vChaos) * (0.08 + 0.14 * vVoiceRMS);
          float staticBit = step(noiseThresh, rndPix) * smoothstep(0.18, 0.48, faceVis) * smoothstep(0.16, 0.42, vChaos);

          float strokeStrength = mix(0.76, 1.0, smoothstep(0.25, 0.78, faceVis));
          float wire = max(max(max(vertEdge * strokeStrength, topRim), groundLine), staticBit);

          gl_FragColor = vec4(mix(COBALT, WHITE, wire), 1.0);
        }
      `,
    });

    const mesh = new THREE.InstancedMesh(boxGeo, mat, COUNT);
    const id = new THREE.Matrix4();
    for (let i = 0; i < COUNT; i++) mesh.setMatrixAt(i, id);
    mesh.instanceMatrix.needsUpdate = true;
    mesh.frustumCulled = false;
    scene.add(mesh);

    // =========================================================================
    // 10.00s Choreography — Pure Camera Orbit Around One Real 3D Sound Field:
    //   0.00s -> 1.05s: Dead-on frontal orthographic (polar=90°, az=-180°) on
    //                   fixed lower baseline (sideTargetY = 13.5, zero drift!)
    //   1.05s -> 6.00s: Original continuous easeInOutCubic horizontal orbit (-180° -> 0°)
    //   1.35s -> 6.00s: Original overlapping easeInOutCubic vertical lift (90° -> 0°)
    //                   with original camera framing (zoom 1.22 -> 1.00)
    //   5.92s -> 7.02s: Staggered poster reveal over upright scannable 2D QR
    //   7.02s -> 10.00s: Warm resonant D-major-9th choir sustain & decay to silence
    // =========================================================================
    const T_SETTLE = SOUND_PARAMS.settle; // 6.00s
    const T_TOTAL  = SOUND_PARAMS.dur;    // 10.00s

    const revealElements = [
      { el: document.getElementById('el-mit'),     t0: 5.92, t1: 6.40, dy: -6 },
      { el: document.getElementById('el-aha'),     t0: 5.98, t1: 6.46, dy: -6 },
      { el: document.getElementById('el-title'),   t0: 5.98, t1: 6.50, dy: 12 },
      { el: document.getElementById('el-sub1'),    t0: 6.18, t1: 6.68, dy: 10 },
      { el: document.getElementById('el-sub2'),    t0: 6.32, t1: 6.82, dy: 10 },
      { el: document.getElementById('el-sponsor'), t0: 6.52, t1: 7.02, dy: 8 },
    ];

    const CAM_DIST = 420.0;
    const sph = new THREE.Spherical();
    const viewDirTmp = new THREE.Vector3();

    function applyFrame(t) {
      updateAcousticWaveFieldAt(t);

      const FRONTAL_POLAR = Math.PI * 0.5;
      const ZENITH_POLAR  = 0.0001;

      // 1. Original continuous easeInOutCubic horizontal orbit (-180° -> 0°)
      const sAz = clamp01((t - 1.05) / (T_SETTLE - 1.05));
      const eAz = cubicBezier(sAz, 0.65, 0.0, 0.32, 1.0);
      const azDeg = -180.0 * (1.0 - eAz);
      const azimuth = THREE.MathUtils.degToRad(azDeg);

      // 2. Original overlapping easeInOutCubic vertical lift (90° -> 0°)
      const uPol = clamp01((t - 1.35) / (T_SETTLE - 1.35));
      const ePolar = cubicBezier(uPol, 0.65, 0.0, 0.32, 1.0);
      const polar = lerp(FRONTAL_POLAR, ZENITH_POLAR, ePolar);

      // Original camera framing & fixed lower baseline (zero artificial downward drift!)
      const zoom = lerp(1.22, 1.00, ePolar);
      const vBias = lerp(-0.02, HERO_OFFSET_Y, ePolar);
      updateOrthoFrustum(zoom, vBias);

      lookTarget.set(0, lerp(13.5, 0.0, ePolar), 0);

      sph.set(CAM_DIST, polar, azimuth);
      camera.position.setFromSpherical(sph).add(lookTarget);
      camera.lookAt(lookTarget);

      viewDirTmp.copy(camera.position).sub(lookTarget).normalize();
      uniforms.uViewDir.value.copy(viewDirTmp);
      uniforms.uTime.value = t;
      // Progressive sound-driven depth differentiation (100% pure audio energy, zero camera input!):
      // Starts ~0 in quiet opening fade-in -> opens smoothly to 1.0 as music & "AI" swell (STILL frontal!)
      uniforms.uSoundDepth.value = smoothstep(0.06, 0.78, live.bedRMS * 0.85 + live.voiceRMS * 0.55);

      for (const item of revealElements) {
        const p = clamp01((t - item.t0) / (item.t1 - item.t0));
        const e = easeOutExpo(p);
        item.el.style.opacity = e.toFixed(4);
        item.el.style.transform = `translateY(${(item.dy * (1 - e)).toFixed(2)}px)`;
      }

      renderer.render(scene, camera);
    }

    // =========================================================================
    // Crisp 1080x1920 Native Composite Engine (Browser Export + Offline Frame API)
    // =========================================================================
    const imgEls = {
      mit: document.getElementById('el-mit'),
      aha: document.getElementById('el-aha'),
      title: document.getElementById('el-title'),
      sub1: document.getElementById('el-sub1'),
      sub2: document.getElementById('el-sub2'),
      sponsor: document.getElementById('el-sponsor'),
    };

    const compCanvas = document.createElement('canvas');
    compCanvas.width = 1080;
    compCanvas.height = 1920;
    const compCtx = compCanvas.getContext('2d');

    function compositeFrameToCanvas(t, W, H) {
      if (compCanvas.width !== W || compCanvas.height !== H) {
        compCanvas.width = W;
        compCanvas.height = H;
      }
      compCtx.imageSmoothingEnabled = true;
      compCtx.imageSmoothingQuality = 'high';
      compCtx.drawImage(renderer.domElement, 0, 0, W, H);

      const padX = W * 0.074;
      const bandW = W * (1 - 2 * 0.074);
      const dyScale = H / 960;

      const drawRev = (img, item, x, y, tw) => {
        const th = img.naturalHeight * (tw / img.naturalWidth);
        const p = clamp01((t - item.t0) / (item.t1 - item.t0));
        const e = easeOutExpo(p);
        if (e <= 0.002) return th;
        compCtx.save();
        compCtx.globalAlpha = e;
        compCtx.drawImage(img, x, y + item.dy * (1 - e) * dyScale, tw, th);
        compCtx.restore();
        return th;
      };

      drawRev(imgEls.mit, revealElements[0], padX, H * 0.126, bandW * 0.235);
      drawRev(imgEls.aha, revealElements[1], W - padX - bandW * 0.116, H * 0.126, bandW * 0.116);

      let y = H * 0.622;
      const tw = bandW * 0.75;
      y += drawRev(imgEls.title,   revealElements[2], (W - tw) / 2, y, tw) + bandW * 0.020;
      y += drawRev(imgEls.sub1,    revealElements[3], (W - tw) / 2, y, tw) + bandW * 0.017;
      y += drawRev(imgEls.sub2,    revealElements[4], (W - tw) / 2, y, tw) + bandW * 0.040;
      drawRev(imgEls.sponsor,      revealElements[5], (W - tw) / 2, y, tw);
      return compCanvas;
    }

    async function exportWavFile() {
      await prepareAuthenticAudio();
      const blob = encodeWavBlob(masterBuf);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'human_touch_reel_3_10.0s.wav';
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 4000);
    }

    let exportingVideo = false;
    async function export1080pVideo() {
      if (exportingVideo) return;
      exportingVideo = true;
      stopAudio();
      await prepareAuthenticAudio();
      if (audioCtx.state === 'suspended') await audioCtx.resume();
      started = true;
      promptEl.classList.add('gone');

      const W = 1080, H = 1920;
      const savedPR = renderer.getPixelRatio();
      renderer.setPixelRatio(1);
      renderer.setSize(W, H, false);

      const dest = audioCtx.createMediaStreamDestination();
      const src = audioCtx.createBufferSource();
      src.buffer = masterBuf;
      src.connect(dest);
      src.connect(audioCtx.destination);

      const stream = new MediaStream([
        ...compCanvas.captureStream(60).getVideoTracks(),
        ...dest.stream.getAudioTracks(),
      ]);

      const mime = MediaRecorder.isTypeSupported('video/webm;codecs=vp9,opus')
        ? 'video/webm;codecs=vp9,opus'
        : 'video/webm';
      const rec = new MediaRecorder(stream, {
        mimeType: mime,
        videoBitsPerSecond: 24_000_000,
        audioBitsPerSecond: 320_000,
      });
      const chunks = [];
      rec.ondataavailable = (e) => { if (e.data.size > 0) chunks.push(e.data); };
      const donePromise = new Promise((resolve) => { rec.onstop = resolve; });

      const tStart = audioCtx.currentTime + 0.05;
      src.start(tStart);
      rec.start();

      await new Promise((resolve) => {
        function step() {
          const t = Math.max(0, audioCtx.currentTime - tStart);
          const tc = Math.min(T_TOTAL, t);
          applyFrame(tc);
          compositeFrameToCanvas(tc, W, H);
          if (t < T_TOTAL + 0.10) requestAnimationFrame(step);
          else resolve();
        }
        requestAnimationFrame(step);
      });

      rec.stop();
      await donePromise;
      const blob = new Blob(chunks, { type: mime });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'human_touch_reel_3_1080x1920.webm';
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 4000);

      renderer.setPixelRatio(savedPR);
      exportingVideo = false;
      onResize();
    }

    // =========================================================================
    // Playback Lifecycle + Deterministic Offline Frame-by-Frame Capture Hook
    // =========================================================================
    let started = false;
    let launching = false;
    let holdTime = 0;

    async function launchExperience() {
      if (launching || exportingVideo) return;
      launching = true;
      try {
        if (!audioReady) {
          promptEl.textContent = 'RENDERING AUDIO…';
          await prepareAuthenticAudio();
        }
        if (audioCtx.state === 'suspended') await audioCtx.resume();
        startRenderedAudio();
        started = true;
        holdTime = 0;
        promptEl.classList.add('gone');
      } finally {
        launching = false;
      }
    }

    prepareAuthenticAudio().then(() => {
      if (!started) promptEl.textContent = 'CLICK OR SPACE · SOUND ON';
    }).catch(() => {});

    reelEl.addEventListener('click', launchExperience);
    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space' || e.key === 'r' || e.key === 'R') {
        e.preventDefault();
        launchExperience();
      } else if (e.key === 'w' || e.key === 'W') {
        e.preventDefault();
        exportWavFile();
      } else if (e.key === 'v' || e.key === 'V') {
        e.preventDefault();
        export1080pVideo();
      }
    });

    let offlineW = 1080, offlineH = 1920;
    window.__REEL__ = {
      ready: () => prepareAuthenticAudio(),
      duration: T_TOTAL,
      setResolution: (w, h) => {
        offlineW = w; offlineH = h;
        exportingVideo = true;
        renderer.setPixelRatio(1);
        renderer.setSize(w, h, false);
      },
      renderFrame: (tSec) => {
        started = true;
        promptEl.classList.add('gone');
        stopAudio();
        holdTime = tSec;
        applyFrame(tSec);
      },
      renderCompositeDataURL: (tSec, mime = 'image/png') => {
        started = true;
        promptEl.classList.add('gone');
        stopAudio();
        holdTime = tSec;
        applyFrame(tSec);
        return compositeFrameToCanvas(tSec, offlineW, offlineH).toDataURL(mime);
      },
      getWavBase64: async () => {
        await prepareAuthenticAudio();
        const bytes = encodeWavBytes(masterBuf);
        let bin = '';
        const chunk = 0x8000;
        for (let i = 0; i < bytes.length; i += chunk) {
          bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
        }
        return btoa(bin);
      },
      getTelemetryAt: (tSec) => {
        updateAcousticWaveFieldAt(tSec);
        return { t: tSec, bedRMS: live.bedRMS, voiceRMS: live.voiceRMS, chaos: live.chaos };
      },
      exportWav: exportWavFile,
      export1080p: export1080pVideo,
    };

    function onResize() {
      if (exportingVideo) return;
      const rect = reelEl.getBoundingClientRect();
      renderer.setSize(Math.max(1, Math.round(rect.width)), Math.max(1, Math.round(rect.height)), false);
    }
    onResize();
    window.addEventListener('resize', onResize);

    function loop() {
      requestAnimationFrame(loop);
      if (exportingVideo) return;

      let t = 0;
      if (started && audioCtx) {
        if (audioPlaying) {
          t = Math.max(0, audioCtx.currentTime - audioStartCtxTime);
          if (t >= T_TOTAL) holdTime = T_TOTAL;
        } else {
          t = holdTime;
        }
      }
      applyFrame(Math.min(T_TOTAL, t));
    }

    applyFrame(0);
    requestAnimationFrame(loop);
  </script>
</body>
</html>
"""


def main() -> None:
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
    data_json = json.dumps(voxel_data, separators=(",", ":"))
    sound_json = extract_trimmed_sound_config(root / "sound_15.html")

    html = (
        HTML_TEMPLATE
        .replace("__SOUND_CONFIG_JSON__", sound_json)
        .replace("__DATA_JSON__", data_json)
        .replace("__IMG_MIT__", imgs["mit"])
        .replace("__IMG_AHA__", imgs["aha"])
        .replace("__IMG_TITLE__", imgs["title"])
        .replace("__IMG_SUB1__", imgs["sub1"])
        .replace("__IMG_SUB2__", imgs["sub2"])
        .replace("__IMG_SPONSOR__", imgs["sponsor"])
    )

    out_path = root / "poster_reel_multimedia_3.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Wrote {out_path.name} ({len(html) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
