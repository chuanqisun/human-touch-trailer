"""
Build the two audio-reactive 9:16 Instagram Reel multimedia posters combining
`sound_15.html`'s 64-voice Web Audio engine (locked to the user's exact config)
with our isometric 3D->2D Thumbprint QR sculpture:

  - Pre-renders exact 9.20s 44.1kHz stereo `masterBuf`, `bedBuf`, and `voiceBuf`
    via OfflineAudioContext on load (~220ms) -> locked 60-120 FPS WebGL playback,
    100% authentic real-PCM 1024-pt FFT + stereo-decorrelation chaos analysis
    (zero faked schedule curves!), and deterministic frame-by-frame 1080x1920
    rendering for razor-sharp Instagram Reels export.
  - Music fades in from exact 0.000 at t=0.00s -> 3D diagram starts completely
    FLAT (h = 0.45), blooms smoothly upward purely from the isolated musical
    bed RMS before solo "AI" enters at t=0.75s, with calibrated power-compressed
    and soft-saturated voice histogram heights (zero crazy frame-1 jump!).
  - Accelerated-middle easeInOutCubic overlapping helical sweep aligned directly
    with the authentic 64-voice acoustic chaos peak (~3.50s) -> settles dead-still
    onto the upright scannable 2D QR at t=6.00s as solo "Human" arrives, reveals
    poster logos & titles (5.88s -> 6.98s), and sustains the warm D-major-9th
    vocal-formant bed + cathedral tail through t=9.20s for a satisfying ending.
  - Zero UI fluff (Click / Space / R replays; hidden shortcuts: W = export 9.2s
    lossless WAV, V = render & download sharp 1080x1920 @ 60fps video with audio;
    plus `window.__REEL__` API for deterministic offline frame-by-frame capture).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
import numpy as np
from PIL import Image

from build_poster_reel import extract_alpine_voxels, extract_transparent_crop


def extract_trimmed_sound_config(sound_html_path: Path) -> str:
    txt = sound_html_path.read_text(encoding="utf-8")
    m = re.search(r"const CONFIG = (\{.*?\});", txt)
    assert m, "Could not locate CONFIG in sound_15.html"
    cfg = json.loads(m.group(1))
    trimmed = {
        "structure": cfg["structure"],
        "cloud": cfg["cloud"],
        "solos": {"Lily": cfg["solos"]["Lily"]},
    }
    return json.dumps(trimmed, separators=(",", ":"))


# Exact sound_15.html engine + 3-stem OfflineAudioContext pre-render + Authentic 1024-pt Radix-2 PCM FFT
AUDIO_ENGINE_JS = r"""
    // =========================================================================
    // Sound 15 Web Audio Engine + 100% Authentic Real-PCM 1024-pt FFT Analyzer
    //   Config: 64 unique voices · Mid Focus 54% · Settle 6.0s · End 9.20s
    //   Smooth music fade-in from silence (0.00s -> 0.75s) before solo "AI",
    //   authentic stereo-decorrelation chaos, warm harmonic sustain through 9.20s.
    // =========================================================================
    const SOUND_CONFIG = __SOUND_CONFIG_JSON__;
    const ASCENDING_HZ = [110.0, 123.47, 146.83, 164.81, 183.54, 220.0, 246.94, 293.66, 329.63, 367.08];

    const SOUND_PARAMS = {
      voices: 64,
      dist:   0.54,
      settle: 6.0,
      dur:    9.20,     // Warm musical sustain continues ~2.6s after "Human" ends!
      tOpen:  0.75,     // Music fades in smoothly from 0 -> mountain blooms before "AI" speaks!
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
    const ANALYSIS_FPS = 120; // 8.33ms exact PCM analysis grid (2x 60fps)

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

    function makeRoomIR(ac, rt60 = 1.80) {
      const sr = ac.sampleRate;
      const len = Math.floor(sr * 2.25);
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
      // Smooth fade-in from true silence (0.00001 at t=0.00s -> 0.44 at tOpen=0.75s),
      // swelling to 1.00 at settle lock, sustaining warmly well after "Human" ends
      // through t=7.55s, then decaying smoothly & organically to 9.20s!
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
      envG.gain.linearRampToValueAtTime(baseVol * 0.20, t0 + 0.35);
      envG.gain.linearRampToValueAtTime(baseVol * 0.44, t0 + p.tOpen);
      envG.gain.linearRampToValueAtTime(baseVol * 0.64, t0 + 1.60);
      envG.gain.linearRampToValueAtTime(baseVol * 1.00, t0 + tLock);
      envG.gain.linearRampToValueAtTime(baseVol * 0.80, t0 + tSettle + 0.25);
      envG.gain.linearRampToValueAtTime(baseVol * 0.70, t0 + 7.55);
      envG.gain.exponentialRampToValueAtTime(baseVol * 0.04, t0 + dur - 0.28);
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
          pan.pan.setValueAtTime(-0.75 * wScale, t0);
          pan.pan.linearRampToValueAtTime(Math.max(-0.95, Math.min(0.95, (0.0 + side * 0.45) * wScale)), t0 + tSettle * 0.5);
          pan.pan.linearRampToValueAtTime(Math.max(-0.95, Math.min(0.95, (0.58 + side * 0.22) * wScale)), t0 + tLock);
          // Gently bloom into balanced stereo D-major-9th choir halo after "Human" settles
          pan.pan.linearRampToValueAtTime(Math.max(-0.95, Math.min(0.95, side * 0.42 * wScale)), t0 + dur - 0.6);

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
          sendG.gain.value = ev.kind === 'open' ? 0.10 : (ev.kind === 'close' ? 0.66 : (0.14 + (1 - r) * 0.30));
          g.connect(sendG);
          sendG.connect(convDest);
        }

        const offset = Math.max(0, (meta.speech_start || 0) - 0.01);
        src.start(at, offset, playDur + 0.06);
      }
    }

    // -------------------------------------------------------------------------
    // Exact In-Place Radix-2 FFT (N = 1024) for 100% Authentic Real-PCM Analysis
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

    // Precompute log-spaced vocal bin map (85 Hz .. 7800 Hz across 64 histogram bands)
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

      // Auto-calibrate against true rendered PCM peaks (100% authentic, zero arbitrary hardcoding!)
      let bedMaxRMS = 0.001, voiceMaxRMS = 0.001;
      for (let s = 0; s < nSamp - FFT_N; s += 512) {
        let eb = 0, ev = 0;
        for (let i = 0; i < FFT_N; i++) {
          eb += 0.5 * (bL[s + i] * bL[s + i] + bR[s + i] * bR[s + i]);
          ev += 0.5 * (vL[s + i] * vL[s + i] + vR[s + i] * vR[s + i]);
        }
        const rb = Math.sqrt(eb / FFT_N);
        const rv = Math.sqrt(ev / FFT_N);
        if (rb > bedMaxRMS) bedMaxRMS = rb;
        if (rv > voiceMaxRMS) voiceMaxRMS = rv;
      }

      const specs = new Float32Array(totalFrames * SPEC_BINS);
      const bloomArr = new Float32Array(totalFrames);
      const voiceRMSArr = new Float32Array(totalFrames);
      const bedRMSArr = new Float32Array(totalFrames);
      const panArr = new Float32Array(totalFrames);
      const chaosArr = new Float32Array(totalFrames);

      const reV = new Float32Array(FFT_N), imV = new Float32Array(FFT_N);
      const reB = new Float32Array(FFT_N), imB = new Float32Array(FFT_N);
      const smBin = new Float32Array(SPEC_BINS);

      let smVoiceRMS = 0, smBedRMS = 0, smBloom = 0;
      let smL = 0, smR = 0, smPan = -0.78;
      let smChaos = 0;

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

        // Mountain bloom driven purely from the smooth isolated musical bed:
        // Starts at exact 0.000 in silence, blooms smoothly with music fade-in, ZERO voice-entry jump!
        smBloom = smBedRMS > smBloom
          ? lerp(smBloom, smBedRMS, 0.065)
          : lerp(smBloom, smBedRMS, 0.014);

        // Authentic L->R pan derived purely from real voice stereo PCM
        smL = lerp(smL, rawVL, 0.20);
        smR = lerp(smR, rawVR, 0.20);
        if (smL + smR > 0.006) {
          const tp = (smR - smL) / (smL + smR);
          smPan = lerp(smPan, tp, 0.12);
        }

        // Authentic Acoustic Chaos from pure Stereo Inter-Channel Decorrelation (1 - |corr(vL, vR)|):
        //   Any single voice (even bitcrushed solo "AI" or solo "Human") has |corr| == 1.0 -> decorr == 0.0!
        //   Overlapping multi-voice chaos across L & R drives decorr & balance -> 1.0 organically!
        const denomLR = Math.sqrt(sumVL * sumVR);
        const corrLR  = denomLR > 1e-8 ? Math.abs(sumVLR / denomLR) : 1.0;
        const decorr  = clamp01((1.0 - corrLR) / 0.115);
        const balance = Math.max(rawVL, rawVR) > 1e-6 ? Math.min(rawVL, rawVR) / Math.max(rawVL, rawVR) : 0;

        // Exact 1024-pt FFT on isolated voice stem & musical bed stem
        radix2FFT(reV, imV);
        radix2FFT(reB, imB);

        const off = f * SPEC_BINS;
        for (let b = 0; b < SPEC_BINS; b++) {
          const [i0, i1] = binRanges[b];
          let peakV = 0, peakB = 0;
          for (let k = i0; k <= i1; k++) {
            const mv = Math.hypot(reV[k], imV[k]) / (FFT_N * 0.25);
            const mb = Math.hypot(reB[k], imB[k]) / (FFT_N * 0.25);
            if (mv > peakV) peakV = mv;
            if (mb > peakB) peakB = mb;
          }

          // Power-compressed vocal spectrum (crisp & proportional, never jumps on faint syllables!)
          const eqBoost = 1.0 + (b / SPEC_BINS) * 1.45;
          const normV = clamp01(Math.pow((peakV * eqBoost) / (voiceMaxRMS * 0.58), 0.60));
          const normB = clamp01(Math.pow(peakB / (bedMaxRMS * 0.95), 0.72));

          // 92% live voice histogram + 14% subtle musical bed breathing
          const combined = clamp01(normV * 0.92 + normB * 0.14);
          smBin[b] = combined > smBin[b] ? lerp(smBin[b], combined, 0.24) : lerp(smBin[b], combined, 0.10);
          specs[off + b] = smBin[b];
        }

        const rawChaos = clamp01(Math.pow(decorr, 0.60) * (0.55 + 0.55 * balance) * smoothstep(0.05, 0.30, smVoiceRMS));
        smChaos = rawChaos > smChaos ? lerp(smChaos, rawChaos, 0.14) : lerp(smChaos, rawChaos, 0.045);

        bloomArr[f] = smBloom;
        voiceRMSArr[f] = smVoiceRMS;
        bedRMSArr[f] = smBedRMS;
        panArr[f] = smPan;
        chaosArr[f] = smChaos;
      }

      return {
        totalFrames,
        specs,
        bloom: bloomArr,
        voiceRMS: voiceRMSArr,
        bedRMS: bedRMSArr,
        pan: panArr,
        chaos: chaosArr,
        mL, mR, bL, bR, vL, vR, sr,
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

        // 1. Full master mix (music fade-in + 64 voices + lush reverb + 9.2s warm tail)
        const offMaster = new OfflineAudioContext(2, totalSamples, SAMPLE_RATE);
        const master = offMaster.createGain();
        master.gain.setValueAtTime(0.92, 0);
        master.gain.setValueAtTime(0.92, p.dur - 0.35);
        master.gain.linearRampToValueAtTime(0.00001, p.dur);

        const comp = offMaster.createDynamicsCompressor();
        comp.threshold.value = -9; comp.knee.value = 12; comp.ratio.value = 3.6;
        comp.attack.value = 0.012; comp.release.value = 0.16;
        master.connect(comp);
        comp.connect(offMaster.destination);

        const conv = offMaster.createConvolver();
        conv.buffer = makeRoomIR(offMaster, 1.80);
        const revGain = offMaster.createGain();
        revGain.gain.value = 0.08 + p.space * 0.46;
        conv.connect(revGain);
        revGain.connect(master);

        scheduleDynamicUpwardBed(offMaster, master, p, 0);
        scheduleVoicesIntoBus(offMaster, master, conv, decodedBufs, p, 0);

        // 2. Isolated musical bed stem (drives smooth mountain bloom from flat 0 -> 1!)
        const offBed = new OfflineAudioContext(2, totalSamples, SAMPLE_RATE);
        scheduleDynamicUpwardBed(offBed, offBed.destination, p, 0);

        // 3. Isolated voice stem (drives pure 64-band voice histogram & stereo-decorrelation chaos!)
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

    const live = {
      bloom: 0,
      voiceRMS: 0,
      bedRMS: 0,
      panBias: -0.78,
      chaos: 0,
      spec: new Float32Array(SPEC_BINS),
    };

    function sampleAuthenticAt(t) {
      if (!analysis || t <= 0) {
        live.bloom = 0; live.voiceRMS = 0; live.bedRMS = 0; live.chaos = 0; live.panBias = -0.78;
        live.spec.fill(0);
        return;
      }
      const f = Math.min(analysis.totalFrames - 1.001, Math.max(0, t * ANALYSIS_FPS));
      const i0 = Math.floor(f);
      const i1 = Math.min(analysis.totalFrames - 1, i0 + 1);
      const a = f - i0;

      live.bloom    = lerp(analysis.bloom[i0],    analysis.bloom[i1],    a);
      live.voiceRMS = lerp(analysis.voiceRMS[i0], analysis.voiceRMS[i1], a);
      live.bedRMS   = lerp(analysis.bedRMS[i0],   analysis.bedRMS[i1],   a);
      live.panBias  = lerp(analysis.pan[i0],      analysis.pan[i1],      a);
      live.chaos    = lerp(analysis.chaos[i0],    analysis.chaos[i1],    a);

      const o0 = i0 * SPEC_BINS;
      const o1 = i1 * SPEC_BINS;
      for (let b = 0; b < SPEC_BINS; b++) {
        live.spec[b] = lerp(analysis.specs[o0 + b], analysis.specs[o1 + b], a);
      }
    }

    // Lossless 16-bit Stereo WAV Encoder (hidden shortcut: W, or window.__REEL__.getWavBase64())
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
"""


SHARED_HTML_HEAD = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>__TITLE__</title>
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

    __EXTRA_CSS__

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

    /* Whisper-minimal autoplay prompt — vanishes completely once playback starts */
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
    __EXTRA_HTML__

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

    __AUDIO_ENGINE_JS__

    // -------------------------------------------------------------------------
    // Three.js Isometric Orthographic Renderer
    // -------------------------------------------------------------------------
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
    const lookTarget = new THREE.Vector3(0, 2, 0);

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

    __MODE_SCENE_JS__

    // -------------------------------------------------------------------------
    // Accelerated-Middle Helical Choreography (easeInOutCubic-style):
    //   0.00s -> 0.75s: Music fades in from 0; flat horizon blooms into mountain
    //   0.75s -> 1.15s: Solo "AI" ripples on left side in crisp side profile
    //   1.15s -> 6.00s: easeInOutCubic accelerated helical sweep peaking right at
    //                   the 64-voice chaos apex (3.50s) -> magnetic settle at 6.00s
    //   5.88s -> 6.98s: Staggered poster logo & title reveal over upright 2D QR
    //   6.98s -> 9.20s: Warm resonant musical sustain & gentle decay on poster
    // -------------------------------------------------------------------------
    const T_SETTLE = SOUND_PARAMS.settle; // 6.00s
    const T_TOTAL  = SOUND_PARAMS.dur;    // 9.20s

    const revealElements = [
      { el: document.getElementById('el-mit'),     t0: 5.88, t1: 6.36, dy: -6 },
      { el: document.getElementById('el-aha'),     t0: 5.94, t1: 6.42, dy: -6 },
      { el: document.getElementById('el-title'),   t0: 5.94, t1: 6.46, dy: 12 },
      { el: document.getElementById('el-sub1'),    t0: 6.14, t1: 6.64, dy: 10 },
      { el: document.getElementById('el-sub2'),    t0: 6.28, t1: 6.78, dy: 10 },
      { el: document.getElementById('el-sponsor'), t0: 6.48, t1: 6.98, dy: 8 },
    ];

    const CAM_DIST = 420.0;
    const sph = new THREE.Spherical();
    const viewDirTmp = new THREE.Vector3();

    function applyFrame(t) {
      sampleAuthenticAt(t);

      const SIDE_POLAR = THREE.MathUtils.degToRad(81.0);
      const ZENITH_POLAR = 0.0001;

      // 1. Accelerated-middle easeInOutCubic horizontal sweep (-145° -> 0° over 0..6.00s)
      const sAz = clamp01(t / T_SETTLE);
      const eAz = cubicBezier(sAz, 0.65, 0.0, 0.32, 1.0);
      const azDeg = -145.0 * (1.0 - eAz);
      const azimuth = THREE.MathUtils.degToRad(azDeg);

      // 2. Accelerated-middle overlapping vertical lift (1.15s -> 6.00s; peak velocity at t=3.57s!)
      const uPol = clamp01((t - 1.15) / (T_SETTLE - 1.15));
      const ePolar = cubicBezier(uPol, 0.65, 0.0, 0.32, 1.0);
      const polar = lerp(SIDE_POLAR, ZENITH_POLAR, ePolar);

      const zoom = lerp(1.22, 1.00, ePolar);
      const vBias = lerp(-0.02, HERO_OFFSET_Y, ePolar);
      updateOrthoFrustum(zoom, vBias);

      // Smoothly lift lookTarget Y with actual mountain bloom, landing cleanly on 0 at zenith
      const sideTargetY = 13.5 * Math.max(0.12, live.bloom);
      lookTarget.set(0, lerp(sideTargetY, 0.0, ePolar), 0);
      sph.set(CAM_DIST, polar, azimuth);
      camera.position.setFromSpherical(sph).add(lookTarget);
      camera.lookAt(lookTarget);

      viewDirTmp.copy(camera.position).sub(lookTarget).normalize();

      updateModeVisuals(t, polar, ePolar, viewDirTmp);

      // Staggered poster reveal (5.88s -> 6.98s)
      for (const item of revealElements) {
        const p = clamp01((t - item.t0) / (item.t1 - item.t0));
        const e = easeOutExpo(p);
        item.el.style.opacity = e.toFixed(4);
        item.el.style.transform = `translateY(${(item.dy * (1 - e)).toFixed(2)}px)`;
      }

      renderer.render(scene, camera);
    }

    // -------------------------------------------------------------------------
    // Crisp 1080x1920 Native Composite Engine (Browser Export + Offline Frame API)
    // -------------------------------------------------------------------------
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
      if (typeof drawOverlayToExport === 'function') drawOverlayToExport(compCtx, W, H, t);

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
      a.download = '__EXPORT_BASENAME___9.2s.wav';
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
      if (typeof onModeResize === 'function') onModeResize({ width: W, height: H });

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
      a.download = '__EXPORT_BASENAME___1080x1920.webm';
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 4000);

      renderer.setPixelRatio(savedPR);
      exportingVideo = false;
      onResize();
    }

    // -------------------------------------------------------------------------
    // Playback Lifecycle + Deterministic Offline Frame-by-Frame Capture Hook
    // -------------------------------------------------------------------------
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

    // Deterministic offline frame-by-frame capture API (zero dropped frames, exact 1080x1920!)
    let offlineW = 1080, offlineH = 1920;
    window.__REEL__ = {
      ready: () => prepareAuthenticAudio(),
      duration: T_TOTAL,
      setResolution: (w, h) => {
        offlineW = w; offlineH = h;
        exportingVideo = true;
        renderer.setPixelRatio(1);
        renderer.setSize(w, h, false);
        if (typeof onModeResize === 'function') onModeResize({ width: w, height: h });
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
        sampleAuthenticAt(tSec);
        return {
          t: tSec,
          bloom: live.bloom,
          voiceRMS: live.voiceRMS,
          bedRMS: live.bedRMS,
          panBias: live.panBias,
          chaos: live.chaos,
        };
      },
      exportWav: exportWavFile,
      export1080p: export1080pVideo,
    };

    function onResize() {
      if (exportingVideo) return;
      const rect = reelEl.getBoundingClientRect();
      renderer.setSize(Math.max(1, Math.round(rect.width)), Math.max(1, Math.round(rect.height)), false);
      if (typeof onModeResize === 'function') onModeResize(rect);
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
          if (t >= T_TOTAL) {
            holdTime = T_TOTAL;
          }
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


# =============================================================================
# MULTIMEDIA 1: Minimalist Authentic PCM Line Wave Below Visual -> Poster Text
# =============================================================================
MODE_1_EXTRA_CSS = r"""
    #wave-canvas {
      position: absolute;
      top: 63.0%;
      left: 7.4%;
      width: 85.2%;
      height: 15.5%;
      pointer-events: none;
      display: block;
    }
"""

MODE_1_EXTRA_HTML = '<canvas id="wave-canvas"></canvas>'

MODE_1_SCENE_JS = r"""
    const MAX_PEAK = 42.0;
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
      uBloom:   { value: 0.0 },
    };

    const mat = new THREE.ShaderMaterial({
      uniforms,
      vertexShader: /* glsl */`
        attribute vec2 aGridPos;
        attribute float aElev;

        uniform float uBloom;

        varying vec3 vNormal;
        varying float vSideU;
        varying float vWorldY;
        varying float vColH;

        void main() {
          // Starts completely flat (0.45) in silence and blooms smoothly with the fading-in music!
          float h = max(0.45, aElev * ${MAX_PEAK.toFixed(1)} * uBloom);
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

    const mesh = new THREE.InstancedMesh(boxGeo, mat, COUNT);
    const id = new THREE.Matrix4();
    for (let i = 0; i < COUNT; i++) mesh.setMatrixAt(i, id);
    mesh.instanceMatrix.needsUpdate = true;
    mesh.frustumCulled = false;
    scene.add(mesh);

    const waveCanvas = document.getElementById('wave-canvas');
    const wCtx = waveCanvas.getContext('2d');
    const WAVE_PTS = 200;

    function onModeResize(rect) {
      const dpr = exportingVideo ? 1 : Math.min(window.devicePixelRatio || 1, 2);
      const r = exportingVideo
        ? { width: rect.width * 0.852, height: rect.height * 0.155 }
        : waveCanvas.getBoundingClientRect();
      waveCanvas.width = Math.max(1, Math.round(r.width * dpr));
      waveCanvas.height = Math.max(1, Math.round(r.height * dpr));
      wCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    function renderWaveToCtx(ctx2d, x0, y0, w, h, t) {
      if (!started || !analysis) return;
      const fadeIn = smoothstep(0.0, 0.30, t);
      const fadeOut = 1.0 - smoothstep(5.58, 6.10, t);
      const ampFade = 1.0 - smoothstep(5.45, 5.98, t);
      const alpha = fadeIn * fadeOut;
      if (alpha <= 0.004) return;

      const midY = y0 + h * 0.50;
      const maxAmp = h * 0.44 * ampFade;
      const nSamp = analysis.mL.length;
      const curIdx = Math.floor(t * analysis.sr);
      const winLen = 1024;
      const baseStart = curIdx - winLen;

      // Exact rising zero-crossing lock on authentic master PCM
      let trigOff = 0;
      for (let i = 1; i < 420; i++) {
        const s0 = baseStart + i - 1;
        const s1 = baseStart + i;
        const a0 = (s0 >= 0 && s0 < nSamp) ? 0.5 * (analysis.mL[s0] + analysis.mR[s0]) : 0;
        const a1 = (s1 >= 0 && s1 < nSamp) ? 0.5 * (analysis.mL[s1] + analysis.mR[s1]) : 0;
        if (a0 <= 0 && a1 > 0) { trigOff = i; break; }
      }

      const xPan = 0.5 + live.panBias * 0.34;
      const chaos = live.chaos;
      const spread = lerp(0.24, 0.65, chaos);
      const span = Math.floor(lerp(420, 560, chaos));

      const padX = w * 0.08;
      const usableW = w - padX * 2;

      ctx2d.save();
      ctx2d.globalAlpha = alpha;
      ctx2d.strokeStyle = '#FFFFFF';
      ctx2d.lineWidth = Math.max(1.8, Math.min(3.5, w * 0.0036));
      ctx2d.lineCap = 'square';
      ctx2d.lineJoin = 'round';
      ctx2d.beginPath();

      for (let i = 0; i < WAVE_PTS; i++) {
        const u = i / (WAVE_PTS - 1);
        const sIdx = baseStart + trigOff + Math.floor(u * span);
        let raw = 0;
        if (sIdx >= 0 && sIdx < nSamp) {
          const vS = 0.5 * (analysis.vL[sIdx] + analysis.vR[sIdx]);
          const bS = 0.5 * (analysis.bL[sIdx] + analysis.bR[sIdx]);
          raw = vS * 0.78 + bS * 0.95;
        }
        const hann = Math.pow(Math.sin(Math.PI * u), 1.35);
        const dx = (u - xPan) / spread;
        const stereoEnv = 0.34 + 0.88 * Math.exp(-dx * dx);
        const val = Math.tanh(raw * (2.6 + chaos * 1.4)) * hann * stereoEnv;
        const px = x0 + padX + u * usableW;
        const py = midY + val * maxAmp;
        if (i === 0) ctx2d.moveTo(px, py);
        else ctx2d.lineTo(px, py);
      }
      ctx2d.stroke();
      ctx2d.restore();
    }

    function drawOverlayToExport(cCtx, W, H, t) {
      renderWaveToCtx(cCtx, W * 0.074, H * 0.630, W * 0.852, H * 0.155, t);
    }

    function updateModeVisuals(t, polar, ePolar, viewDir) {
      uniforms.uViewDir.value.copy(viewDir);
      uniforms.uBloom.value = live.bloom;
      wCtx.clearRect(0, 0, waveCanvas.clientWidth, waveCanvas.clientHeight);
      renderWaveToCtx(wCtx, 0, 0, waveCanvas.clientWidth, waveCanvas.clientHeight, t);
    }
"""


# =============================================================================
# MULTIMEDIA 2: 3D Mountain Rods as Authentic Real-PCM Voice Histogram & Chaos Noise!
# =============================================================================
MODE_2_EXTRA_CSS = ""
MODE_2_EXTRA_HTML = ""

MODE_2_SCENE_JS = r"""
    const specBytes = new Uint8Array(SPEC_BINS);
    const specTex = new THREE.DataTexture(specBytes, SPEC_BINS, 1, THREE.RedFormat, THREE.UnsignedByteType);
    specTex.minFilter = THREE.LinearFilter;
    specTex.magFilter = THREE.LinearFilter;
    specTex.wrapS = THREE.ClampToEdgeWrapping;
    specTex.wrapT = THREE.ClampToEdgeWrapping;
    specTex.generateMipmaps = false;
    specTex.needsUpdate = true;

    const boxGeo = new THREE.BoxGeometry(1.0, 1.0, 1.0);
    boxGeo.translate(0, 0.5, 0);

    const aGridPos = new Float32Array(COUNT * 2);
    const aElev = new Float32Array(COUNT);
    const aMeta = new Float32Array(COUNT * 4); // (normX, normZ, isFinder, randSeed)

    for (let i = 0; i < COUNT; i++) {
      const [c, r, hInt, isF] = voxels[i];
      aGridPos[i * 2] = c - cx;
      aGridPos[i * 2 + 1] = r - cz;
      aElev[i] = hInt / 1000.0;
      const nx = c / Math.max(1, cols - 1);
      const nz = r / Math.max(1, rows - 1);
      const hseed = Math.abs(Math.sin(c * 127.1 + r * 311.7) * 43758.5453) % 1.0;
      aMeta[i * 4 + 0] = nx;
      aMeta[i * 4 + 1] = nz;
      aMeta[i * 4 + 2] = isF;
      aMeta[i * 4 + 3] = hseed;
    }

    boxGeo.setAttribute('aGridPos', new THREE.InstancedBufferAttribute(aGridPos, 2));
    boxGeo.setAttribute('aElev', new THREE.InstancedBufferAttribute(aElev, 1));
    boxGeo.setAttribute('aMeta', new THREE.InstancedBufferAttribute(aMeta, 4));

    const uniforms = {
      uViewDir:     { value: new THREE.Vector3(0, 0.2, 1).normalize() },
      uSpecTex:     { value: specTex },
      uTime:        { value: 0.0 },
      uBloom:       { value: 0.0 },
      uVoiceRMS:    { value: 0.0 },
      uPanBias:     { value: -0.78 },
      uChaos:       { value: 0.0 },
    };

    const mat = new THREE.ShaderMaterial({
      uniforms,
      vertexShader: /* glsl */`
        attribute vec2 aGridPos;
        attribute float aElev;
        attribute vec4 aMeta; // x=normX, y=normZ, z=isFinder, w=seed

        uniform sampler2D uSpecTex;
        uniform float uTime;
        uniform float uBloom;
        uniform float uVoiceRMS;
        uniform float uPanBias;
        uniform float uChaos;

        varying vec3 vNormal;
        varying float vSideU;
        varying float vWorldY;
        varying float vColH;
        varying float vRodSeed;
        varying float vRodPulse;

        float hash21(vec2 p) {
          p = fract(p * vec2(234.34, 435.345));
          p += dot(p, p + 34.23);
          return fract(p.x * p.y);
        }

        // Exact GLSL ES 1.00 compatible tanh(x) for x >= 0 (avoids GLSL3-only tanh!)
        float softSat(float x) {
          float e = exp(-2.0 * clamp(x, 0.0, 8.0));
          return (1.0 - e) / (1.0 + e);
        }

        void main() {
          float nx = aMeta.x;
          float nz = aMeta.y;
          float isF = aMeta.z;
          float seed = aMeta.w;
          float finderDamp = 1.0 - isF * 0.65;

          // 1. MOUNTAIN BODY — STARTS COMPLETELY FLAT (0.45) IN SILENCE!
          //    Blooms smoothly upward driven strictly by the isolated musical bed (uBloom).
          //    Zero jump when the first voice enters!
          float bodyH = aElev * 28.0 * uBloom;

          // 2. AUTHENTIC LIVE VOICE HISTOGRAM ON THE 3,147 RODS:
          //    Power-compressed 64-band voice FFT mapped spatially across L->R + radial contour bands,
          //    localized around stereo pan & soft-saturated -> crisp voice bars, zero overall explosion!
          float specX = texture2D(uSpecTex, vec2(clamp(nx, 0.01, 0.99), 0.5)).r;
          float specR = texture2D(uSpecTex, vec2(clamp(1.0 - aElev * 0.85, 0.01, 0.99), 0.5)).r;
          float specZ = texture2D(uSpecTex, vec2(clamp(abs(nz * 2.0 - 1.0), 0.01, 0.99), 0.5)).r;

          float panDist = (nx * 2.0 - 1.0) - uPanBias;
          float stereoFocus = 0.35 + 0.85 * exp(-panDist * panDist * 1.40);
          float domeMask = 0.28 + 0.72 * pow(max(aElev, 0.001), 0.55);
          float rawHist = (specX * 0.54 + specR * 0.28 + specZ * 0.18) * stereoFocus;
          float histScale = 10.5 + 7.0 * smoothstep(0.15, 0.75, uBloom);
          float histBoost = softSat(rawHist * 1.05) * histScale * domeMask * finderDamp * smoothstep(0.02, 0.25, uBloom);

          // 3. 100% AUTHENTIC ACOUSTIC CHAOS -> 3D VISUAL NOISE:
          //    Driven purely by real stereo PCM inter-channel decorrelation (0.000 on solo "AI" & "Human",
          //    peaking ~0.95 during the 64-voice middle!).
          float tStep0 = floor(uTime * 22.0);
          float tFrac  = fract(uTime * 22.0);
          float n0 = hash21(aGridPos + vec2(tStep0 * 1.37, seed * 19.1));
          float n1 = hash21(aGridPos + vec2((tStep0 + 1.0) * 1.37, seed * 19.1));
          float jitter = mix(n0, n1, smoothstep(0.0, 1.0, tFrac)) * 2.0 - 1.0;
          float spike = step(0.90 - uChaos * 0.10, n0) * (9.5 * uChaos);

          float chaosNoise = (jitter * (6.5 + 7.5 * uVoiceRMS) + spike) * uChaos * domeMask * finderDamp * uBloom;

          // Strictly vertical Y extrusion -> top-down orthographic QR remains 100% invariant!
          float h = max(0.45, bodyH + histBoost + chaosNoise);

          vec3 pos = vec3(
            aGridPos.x + position.x * 1.001,
            position.y * h,
            aGridPos.y + position.z * 1.001
          );

          vNormal = normalize(normal);
          vSideU = abs(normal.x) > 0.5 ? (position.z + 0.5) : (position.x + 0.5);
          vWorldY = pos.y;
          vColH = h;
          vRodSeed = seed;
          vRodPulse = clamp(rawHist, 0.0, 1.0);

          gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
        }
      `,
      fragmentShader: /* glsl */`
        uniform vec3 uViewDir;
        uniform float uTime;
        uniform float uChaos;
        uniform float uVoiceRMS;

        varying vec3 vNormal;
        varying float vSideU;
        varying float vWorldY;
        varying float vColH;
        varying float vRodSeed;
        varying float vRodPulse;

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
          float vWidth = max(fwU * (1.90 + vRodPulse * 0.55), 0.080) * mix(0.45, 1.0, edgeAtten);
          float vertEdge = (1.0 - smoothstep(vWidth * 0.40, vWidth, dU)) * edgeAtten;

          float rimNeed = smoothstep(0.58, 0.22, roofVis);
          float topWidth = max(fwY * 2.15, 0.20);
          float topRim = (1.0 - smoothstep(topWidth * 0.40, topWidth, vColH - vWorldY)) * rimNeed * smoothstep(0.04, 0.22, faceVis);

          float gndWidth = max(fwY * 2.30, 0.24);
          float groundLine = (1.0 - smoothstep(gndWidth * 0.40, gndWidth, vWorldY)) * smoothstep(0.04, 0.28, faceVis);

          // Crisp 1-bit visual noise static on cliff walls scaled strictly by authentic acoustic chaos
          float cellY = floor(vWorldY * 0.85);
          float cellX = floor(vSideU * 2.0);
          float tTick = floor(uTime * 20.0);
          float rndPix = hash21(vec2(cellX + vRodSeed * 97.0, cellY + tTick * 7.13));
          float noiseThresh = 1.0 - (uChaos * uChaos) * (0.08 + 0.14 * uVoiceRMS);
          float staticBit = step(noiseThresh, rndPix) * smoothstep(0.18, 0.48, faceVis) * smoothstep(0.16, 0.42, uChaos);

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

    function onModeResize() {}

    function updateModeVisuals(t, polar, ePolar, viewDir) {
      uniforms.uViewDir.value.copy(viewDir);
      uniforms.uTime.value = t;
      uniforms.uBloom.value = live.bloom;
      uniforms.uVoiceRMS.value = live.voiceRMS;
      uniforms.uPanBias.value = live.panBias;
      uniforms.uChaos.value = live.chaos;

      for (let b = 0; b < SPEC_BINS; b++) {
        specBytes[b] = Math.round(clamp01(live.spec[b]) * 255);
      }
      specTex.needsUpdate = true;
    }
"""


def render_variant(
    out_path: Path,
    title: str,
    export_basename: str,
    extra_css: str,
    extra_html: str,
    mode_js: str,
    data_json: str,
    sound_json: str,
    imgs: dict[str, str],
) -> None:
    audio_js = AUDIO_ENGINE_JS.replace("__SOUND_CONFIG_JSON__", sound_json)
    html = (
        SHARED_HTML_HEAD
        .replace("__TITLE__", title)
        .replace("__EXPORT_BASENAME__", export_basename)
        .replace("__EXTRA_CSS__", extra_css)
        .replace("__EXTRA_HTML__", extra_html)
        .replace("__AUDIO_ENGINE_JS__", audio_js)
        .replace("__MODE_SCENE_JS__", mode_js)
        .replace("__DATA_JSON__", data_json)
        .replace("__IMG_MIT__", imgs["mit"])
        .replace("__IMG_AHA__", imgs["aha"])
        .replace("__IMG_TITLE__", imgs["title"])
        .replace("__IMG_SUB1__", imgs["sub1"])
        .replace("__IMG_SUB2__", imgs["sub2"])
        .replace("__IMG_SPONSOR__", imgs["sponsor"])
    )
    out_path.write_text(html, encoding="utf-8")
    print(f"Wrote {out_path.name:36s} ({len(html) / 1024:.1f} KB)")


def main():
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

    render_variant(
        root / "poster_reel_multimedia_1.html",
        "Human Touch — Multimedia Reel 1 (Minimalist Sound Wave)",
        "human_touch_reel_1",
        MODE_1_EXTRA_CSS,
        MODE_1_EXTRA_HTML,
        MODE_1_SCENE_JS,
        data_json,
        sound_json,
        imgs,
    )

    render_variant(
        root / "poster_reel_multimedia_2.html",
        "Human Touch — Multimedia Reel 2 (3D Rod Voice Visualizer)",
        "human_touch_reel_2",
        MODE_2_EXTRA_CSS,
        MODE_2_EXTRA_HTML,
        MODE_2_SCENE_JS,
        data_json,
        sound_json,
        imgs,
    )


if __name__ == "__main__":
    main()
