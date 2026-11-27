/**
 * NeuroChimera-Stream Dual-API Binary WebSocket Bridge (64-byte Little-Endian 'NVCS' protocol).
 *
 * Routes incoming neural decoder frames to the unified CHIMERA Rust/Wasm engine:
 *   - MSG_TYPE = 0x01 (Stream A): High-level IPA gestural planner queue (`planUtterance` + FIFO cap)
 *   - MSG_TYPE = 0x02 (Stream B): Low-level 8D continuous tract registers (375 Hz worklet ramping)
 *   - MSG_TYPE = 0x03 (Hybrid)  : Stream B prosody (`lung_pressure`, `vocal_fold_tension`) overlay
 *   - Flag Bit 3 (`CHIMERA_VISUAL_ONLY`): Mutes audio gain while preserving 60 FPS anatomy telemetry
 */
import { engine } from "../audio/AudioEngine.ts";
import { ARTIC_SPECS, DEFAULT_SOURCE, planUtterance, tokenizeIpa } from "../wasm/engine.ts";
import { useStore } from "./store.ts";

const PACKET_MAGIC = 0x4e564353; // "NVCS"
const PACKET_BYTES = 64;

const MSG_PHONEME_GESTURE = 0x01;
const MSG_DIRECT_TRACT = 0x02;
const MSG_HYBRID_PROSODY = 0x03;

const FLAG_FLUSH_QUEUE = 1 << 0;
const FLAG_WORD_BOUNDARY = 1 << 1;
const FLAG_STRESSED = 1 << 2;
const FLAG_VISUAL_ONLY = 1 << 3;

const MAX_FIFO_PHONEMES = 3;
const DEFAULT_WS_URL = "ws://127.0.0.1:8765";

export interface NeuroBridgeStats {
  connected: boolean;
  packetsReceived: number;
  phonemePackets: number;
  tractPackets: number;
  visualOnly: boolean;
  lastDspInferUs: number;
  lastIpa: string;
}

const utf8Decoder = new TextDecoder("utf-8");

function lerpSpec(key: keyof typeof ARTIC_SPECS, unitVal: number): number {
  const spec = ARTIC_SPECS[key];
  const u = Math.max(0, Math.min(1, unitVal));
  return spec.min + u * (spec.max - spec.min);
}

export class NeuroVocalBridge {
  private ws: WebSocket | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private visualMuted = false;
  private hybridProsodyActive = false;
  private queueEndClock = 0;
  private readonly tractScratch = new Float64Array(8);

  readonly stats: NeuroBridgeStats = {
    connected: false,
    packetsReceived: 0,
    phonemePackets: 0,
    tractPackets: 0,
    visualOnly: false,
    lastDspInferUs: 0,
    lastIpa: "",
  };

  constructor(private readonly url: string = DEFAULT_WS_URL) {}

  connect(): void {
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    try {
      const sock = new WebSocket(this.url);
      sock.binaryType = "arraybuffer";
      sock.onopen = () => {
        this.stats.connected = true;
      };
      sock.onmessage = (ev: MessageEvent<unknown>) => {
        if (ev.data instanceof ArrayBuffer) {
          this.handleBinaryPacket(ev.data);
        }
      };
      sock.onclose = () => {
        this.stats.connected = false;
        this.ws = null;
        this.scheduleReconnect();
      };
      sock.onerror = () => {
        sock.close();
      };
      this.ws = sock;
    } catch {
      this.scheduleReconnect();
    }
  }

  disconnect(): void {
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws) {
      this.ws.onclose = null;
      this.ws.close();
      this.ws = null;
    }
    this.stats.connected = false;
  }

  private scheduleReconnect(): void {
    if (this.reconnectTimer !== null) return;
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      this.connect();
    }, 1500);
  }

  /** Public entry point (also callable directly from Playwright/unit tests without a socket). */
  handleBinaryPacket(buf: ArrayBuffer): void {
    if (buf.byteLength !== PACKET_BYTES) return;
    const view = new DataView(buf);
    if (view.getUint32(0, true) !== PACKET_MAGIC) return;

    const msgType = view.getUint8(4);
    const flags = view.getUint8(5);
    const dspInferUs = view.getUint32(60, true);

    this.stats.packetsReceived += 1;
    this.stats.lastDspInferUs = dspInferUs;

    const wantVisualOnly = (flags & FLAG_VISUAL_ONLY) !== 0;
    this.applyVisualOnlyMode(wantVisualOnly);

    if ((flags & FLAG_FLUSH_QUEUE) !== 0) {
      engine.stopSpeech();
      this.queueEndClock = 0;
      this.hybridProsodyActive = false;
    }

    if (msgType === MSG_PHONEME_GESTURE) {
      this.stats.phonemePackets += 1;
      this.dispatchPhonemePacket(view, flags);
    } else if (msgType === MSG_DIRECT_TRACT || msgType === MSG_HYBRID_PROSODY) {
      this.stats.tractPackets += 1;
      this.hybridProsodyActive = msgType === MSG_HYBRID_PROSODY;
      this.dispatchDirectTractPacket(view, msgType === MSG_HYBRID_PROSODY);
    }
  }

  private applyVisualOnlyMode(visualOnly: boolean): void {
    this.stats.visualOnly = visualOnly;
    if (visualOnly && !this.visualMuted) {
      this.visualMuted = true;
      engine.setVolume(0);
    } else if (!visualOnly && this.visualMuted) {
      this.visualMuted = false;
      engine.setVolume(useStore.getState().volume);
    }
  }

  private dispatchPhonemePacket(view: DataView, flags: number): void {
    const rawIpa = new Uint8Array(view.buffer, view.byteOffset + 24, 8);
    let zeroIdx = rawIpa.indexOf(0);
    if (zeroIdx < 0) zeroIdx = 8;
    const ipa = utf8Decoder.decode(rawIpa.subarray(0, zeroIdx)).trim();
    if (!ipa || ipa === "SIL") {
      this.stats.lastIpa = "SIL";
      return;
    }
    this.stats.lastIpa = ipa;

    const durationMs = view.getUint16(34, true);
    const pitchHz = view.getFloat32(40, true);

    const segments = tokenizeIpa(ipa);
    if (!segments.length) return;

    // 3-phoneme FIFO jitter cap: accelerate speaking rate up to 1.25x if backlog builds up
    const nowClock = engine.voiceClock() ?? 0;
    const pendingSec = Math.max(0, this.queueEndClock - nowClock);
    const estQueuedPhones = pendingSec / 0.085;
    if (estQueuedPhones > MAX_FIFO_PHONEMES + 2) {
      return;
    }
    const rateScale = estQueuedPhones > MAX_FIFO_PHONEMES ? 1.25 : 1.0;

    const targetDurSec = Math.max(0.045, Math.min(0.28, durationMs / 1000)) / rateScale;
    const perSegDur = targetDurSec / segments.length;
    const state = useStore.getState();
    const baseF0 = pitchHz > 40 ? pitchHz : state.source.f0 || DEFAULT_SOURCE.f0;

    for (let i = 0; i < segments.length; i++) {
      segments[i].dur = perSegDur;
      segments[i].stress = (flags & FLAG_STRESSED) !== 0 ? 1 : 0;
      segments[i].wordEnd = i === segments.length - 1 && (flags & FLAG_WORD_BOUNDARY) !== 0;
      if (pitchHz > 40) segments[i].f0 = pitchHz;
    }

    const plan = planUtterance(segments, {
      body: state.body,
      t0: 0,
      rate: rateScale,
      f0: baseF0,
      intonation: "flat",
    });

    const gestures = this.hybridProsodyActive
      ? plan.gestures
          .map((g) => {
            const nextTargets = { ...g.targets };
            delete nextTargets.f0;
            return { ...g, targets: nextTargets };
          })
          .filter((g) => Object.keys(g.targets).length > 0)
      : plan.gestures;

    engine.schedule({ gestures, segments: plan.segments, end: plan.end }, false);
    this.queueEndClock = Math.max(nowClock, this.queueEndClock) + plan.end;
  }

  private dispatchDirectTractPacket(view: DataView, hybridOnly: boolean): void {
    for (let k = 0; k < 8; k++) {
      this.tractScratch[k] = view.getFloat32(24 + k * 4, true);
    }
    const vadProb = view.getFloat32(56, true);

    // Map normalized [0, 1] 8D tract controls to CHIMERA physical space + coordinated secondaries
    const u0 = Math.max(0, Math.min(1, this.tractScratch[0]));
    const u1 = Math.max(0, Math.min(1, this.tractScratch[1]));
    const u2 = Math.max(0, Math.min(1, this.tractScratch[2]));
    const u3 = Math.max(0, Math.min(1, this.tractScratch[3]));
    const u4 = Math.max(0, Math.min(1, this.tractScratch[4]));
    const u5 = Math.max(0, Math.min(1, this.tractScratch[5]));
    const lung = Math.max(0, Math.min(1, this.tractScratch[6] * (vadProb >= 0.35 ? 1 : 0)));
    const foldU = Math.max(0, Math.min(1, this.tractScratch[7]));

    const tbX = lerpSpec("tbX", u0);
    const tbY = lerpSpec("tbY", u1);
    const ttY = lerpSpec("ttY", u2);
    const jaw = lerpSpec("jaw", u3);
    const lipAp = lerpSpec("lipAp", u4);
    const velum = lerpSpec("velum", u5);

    // Coordinate alveolar/postalveolar/dental ttX & retroflex curl smoothly from (tbX, ttY)
    let ttX = 5.6 + 0.95 * u0;
    let ttCurl = 0;
    if (ttY >= 9.55) {
      ttX = tbX < 2.8 ? 5.65 : 6.25;
    } else if (ttY >= 8.65) {
      ttX = tbX < 2.75 ? 5.55 : 6.58;
      if (tbX < 2.6) ttCurl = 0.65;
    } else if (ttY >= 8.1) {
      ttX = 6.8;
    }

    const labiodental = lipAp >= -0.02 && lipAp <= 0.14 && jaw < 0.65 ? 0.85 : 0;
    const isBackRound = tbX < 2.65 && lipAp < 0.95 && lipAp > 0.05;
    const lipProt = isBackRound ? 0.65 : 0;
    const lipWidth = isBackRound ? 0.15 : 0.85;

    // Continuous glottal abduction (0..0.35 cm^2 via breathiness) + modal F0 in [0.35, 1.0]
    const abdCm2 = foldU < 0.35 ? 0.35 * (1 - foldU / 0.35) : 0;
    const breathiness = Math.max(0.15, Math.sqrt(abdCm2 / 0.1));
    const pNorm = foldU >= 0.35 ? Math.min(1, (foldU - 0.35) / 0.65) : 0.35;
    const body = useStore.getState().body;
    const f0Min = 90 + 65 * (body.female ?? 0);
    const f0Hz = f0Min * Math.pow(2.0, pNorm);
    const glottalTension = 0.42 + 0.30 * pNorm;

    engine.nvcsDirectTract({
      tbX,
      tbY,
      ttX,
      ttY,
      ttCurl,
      jaw,
      lipAp,
      lipProt,
      lipWidth,
      labiodental,
      velum,
      lungPressure: lung,
      breathiness,
      tension: glottalTension,
      f0: f0Hz,
      hybridOnly,
    });
  }
}

export function attachNeuroVocalBridge(): NeuroVocalBridge {
  const wsParam = new URLSearchParams(window.location.search).get("nvcs_ws");
  const bridge = new NeuroVocalBridge(wsParam ?? DEFAULT_WS_URL);
  (window as unknown as { __neuroVocalBridge: NeuroVocalBridge }).__neuroVocalBridge = bridge;
  bridge.connect();
  return bridge;
}
