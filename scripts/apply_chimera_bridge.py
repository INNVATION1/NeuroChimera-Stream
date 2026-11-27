#!/usr/bin/env python3
"""Idempotently wire the NeuroChimera-Stream dual-API bridge into `vendor/chimera-vocal-synth`.

Resets tracked vendor files to upstream clean state before applying:
  1. `src/ui/neuroBridge.ts` (64B Little-Endian NVCS binary WebSocket client & dual-API router)
  2. `ToWorklet` `nvcsTract` message in `src/worklet/protocol.ts`
  3. Zero-allocation 375 Hz ramping, continuous glottal abduction (`breathiness`),
     constant 7.6 cmH2O lung pressure supply, `tip_free=0` tongue-tip + coordinated secondary
     articulator actuation, & 100 ms watchdog in `processor.ts`
  4. Direct non-coalesced `engine.nvcsDirectTract()` in `src/audio/AudioEngine.ts`
  5. Automatic bridge activation on UI boot in `src/ui/mount.tsx`
  6. Headless `chimera render tract` and `chimera render dump-tract` in `crates/chimera-cli`
     with exact 50 Hz 8D `effective`-target trajectory extraction & synthesis parity.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BRIDGE_SRC = PROJECT_ROOT / "bridge" / "chimera_web" / "neuroBridge.ts"
VENDOR_DIR = PROJECT_ROOT / "vendor" / "chimera-vocal-synth"

RUST_RENDER_TRACT_FN = """

#[derive(serde::Deserialize)]
struct NvcsTractInput {
    #[serde(default = "default_tract_fps")]
    frame_rate_hz: f64,
    frames: Vec<[f64; 8]>,
    #[serde(default)]
    vad: Vec<f64>,
}

#[derive(serde::Deserialize)]
struct NvcsTimedSeg {
    ipa: String,
    dur: f64,
    #[serde(default)]
    stress: u8,
    #[serde(default)]
    word_end: bool,
}

#[derive(serde::Deserialize)]
struct NvcsDumpSpec {
    #[serde(default)]
    ipa_utterance: String,
    #[serde(default)]
    timed_phrases: Vec<(f64, Vec<NvcsTimedSeg>)>,
    #[serde(default)]
    total_duration_s: Option<f64>,
    #[serde(default)]
    skip_wav: bool,
}

fn default_tract_fps() -> f64 {
    50.0
}

fn lerp_spec(k: ArticKey, u: f64) -> f64 {
    let s = chimera::control::articulators::artic_spec(k);
    let c = u.clamp(0.0, 1.0);
    s.min + c * (s.max - s.min)
}

fn inv_lerp_spec(k: ArticKey, val: f64) -> f64 {
    let s = chimera::control::articulators::artic_spec(k);
    ((val - s.min) / (s.max - s.min)).clamp(0.0, 1.0)
}

fn map_u8_to_targets(u: [f64; 8], vad_p: f64, past_end: bool, body_name: &str) -> [f64; 16] {
    let u0 = u[0].clamp(0.0, 1.0);
    let tb_x = lerp_spec(ArticKey::TbX, u0);
    let tb_y = lerp_spec(ArticKey::TbY, u[1]);
    let tt_y = lerp_spec(ArticKey::TtY, u[2]);
    let jaw = lerp_spec(ArticKey::Jaw, u[3]);
    let lip_ap = lerp_spec(ArticKey::LipAp, u[4]);
    let velum = lerp_spec(ArticKey::Velum, u[5]);

    let mut tt_x = 5.6 + 0.95 * u0;
    let mut tt_curl = 0.0;
    if tt_y >= 9.55 {
        tt_x = if tb_x < 2.8 { 5.65 } else { 6.25 };
    } else if tt_y >= 8.65 {
        tt_x = if tb_x < 2.75 { 5.55 } else { 6.58 };
        if tb_x < 2.6 {
            tt_curl = 0.65;
        }
    } else if tt_y >= 8.1 {
        tt_x = 6.80;
    }

    let labiodental = if (-0.02..=0.14).contains(&lip_ap) && jaw < 0.65 { 0.85 } else { 0.0 };
    let lateral = if tt_y >= 9.55 && jaw > 0.55 && tb_x < 2.5 { 0.85 } else { 0.0 };
    let is_back_round = tb_x < 2.65 && lip_ap > 0.05 && lip_ap < 0.95;
    let lip_prot = if is_back_round { 0.65 } else { 0.0 };
    let lip_width = if is_back_round { 0.15 } else { 0.85 };

    let lung = if past_end || vad_p < 0.35 { 0.0 } else { u[6].clamp(0.0, 1.0) };
    let fold_u = u[7].clamp(0.0, 1.0);
    let abd_cm2 = if fold_u < 0.35 { 0.35 * (1.0 - fold_u / 0.35) } else { 0.0 };
    let breathiness = (abd_cm2 / 0.10).sqrt().max(0.15);
    let p_norm = if fold_u >= 0.35 { ((fold_u - 0.35) / 0.65).clamp(0.0, 1.0) } else { 0.35 };
    let f0_hz = if body_name == "female" {
        155.0 * 2.0f64.powf(p_norm)
    } else {
        90.0 * 2.0f64.powf(p_norm)
    };
    let tension = 0.42 + 0.30 * p_norm;

    [
        jaw, tb_x, tb_y, tt_x, tt_y, tt_curl, lip_ap, lip_prot, lip_width, labiodental,
        velum, lateral, lung, breathiness, tension, f0_hz,
    ]
}

/// Render 50 Hz 8D continuous articulatory trajectories through CHIMERA's 375 Hz physical solver.
pub fn tract(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let in_json = arg(a, 0, "tract.json");
    let out_name = arg(a, 1, "out/tract");
    let body_name = arg(a, 2, "male");
    let b = body(body_name)?;

    let raw = std::fs::read_to_string(in_json).map_err(|e| format!("{in_json}: {e}"))?;
    let data: NvcsTractInput =
        serde_json::from_str(&raw).map_err(|e| format!("{in_json} JSON: {e}"))?;
    if data.frames.is_empty() {
        return Err("Empty frames in tract JSON".into());
    }

    let fps = data.frame_rate_hz.max(1.0);
    let dur_s = (data.frames.len() as f64) / fps + 0.08;
    let total_samples = js_round(FS * dur_s) as usize;
    let mut out = vec![0f32; total_samples];

    let mut voice = HumanVoice::new(FS, b, 2);
    let mut curr = [0.0f64; 16];
    let mut initialized = false;

    for (blk_idx, block) in out.chunks_mut(128).enumerate() {
        let t_sec = (blk_idx as f64 * 128.0) / FS;
        let f_idx = ((t_sec * fps).floor() as usize).min(data.frames.len() - 1);
        let past_end = t_sec > (data.frames.len() as f64) / fps;
        let u = data.frames[f_idx];
        let vad_p = if f_idx < data.vad.len() { data.vad[f_idx] } else { 1.0 };

        let target = map_u8_to_targets(u, vad_p, past_end, body_name);
        if !initialized {
            curr = target;
            initialized = true;
        } else {
            for i in 0..16 {
                // Fast tracking: ArticulatorBank inside HumanVoice applies Task-Dynamics!
                let alpha = if i == 12 || i == 13 { 0.55 } else { 0.45 };
                curr[i] += alpha * (target[i] - curr[i]);
            }
        }

        let mut ap = chimera::anatomy::human::ArticPatch::default();
        ap.set(ArticKey::Jaw, curr[0])
            .set(ArticKey::TbX, curr[1])
            .set(ArticKey::TbY, curr[2])
            .set(ArticKey::TtX, curr[3])
            .set(ArticKey::TtY, curr[4])
            .set(ArticKey::TtCurl, curr[5])
            .set(ArticKey::LipAp, curr[6])
            .set(ArticKey::LipProt, curr[7])
            .set(ArticKey::LipWidth, curr[8])
            .set(ArticKey::Labiodental, curr[9])
            .set(ArticKey::Velum, curr[10])
            .set(ArticKey::Lateral, curr[11]);
        voice.set_articulation(&ap, Some(false));

        let mut sp = SourcePatch::default();
        sp.f0 = Some(curr[15]);
        sp.pressure = Some(7.5);
        sp.breathiness = Some(curr[13]);
        sp.tension = Some(curr[14]);
        sp.voiced = Some(true);
        voice.set_source(&sp);
        voice.set_gate(curr[12]);

        voice.render(block);
    }

    let file = wav_name(out_name);
    ctx.write_wav(&file, &out)?;
    println!(
        "wrote {file}  {} s  peak {}",
        fixed(total_samples as f64 / FS, 2),
        fixed(peak(&out), 3)
    );
    Ok(())
}

/// Plan an IPA utterance (or timed phrases) and dump 50 Hz 8D `effective` targets + WAV.
pub fn dump_tract(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let spec_json = arg(a, 0, "spec.json");
    let out_stem = arg(a, 1, "out/dumped");
    let body_name = arg(a, 2, "male");
    let b = body(body_name)?;
    let (f0_base, f0_min) = if body_name == "female" { (205.0, 155.0) } else { (118.0, 90.0) };

    let raw = std::fs::read_to_string(spec_json).map_err(|e| format!("{spec_json}: {e}"))?;
    let spec: NvcsDumpSpec = serde_json::from_str(&raw).map_err(|e| format!("{spec_json}: {e}"))?;

    let mut voice = HumanVoice::new(FS, b, 2);
    voice.set_source(&SourcePatch::f0(f0_base));

    let mut end_t = 0.2;
    if !spec.timed_phrases.is_empty() {
        for (phrase_t0, tsegs) in &spec.timed_phrases {
            let mut segs = Vec::new();
            for ts in tsegs {
                let mut parsed = tokenize_ipa(&ts.ipa);
                if parsed.is_empty() {
                    continue;
                }
                let per_d = (ts.dur / parsed.len() as f64).max(0.025);
                let p_len = parsed.len();
                for (k, sg) in parsed.iter_mut().enumerate() {
                    sg.dur = Some(per_d);
                    sg.stress = Some(ts.stress);
                    sg.word_end = Some(ts.word_end && k + 1 == p_len);
                }
                segs.extend(parsed);
            }
            if !segs.is_empty() {
                let plan = plan_utterance(
                    &segs,
                    &PlanOptions {
                        body: body_name.into(),
                        t0: *phrase_t0,
                        f0: Some(f0_base),
                        ..Default::default()
                    },
                );
                voice.schedule(&plan.gestures);
                if plan.end > end_t {
                    end_t = plan.end;
                }
            }
        }
    } else {
        let mut t0 = 0.06;
        for u in spec.ipa_utterance.split('/').map(str::trim).filter(|s| !s.is_empty()) {
            let segs = tokenize_ipa(u);
            let plan = plan_utterance(
                &segs,
                &PlanOptions {
                    body: body_name.into(),
                    t0,
                    f0: Some(f0_base),
                    ..Default::default()
                },
            );
            voice.schedule(&plan.gestures);
            t0 = plan.end + 0.18;
        }
        end_t = t0;
    }

    let total_dur = spec.total_duration_s.unwrap_or(end_t + 0.12);
    let total_samples = js_round(FS * total_dur) as usize;
    let mut out = vec![0f32; total_samples];
    let hop_samples = (FS / 50.0).round() as usize; // 960 samples = 20 ms
    let mut frames_8d: Vec<[f64; 8]> = Vec::new();
    let mut vad_vec: Vec<f64> = Vec::new();
    let k2 = b.scale * b.scale;

    let mut pos = 0usize;
    while pos < total_samples {
        let end = (pos + hop_samples).min(total_samples);
        render_blocks(&mut voice, &mut out[pos..end]);

        // Read `effective` target posture so downstream `render tract` applies Task-Dynamics once!
        let eff = voice.artic.effective;
        let u0 = inv_lerp_spec(ArticKey::TbX, eff.tb_x);
        let u1 = inv_lerp_spec(ArticKey::TbY, eff.tb_y);
        let u2 = inv_lerp_spec(ArticKey::TtY, eff.tt_y);
        let u3 = inv_lerp_spec(ArticKey::Jaw, eff.jaw);
        let u4 = inv_lerp_spec(ArticKey::LipAp, eff.lip_ap);
        let u5 = inv_lerp_spec(ArticKey::Velum, eff.velum);
        let u6 = voice.gate.clamp(0.0, 1.0);

        // Exact glottal abduction (cm^2 in template frame) + modal pitch encoding
        let abd_cm2 = (voice.glottis.params.abduction / k2 - 0.00225).max(0.0);
        let f0_now = voice.glottis.params.f0;
        let u7 = if abd_cm2 > 0.015 {
            0.35 * (1.0 - (abd_cm2 / 0.35).clamp(0.0, 1.0))
        } else {
            let p_norm = (f0_now / f0_min).max(1.0).log2().clamp(0.0, 1.0);
            0.35 + 0.65 * p_norm
        };

        frames_8d.push([u0, u1, u2, u3, u4, u5, u6, u7]);
        vad_vec.push(if u6 >= 0.08 { 1.0 } else { 0.0 });
        pos = end;
    }

    if !spec.skip_wav {
        let wav_file = wav_name(out_stem);
        ctx.write_wav(&wav_file, &out)?;
    }
    let json_out = serde_json::json!({
        "frame_rate_hz": 50.0,
        "frames": frames_8d,
        "vad": vad_vec,
    });
    std::fs::write(format!("{out_stem}.json"), serde_json::to_string(&json_out).unwrap())
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[derive(serde::Deserialize)]
struct NvcsHybridSpec {
    ipa_utterance: String,
    /// Continuous `[lung_u, fold_u]` prosody contour decoded by Stream B (`[0, 1]^2`).
    prosody_frames: Vec<[f64; 2]>,
}

/// Mode C Hybrid Renderer: Stream A IPA supraglottal score + Stream B continuous prosody/effort.
pub fn hybrid(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let spec_json = arg(a, 0, "hybrid.json");
    let out_name = arg(a, 1, "out/hybrid");
    let body_name = arg(a, 2, "male");
    let b = body(body_name)?;
    let f0_base = if body_name == "female" { 205.0 } else { 118.0 };

    let raw = std::fs::read_to_string(spec_json).map_err(|e| format!("{spec_json}: {e}"))?;
    let spec: NvcsHybridSpec =
        serde_json::from_str(&raw).map_err(|e| format!("{spec_json}: {e}"))?;
    if spec.prosody_frames.is_empty() {
        return Err("Empty prosody_frames in hybrid JSON".into());
    }

    let mut voice = HumanVoice::new(FS, b, 2);
    voice.set_source(&SourcePatch::f0(f0_base));

    let mut t0 = 0.06;
    for u in spec.ipa_utterance.split('/').map(str::trim).filter(|s| !s.is_empty()) {
        let segs = tokenize_ipa(u);
        let plan = plan_utterance(
            &segs,
            &PlanOptions {
                body: body_name.into(),
                t0,
                f0: Some(f0_base),
                ..Default::default()
            },
        );
        // Strip planner F0 so Stream B's cortical prosody contour drives fundamental frequency!
        let mut gestures = plan.gestures;
        for g in &mut gestures {
            g.targets.remove(chimera::control::score::ControlKey::F0);
        }
        gestures.retain(|g| !g.targets.is_empty());
        voice.schedule(&gestures);
        t0 = plan.end + 0.16;
    }

    let total_dur = t0 + 0.10;
    let total_samples = js_round(FS * total_dur) as usize;
    let mut out = vec![0f32; total_samples];
    let n_pros = spec.prosody_frames.len();

    let mut curr_lung = 0.55f64;
    let mut curr_f0 = f0_base;
    let mut curr_ten = 0.52f64;

    for (blk_idx, block) in out.chunks_mut(128).enumerate() {
        let frac = ((blk_idx as f64 * 128.0) / (total_samples.max(1) as f64)).clamp(0.0, 0.999999);
        let p_idx = ((frac * n_pros as f64).floor() as usize).min(n_pros - 1);
        let [lung_u, fold_u] = spec.prosody_frames[p_idx];

        let lung_clamped = lung_u.clamp(0.15, 1.0);
        let p_norm = if fold_u >= 0.35 {
            ((fold_u - 0.35) / 0.65).clamp(0.0, 1.0)
        } else {
            (fold_u / 0.35 * 0.35).clamp(0.0, 0.35)
        };
        let target_f0 = if body_name == "female" {
            165.0 * 2.0f64.powf(0.75 * p_norm)
        } else {
            95.0 * 2.0f64.powf(0.75 * p_norm)
        };
        let target_ten = 0.42 + 0.32 * p_norm;

        curr_lung += 0.35 * (lung_clamped - curr_lung);
        curr_f0 += 0.30 * (target_f0 - curr_f0);
        curr_ten += 0.30 * (target_ten - curr_ten);

        let mut sp = SourcePatch::default();
        sp.f0 = Some(curr_f0);
        sp.pressure = Some(5.4 + 4.2 * curr_lung);
        sp.tension = Some(curr_ten);
        voice.set_source(&sp);

        voice.render(block);
    }

    let file = wav_name(out_name);
    ctx.write_wav(&file, &out)?;
    Ok(())
}
"""


def _patch_once(path: Path, marker: str, target: str, replacement: str) -> None:
    text = path.read_text(encoding="utf-8")
    if marker in text:
        return
    if target not in text:
        raise RuntimeError(f"Expected anchor not found in {path.name}: {target!r}")
    path.write_text(text.replace(target, replacement, 1), encoding="utf-8")


def main() -> None:
    if not VENDOR_DIR.exists():
        raise FileNotFoundError(f"CHIMERA vendor checkout not found at {VENDOR_DIR}")

    subprocess.run(
        ["git", "-C", str(VENDOR_DIR), "checkout", "--", "."],
        check=True,
        capture_output=True,
    )

    # 1. Exclude DAW VST/CLAP plugin crate
    cargo_toml = VENDOR_DIR / "Cargo.toml"
    cargo_txt = cargo_toml.read_text(encoding="utf-8")
    if '"crates/chimera-plugin"' in cargo_txt and "exclude =" not in cargo_txt:
        old_members = (
            'members = ["crates/chimera", "crates/chimera-wasm", '
            '"crates/chimera-cli", "crates/chimera-plugin"]'
        )
        new_members = (
            'members = ["crates/chimera", "crates/chimera-wasm", "crates/chimera-cli"]\n'
            'exclude = ["crates/chimera-plugin"]'
        )
        cargo_txt = cargo_txt.replace(old_members, new_members)
        cargo_toml.write_text(cargo_txt, encoding="utf-8")

    # 2. Copy tracked TypeScript bridge module
    dst_bridge = VENDOR_DIR / "src" / "ui" / "neuroBridge.ts"
    shutil.copyfile(BRIDGE_SRC, dst_bridge)

    # 3. Extend worklet protocol union
    protocol_ts = VENDOR_DIR / "src" / "worklet" / "protocol.ts"
    _patch_once(
        protocol_ts,
        "nvcsTract",
        '  | { type: "beatHit"; id: string; note?: number; accent?: number };',
        '  | { type: "beatHit"; id: string; note?: number; accent?: number }\n'
        "  | {\n"
        '      type: "nvcsTract";\n'
        "      tbX: number;\n"
        "      tbY: number;\n"
        "      ttX: number;\n"
        "      ttY: number;\n"
        "      ttCurl: number;\n"
        "      jaw: number;\n"
        "      lipAp: number;\n"
        "      lipProt: number;\n"
        "      lipWidth: number;\n"
        "      labiodental: number;\n"
        "      velum: number;\n"
        "      lungPressure: number;\n"
        "      breathiness: number;\n"
        "      tension: number;\n"
        "      f0: number;\n"
        "      hybridOnly: boolean;\n"
        "    };",
    )

    # 4. Add zero-allocation 375 Hz parameter ramping & 100 ms watchdog inside AudioWorklet
    processor_ts = VENDOR_DIR / "src" / "worklet" / "processor.ts"
    _patch_once(
        processor_ts,
        "nvcsActive",
        "  private creature: CreatureInfo | null = null;",
        "  private creature: CreatureInfo | null = null;\n"
        "  private nvcsActive = false;\n"
        "  private nvcsHybridOnly = false;\n"
        "  private nvcsBlocksSinceMsg = 0;\n"
        "  private readonly nvcsCurr = new Float64Array(15);\n"
        "  private readonly nvcsTarget = new Float64Array(15);",
    )
    _patch_once(
        processor_ts,
        'case "nvcsTract":',
        '      case "stopSpeech":\n        x.engine_stop_speech(h);\n        break;',
        '      case "stopSpeech":\n'
        "        x.engine_stop_speech(h);\n"
        "        this.nvcsActive = false;\n"
        "        break;\n"
        '      case "nvcsTract": {\n'
        "        this.nvcsTarget[0] = m.jaw;\n"
        "        this.nvcsTarget[1] = m.tbX;\n"
        "        this.nvcsTarget[2] = m.tbY;\n"
        "        this.nvcsTarget[3] = m.ttX;\n"
        "        this.nvcsTarget[4] = m.ttY;\n"
        "        this.nvcsTarget[5] = m.ttCurl;\n"
        "        this.nvcsTarget[6] = m.lipAp;\n"
        "        this.nvcsTarget[7] = m.lipProt;\n"
        "        this.nvcsTarget[8] = m.lipWidth;\n"
        "        this.nvcsTarget[9] = m.labiodental;\n"
        "        this.nvcsTarget[10] = m.velum;\n"
        "        this.nvcsTarget[11] = m.lungPressure;\n"
        "        this.nvcsTarget[12] = m.breathiness;\n"
        "        this.nvcsTarget[13] = m.tension;\n"
        "        this.nvcsTarget[14] = m.f0;\n"
        "        this.nvcsHybridOnly = m.hybridOnly;\n"
        "        if (!this.nvcsActive) {\n"
        "          this.nvcsCurr.set(this.nvcsTarget);\n"
        "          this.nvcsActive = true;\n"
        "        }\n"
        "        this.nvcsBlocksSinceMsg = 0;\n"
        "        break;\n"
        "      }",
    )
    _patch_once(
        processor_ts,
        "this.stepNvcsRamp()",
        "    try {\n      const p = this.x.engine_render(this.h, ch0.length);",
        "    if (this.nvcsActive) this.stepNvcsRamp();\n"
        "    try {\n      const p = this.x.engine_render(this.h, ch0.length);",
    )
    _patch_once(
        processor_ts,
        "private stepNvcsRamp(): void",
        "  /** The human voice's telemetry block → the message the UI reads. */",
        "  /** 375 Hz first-order tract ramping + 100 ms lung-pressure watchdog. */\n"
        "  private stepNvcsRamp(): void {\n"
        "    this.nvcsBlocksSinceMsg += 1;\n"
        "    if (this.nvcsBlocksSinceMsg > 38) {\n"
        "      this.nvcsTarget[11] *= 0.91;\n"
        "      if (this.nvcsTarget[11] < 1e-3) {\n"
        "        this.nvcsTarget[11] = 0;\n"
        "      }\n"
        "    }\n"
        "    for (let i = 0; i < 15; i++) {\n"
        "      const alpha = (i === 11 || i === 12) ? 0.55 : 0.45;\n"
        "      this.nvcsCurr[i] += alpha * (this.nvcsTarget[i] - this.nvcsCurr[i]);\n"
        "    }\n"
        "    const x = this.x, h = this.h;\n"
        "    if (!this.nvcsHybridOnly) {\n"
        "      const av = this.values();\n"
        "      av[0] = this.nvcsCurr[0];   // jaw\n"
        "      av[1] = this.nvcsCurr[1];   // tbX\n"
        "      av[2] = this.nvcsCurr[2];   // tbY\n"
        "      av[3] = this.nvcsCurr[3];   // ttX\n"
        "      av[4] = this.nvcsCurr[4];   // ttY\n"
        "      av[5] = this.nvcsCurr[5];   // ttCurl\n"
        "      av[7] = this.nvcsCurr[6];   // lipAp\n"
        "      av[8] = this.nvcsCurr[7];   // lipProt\n"
        "      av[9] = this.nvcsCurr[8];   // lipWidth\n"
        "      av[10] = this.nvcsCurr[9];  // labiodental\n"
        "      av[11] = this.nvcsCurr[10]; // velum\n"
        "      x.engine_set_artic(h, 0);   // tip_free=0\n"
        "    }\n"
        "    const sv = this.values();\n"
        "    sv.fill(NaN);\n"
        "    if (this.nvcsHybridOnly) {\n"
        "      sv[0] = this.nvcsCurr[14];              // brain-decoded F0\n"
        "      sv[2] = 5.4 + 4.2 * this.nvcsCurr[11];  // brain-decoded subglottal effort!\n"
        "      sv[4] = this.nvcsCurr[13];              // vocal tension\n"
        "      x.engine_set_source(h);\n"
        "    } else {\n"
        "      sv[0] = this.nvcsCurr[14]; // f0\n"
        "      sv[2] = 7.5;               // constant physiological subglottal supply (cmH2O)\n"
        "      sv[3] = this.nvcsCurr[12]; // breathiness -> continuous glottal abduction!\n"
        "      sv[4] = this.nvcsCurr[13]; // tension\n"
        "      sv[10] = 1;                // voiced=true (abduction handles voiceless/VOT!)\n"
        "      x.engine_set_source(h);\n"
        "      x.engine_set_gate(h, this.nvcsCurr[11]);\n"
        "    }\n"
        "  }\n\n"
        "  /** The human voice's telemetry block → the message the UI reads. */",
    )

    # 5. Add direct low-jitter port sender to AudioEngine.ts
    audio_engine_ts = VENDOR_DIR / "src" / "audio" / "AudioEngine.ts"
    _patch_once(
        audio_engine_ts,
        "nvcsDirectTract(",
        '  gate(level: number): void {\n    this.send({ type: "gate", level });\n  }',
        '  gate(level: number): void {\n    this.send({ type: "gate", level });\n  }\n\n'
        "  nvcsDirectTract(p: {\n"
        "    tbX: number;\n"
        "    tbY: number;\n"
        "    ttX: number;\n"
        "    ttY: number;\n"
        "    ttCurl: number;\n"
        "    jaw: number;\n"
        "    lipAp: number;\n"
        "    lipProt: number;\n"
        "    lipWidth: number;\n"
        "    labiodental: number;\n"
        "    velum: number;\n"
        "    lungPressure: number;\n"
        "    breathiness: number;\n"
        "    tension: number;\n"
        "    f0: number;\n"
        "    hybridOnly: boolean;\n"
        "  }): void {\n"
        '    this.send({ type: "nvcsTract", ...p });\n'
        "  }",
    )

    # 6. Auto-attach WebSocket bridge when UI mounts
    mount_ts = VENDOR_DIR / "src" / "ui" / "mount.tsx"
    _patch_once(
        mount_ts,
        "attachNeuroVocalBridge",
        'import { inPlugin } from "../audio/pluginBridge.ts";',
        'import { inPlugin } from "../audio/pluginBridge.ts";\n'
        'import { attachNeuroVocalBridge } from "./neuroBridge.ts";',
    )
    _patch_once(
        mount_ts,
        "attachNeuroVocalBridge()",
        "  (window as unknown as { __chimeraEngine: typeof engine }).__chimeraEngine = engine;",
        "  (window as unknown as { __chimeraEngine: typeof engine }).__chimeraEngine = engine;\n"
        "  if (!inPlugin) attachNeuroVocalBridge();",
    )

    # 7. Extend chimera-cli with `render tract`, `render dump-tract`, and `render hybrid`
    cli_main_rs = VENDOR_DIR / "crates" / "chimera-cli" / "src" / "main.rs"
    _patch_once(
        cli_main_rs,
        '"tract" => render::tract',
        '                "vowels" => render::vowels(&ctx, rest),',
        '                "vowels" => render::vowels(&ctx, rest),\n'
        '                "tract" => render::tract(&ctx, rest),\n'
        '                "dump-tract" => render::dump_tract(&ctx, rest),\n'
        '                "hybrid" => render::hybrid(&ctx, rest),',
    )
    cli_render_rs = VENDOR_DIR / "crates" / "chimera-cli" / "src" / "render.rs"
    render_txt = cli_render_rs.read_text(encoding="utf-8")
    if "pub fn tract(" not in render_txt:
        cli_render_rs.write_text(render_txt + RUST_RENDER_TRACT_FN, encoding="utf-8")

    print("[OK] Applied upgraded CHIMERA 8D continuous abduction/VOT bridge + dump-tract CLI.")


if __name__ == "__main__":
    main()
