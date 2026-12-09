import { haptics } from './haptics';

/**
 * Zero-asset Web Audio API synthesizer for tactile poker sound effects.
 */
class SoundEngine {
  private ctx: AudioContext | null = null;
  private enabled = true;

  setEnabled(enabled: boolean): void {
    this.enabled = enabled;
  }

  private getCtx(): AudioContext | null {
    if (!this.enabled || typeof window === 'undefined') return null;
    if (!this.ctx) {
      const AC =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext })
          .webkitAudioContext;
      if (!AC) return null;
      this.ctx = new AC();
    }
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  private tone(
    freq: number,
    endFreq: number,
    durationSec: number,
    type: OscillatorType = 'triangle',
    gainPeak = 0.08,
    delaySec = 0,
  ): void {
    const ctx = this.getCtx();
    if (!ctx) return;
    try {
      const now = ctx.currentTime + delaySec;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = type;
      osc.frequency.setValueAtTime(freq, now);
      osc.frequency.exponentialRampToValueAtTime(Math.max(20, endFreq), now + durationSec);
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(gainPeak, now + 0.008);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + durationSec);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now);
      osc.stop(now + durationSec + 0.01);
    } catch {
      // Ignore audio failures on locked devices
    }
  }

  playCardSnap(): void {
    haptics.cardSnap();
    this.tone(420, 140, 0.055, 'triangle', 0.07);
  }

  playDeal(): void {
    this.tone(280, 540, 0.06, 'sine', 0.045, 0);
    this.tone(320, 620, 0.06, 'sine', 0.045, 0.04);
  }

  playSetHand(): void {
    haptics.confirm();
    this.tone(523.25, 523.25, 0.07, 'sine', 0.065, 0);
    this.tone(659.25, 659.25, 0.1, 'sine', 0.07, 0.055);
  }

  playFoul(): void {
    haptics.error();
    this.tone(190, 110, 0.18, 'sawtooth', 0.07, 0);
    this.tone(145, 95, 0.22, 'sawtooth', 0.06, 0.1);
  }

  playFantasyland(): void {
    haptics.celebrate();
    this.tone(523.25, 523.25, 0.12, 'triangle', 0.07, 0);
    this.tone(659.25, 659.25, 0.12, 'triangle', 0.07, 0.08);
    this.tone(783.99, 783.99, 0.14, 'triangle', 0.08, 0.16);
    this.tone(1046.5, 1046.5, 0.25, 'sine', 0.085, 0.24);
  }

  playWin(): void {
    haptics.tap();
    this.tone(440, 440, 0.09, 'sine', 0.06, 0);
    this.tone(554.37, 554.37, 0.1, 'sine', 0.065, 0.07);
    this.tone(659.25, 659.25, 0.16, 'sine', 0.07, 0.14);
  }

  playLose(): void {
    this.tone(330, 260, 0.12, 'sine', 0.05, 0);
    this.tone(247, 196, 0.16, 'sine', 0.05, 0.09);
  }
}

export const soundFx = new SoundEngine();
