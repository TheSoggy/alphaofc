/**
 * Lightweight tactile feedback helper backed by the Vibration API.
 * Safe no-op in desktop browsers and non-browser test runners.
 */
function vibrate(pattern: number | number[]): void {
  if (typeof navigator === 'undefined' || typeof navigator.vibrate !== 'function') {
    return;
  }
  try {
    navigator.vibrate(pattern);
  } catch {
    // Ignore permission or platform failures
  }
}

export const haptics = {
  tap(): void {
    vibrate(6);
  },
  cardSnap(): void {
    vibrate(10);
  },
  confirm(): void {
    vibrate(16);
  },
  error(): void {
    vibrate([20, 35, 20]);
  },
  celebrate(): void {
    vibrate([12, 28, 12, 28, 22]);
  },
};
