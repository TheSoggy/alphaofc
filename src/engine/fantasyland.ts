import type { Card } from './cards';
import {
  CAT_FLUSH,
  CAT_FULL_HOUSE,
  CAT_HIGH_CARD,
  CAT_ONE_PAIR,
  CAT_QUADS,
  CAT_STRAIGHT,
  CAT_TRIPS,
  CAT_TWO_PAIR,
  botRoyalty,
  eval3,
  eval5,
  evaluateBoard,
  midRoyalty,
  scoreCategory,
  scoreV0,
  scoreV1,
  topRoyalty,
} from './evaluator';
import type { BoardEval, FantasylandMove, FLMode, GameMode } from './types';

export interface FantasylandSolveResult {
  move: FantasylandMove;
  evalResult: BoardEval;
  objectiveValue: number;
  nodesVisited: number;
  elapsedMs: number;
  timedOut: boolean;
}

export function getStayFLEV(gameMode: GameMode): number {
  return gameMode.startsWith('pineapple') ? 8.7 : 8.5;
}

/**
 * Calibrated row win probability [0..1] for an individual row score.
 * Used both by the Fantasyland solver and terminal rollout/heuristic valuation.
 */
export function estimateRowWinProb(
  row: 0 | 1 | 2,
  score: number,
  oppInFL = false,
): number {
  const cat = scoreCategory(score);
  const v0 = scoreV0(score);
  const v1 = scoreV1(score);

  let p = 0.5;
  if (row === 0) {
    // Top row (3 cards)
    if (cat === CAT_HIGH_CARD) {
      if (v0 === 14) p = 0.36 + Math.max(0, v1 - 7) * 0.015;
      else if (v0 === 13) p = 0.24 + Math.max(0, v1 - 6) * 0.012;
      else if (v0 === 12) p = 0.15 + Math.max(0, v1 - 5) * 0.01;
      else p = 0.03 + Math.max(0, v0 - 5) * 0.015;
    } else if (cat === CAT_ONE_PAIR) {
      if (v0 <= 5) p = 0.48 + (v0 - 2) * 0.035;
      else if (v0 <= 11) p = 0.63 + (v0 - 6) * 0.038;
      else p = 0.87 + (v0 - 12) * 0.035;
    } else {
      // Trips on Top
      p = 0.985 + (v0 - 2) * 0.001;
    }
  } else if (row === 1) {
    // Middle row (5 cards)
    switch (cat) {
      case CAT_HIGH_CARD:
        p = 0.015 + Math.max(0, v0 - 8) * 0.006;
        break;
      case CAT_ONE_PAIR:
        p = 0.08 + (v0 - 2) * 0.026;
        break;
      case CAT_TWO_PAIR:
        p = 0.45 + (v0 - 3) * 0.025 + (v1 - 2) * 0.003;
        break;
      case CAT_TRIPS:
        p = 0.77 + (v0 - 2) * 0.009;
        break;
      case CAT_STRAIGHT:
        p = 0.895 + (v0 - 5) * 0.004;
        break;
      case CAT_FLUSH:
        p = 0.94 + (v0 - 7) * 0.004;
        break;
      case CAT_FULL_HOUSE:
        p = 0.978 + (v0 - 2) * 0.0012;
        break;
      case CAT_QUADS:
        p = 0.995 + (v0 - 2) * 0.0003;
        break;
      default:
        p = 0.9995;
        break;
    }
  } else {
    // Bottom row (5 cards)
    switch (cat) {
      case CAT_HIGH_CARD:
        p = 0.005;
        break;
      case CAT_ONE_PAIR:
        p = 0.025 + (v0 - 2) * 0.005;
        break;
      case CAT_TWO_PAIR:
        p = 0.11 + (v0 - 3) * 0.022 + (v1 - 2) * 0.003;
        break;
      case CAT_TRIPS:
        p = 0.39 + (v0 - 2) * 0.014;
        break;
      case CAT_STRAIGHT:
        p = 0.59 + (v0 - 5) * 0.014;
        break;
      case CAT_FLUSH:
        p = 0.75 + (v0 - 7) * 0.015;
        break;
      case CAT_FULL_HOUSE:
        p = 0.88 + (v0 - 2) * 0.008;
        break;
      case CAT_QUADS:
        p = 0.985 + (v0 - 2) * 0.0008;
        break;
      default:
        p = 0.9985;
        break;
    }
  }

  p = Math.min(0.9999, Math.max(0.001, p));
  return oppInFL ? Math.pow(p, 1.35) : p;
}

/**
 * Exact Branch-and-Bound Fantasyland solver for 13..17 cards.
 * Maximizes expected royalties + stay-in-FL bonus (counted at most once)
 * + row win equity + scoop expectation, subject to Bot >= Mid >= Top.
 */
export function solveFantasyland(
  cards: readonly Card[],
  options?: {
    gameMode?: GameMode;
    flMode?: FLMode;
    oppInFL?: boolean;
    numOpponents?: number;
    timeBudgetMs?: number;
  },
): FantasylandSolveResult {
  const start = performance.now();
  const n = cards.length;
  if (n < 13 || n > 17) {
    throw new Error(`Fantasyland solver expects 13..17 cards, got ${n}`);
  }

  const gameMode = options?.gameMode ?? 'pineapple';
  const flMode = options?.flMode ?? 'progressive';
  const oppInFL = options?.oppInFL ?? false;
  const numOpponents = Math.max(1, options?.numOpponents ?? 1);
  const timeBudgetMs = options?.timeBudgetMs ?? 500;
  const stayEV = getStayFLEV(gameMode) * numOpponents;

  // Enumerate all C(n, 5) five-card hands.
  // Max C(17, 5) = 6188; Max C(17, 3) = 680.
  const max5 = 6188;
  const max3 = 680;

  const mask5 = new Int32Array(max5);
  const score5 = new Int32Array(max5);
  const cat5 = new Uint8Array(max5);
  const botBase = new Float64Array(max5);
  const midBase = new Float64Array(max5);
  const botStay = new Uint8Array(max5);
  const pBotArr = new Float64Array(max5);
  const pMidArr = new Float64Array(max5);
  const c5a = new Uint8Array(max5);
  const c5b = new Uint8Array(max5);
  const c5c = new Uint8Array(max5);
  const c5d = new Uint8Array(max5);
  const c5e = new Uint8Array(max5);

  const maxMidByCat = new Float64Array(9);
  maxMidByCat.fill(-1e9);

  let count5 = 0;
  for (let i0 = 0; i0 < n - 4; i0++) {
    const k0 = cards[i0];
    const m0 = 1 << i0;
    for (let i1 = i0 + 1; i1 < n - 3; i1++) {
      const k1 = cards[i1];
      const m1 = m0 | (1 << i1);
      for (let i2 = i1 + 1; i2 < n - 2; i2++) {
        const k2 = cards[i2];
        const m2 = m1 | (1 << i2);
        for (let i3 = i2 + 1; i3 < n - 1; i3++) {
          const k3 = cards[i3];
          const m3 = m2 | (1 << i3);
          for (let i4 = i3 + 1; i4 < n; i4++) {
            const sc = eval5(k0, k1, k2, k3, cards[i4]);
            const cat = scoreCategory(sc);
            const pB = estimateRowWinProb(2, sc, oppInFL);
            const pM = estimateRowWinProb(1, sc, oppInFL);
            const mb = (midRoyalty(sc) + (2 * pM - 1)) * numOpponents;

            mask5[count5] = m3 | (1 << i4);
            score5[count5] = sc;
            cat5[count5] = cat;
            botBase[count5] = (botRoyalty(sc) + (2 * pB - 1)) * numOpponents;
            midBase[count5] = mb;
            botStay[count5] = cat >= CAT_QUADS ? 1 : 0;
            pBotArr[count5] = pB;
            pMidArr[count5] = pM;
            c5a[count5] = i0;
            c5b[count5] = i1;
            c5c[count5] = i2;
            c5d[count5] = i3;
            c5e[count5] = i4;
            if (mb > maxMidByCat[cat]) maxMidByCat[cat] = mb;
            count5++;
          }
        }
      }
    }
  }
  for (let c = 1; c < 9; c++) {
    if (maxMidByCat[c - 1] > maxMidByCat[c]) maxMidByCat[c] = maxMidByCat[c - 1];
  }

  // Enumerate all C(n, 3) three-card hands and build direct mask lookup.
  const mask3 = new Int32Array(max3);
  const score3 = new Int32Array(max3);
  const topBase = new Float64Array(max3);
  const topStay = new Uint8Array(max3);
  const pTopArr = new Float64Array(max3);
  const c3a = new Uint8Array(max3);
  const c3b = new Uint8Array(max3);
  const c3c = new Uint8Array(max3);
  const topIndexByMask = new Int32Array(1 << n);
  topIndexByMask.fill(-1);

  const maxTopBaseByCat = new Float64Array(9);
  const maxTopStayByCat = new Float64Array(9);
  maxTopBaseByCat.fill(-1e9);
  maxTopStayByCat.fill(-1e9);

  let count3 = 0;
  for (let i0 = 0; i0 < n - 2; i0++) {
    const k0 = cards[i0];
    const m0 = 1 << i0;
    for (let i1 = i0 + 1; i1 < n - 1; i1++) {
      const k1 = cards[i1];
      const m1 = m0 | (1 << i1);
      for (let i2 = i1 + 1; i2 < n; i2++) {
        const sc = eval3(k0, k1, cards[i2]);
        const cat = scoreCategory(sc);
        const pT = estimateRowWinProb(0, sc, oppInFL);
        const tb = (topRoyalty(sc) + (2 * pT - 1)) * numOpponents;
        const st = cat === CAT_TRIPS ? 1 : 0;
        const m = m1 | (1 << i2);

        mask3[count3] = m;
        score3[count3] = sc;
        topBase[count3] = tb;
        topStay[count3] = st;
        pTopArr[count3] = pT;
        c3a[count3] = i0;
        c3b[count3] = i1;
        c3c[count3] = i2;
        topIndexByMask[m] = count3;

        if (tb > maxTopBaseByCat[cat]) maxTopBaseByCat[cat] = tb;
        const tws = tb + (st ? stayEV : 0);
        if (tws > maxTopStayByCat[cat]) maxTopStayByCat[cat] = tws;
        count3++;
      }
    }
  }
  for (let c = 1; c < 9; c++) {
    if (maxTopBaseByCat[c - 1] > maxTopBaseByCat[c]) {
      maxTopBaseByCat[c] = maxTopBaseByCat[c - 1];
    }
    if (maxTopStayByCat[c - 1] > maxTopStayByCat[c]) {
      maxTopStayByCat[c] = maxTopStayByCat[c - 1];
    }
  }

  const maxScoop = 3.0 * numOpponents;
  const botUpper = new Float64Array(count5);
  const botOrder = new Int32Array(count5);
  const midOrder = new Int32Array(count5);
  for (let i = 0; i < count5; i++) {
    botOrder[i] = i;
    midOrder[i] = i;
    const bc = cat5[i];
    const topCap = botStay[i]
      ? stayEV + maxTopBaseByCat[bc]
      : maxTopStayByCat[bc];
    botUpper[i] = botBase[i] + maxMidByCat[bc] + topCap + maxScoop;
  }

  botOrder.sort((a, b) => botUpper[b] - botUpper[a]);
  midOrder.sort((a, b) => midBase[b] - midBase[a]);

  const fullMask = (1 << n) - 1;
  const remCount = n - 10;
  const remBitMasks = new Int32Array(remCount);

  let bestB = -1;
  let bestM = -1;
  let bestT = -1;
  let bestTotal = -1e9;
  let nodesVisited = 0;
  let timedOut = false;

  for (let bi = 0; bi < count5; bi++) {
    const b = botOrder[bi];
    if (botUpper[b] <= bestTotal) break;
    if (bestB >= 0 && (bi & 127) === 127 && performance.now() - start > timeBudgetMs) {
      timedOut = true;
      break;
    }

    const bm = mask5[b];
    const bScore = score5[b];
    const bc = cat5[b];
    const bBase = botBase[b];
    const bStay = botStay[b];
    const pB = pBotArr[b];
    const qB = 1 - pB;
    const topCapForB = bStay
      ? stayEV + maxTopBaseByCat[bc]
      : maxTopStayByCat[bc];
    const bPlusTopCap = bBase + topCapForB + maxScoop;

    for (let mi = 0; mi < count5; mi++) {
      const m = midOrder[mi];
      if (bPlusTopCap + midBase[m] <= bestTotal) break;

      const mScore = score5[m];
      if (bScore < mScore) continue;

      const mc = cat5[m];
      const topCapForM = bStay
        ? stayEV + maxTopBaseByCat[mc]
        : maxTopStayByCat[mc];
      const bmBase = bBase + midBase[m];
      if (bmBase + topCapForM + maxScoop <= bestTotal) continue;

      const mm = mask5[m];
      if ((bm & mm) !== 0) continue;

      // Extract remaining N-10 card bitmasks.
      let rem = fullMask ^ bm ^ mm;
      let rIdx = 0;
      while (rem !== 0) {
        const lsb = rem & -rem;
        remBitMasks[rIdx++] = lsb;
        rem ^= lsb;
      }

      const pM = pMidArr[m];
      const qM = 1 - pM;
      const pBM = pB * pM;
      const qBM = qB * qM;

      for (let i = 0; i < remCount - 2; i++) {
        const ri = remBitMasks[i];
        for (let j = i + 1; j < remCount - 1; j++) {
          const rij = ri | remBitMasks[j];
          for (let k = j + 1; k < remCount; k++) {
            nodesVisited++;
            const t = topIndexByMask[rij | remBitMasks[k]];
            if (mScore < score3[t]) continue;

            const stayBonus = bStay || topStay[t] ? stayEV : 0;
            const pT = pTopArr[t];
            const scoopEV = maxScoop * (pBM * pT - qBM * (1 - pT));
            const total = bmBase + topBase[t] + stayBonus + scoopEV;

            if (total > bestTotal) {
              bestTotal = total;
              bestB = b;
              bestM = m;
              bestT = t;
            }
          }
        }
      }
    }
  }

  // Fallback only if no non-fouling partition existed (practically impossible for 13..17 cards).
  if (bestB < 0) {
    bestB = botOrder[0];
    for (let mi = 0; mi < count5; mi++) {
      const m = midOrder[mi];
      if ((mask5[bestB] & mask5[m]) === 0) {
        bestM = m;
        break;
      }
    }
    const rem = fullMask ^ mask5[bestB] ^ mask5[bestM];
    for (let t = 0; t < count3; t++) {
      if ((mask3[t] & rem) === mask3[t]) {
        bestT = t;
        break;
      }
    }
  }

  const bot = [
    cards[c5a[bestB]],
    cards[c5b[bestB]],
    cards[c5c[bestB]],
    cards[c5d[bestB]],
    cards[c5e[bestB]],
  ];
  const mid = [
    cards[c5a[bestM]],
    cards[c5b[bestM]],
    cards[c5c[bestM]],
    cards[c5d[bestM]],
    cards[c5e[bestM]],
  ];
  const top = [cards[c3a[bestT]], cards[c3b[bestT]], cards[c3c[bestT]]];

  const usedMask = mask5[bestB] | mask5[bestM] | mask3[bestT];
  const discards: Card[] = [];
  for (let i = 0; i < n; i++) {
    if ((usedMask & (1 << i)) === 0) {
      discards.push(cards[i]);
    }
  }

  const evalResult = evaluateBoard(top, mid, bot, gameMode, flMode);
  const elapsedMs = performance.now() - start;

  return {
    move: { top, mid, bot, discards },
    evalResult,
    objectiveValue: bestTotal,
    nodesVisited,
    elapsedMs,
    timedOut,
  };
}
