import type { Card } from './cards';
import { isJoker, rankLabel, rankWord } from './cards';
import type {
  BoardEval,
  FLMode,
  GameMode,
  MultiShowdownResult,
  ShowdownResult,
} from './types';
import { isPineapple } from './types';

/**
 * Hand score layout (24-bit positive integer):
 *   (cat << 20) | (v0 << 16) | (v1 << 12) | (v2 << 8) | (v3 << 4) | v4
 *
 * Categories:
 *   0: High Card
 *   1: One Pair
 *   2: Two Pair
 *   3: Three of a Kind
 *   4: Straight
 *   5: Flush
 *   6: Full House
 *   7: Four of a Kind
 *   8: Straight Flush
 */
export const CAT_HIGH_CARD = 0;
export const CAT_ONE_PAIR = 1;
export const CAT_TWO_PAIR = 2;
export const CAT_TRIPS = 3;
export const CAT_STRAIGHT = 4;
export const CAT_FLUSH = 5;
export const CAT_FULL_HOUSE = 6;
export const CAT_QUADS = 7;
export const CAT_STRAIGHT_FLUSH = 8;

const POPCOUNT = new Uint8Array(8192);
const FLUSH_SCORE = new Int32Array(8192);
const UNIQUE5_SCORE = new Int32Array(8192);

const STRAIGHT_MASKS: ReadonlyArray<{ mask: number; highRank: number }> = [
  { mask: 0b1111100000000, highRank: 14 }, // A-K-Q-J-T
  { mask: 0b0111110000000, highRank: 13 }, // K-Q-J-T-9
  { mask: 0b0011111000000, highRank: 12 }, // Q-J-T-9-8
  { mask: 0b0001111100000, highRank: 11 }, // J-T-9-8-7
  { mask: 0b0000111110000, highRank: 10 }, // T-9-8-7-6
  { mask: 0b0000011111000, highRank: 9 },  // 9-8-7-6-5
  { mask: 0b0000001111100, highRank: 8 },  // 8-7-6-5-4
  { mask: 0b0000000111110, highRank: 7 },  // 7-6-5-4-3
  { mask: 0b0000000011111, highRank: 6 },  // 6-5-4-3-2
  { mask: 0b1000000001111, highRank: 5 },  // A-5-4-3-2 (Wheel)
];

(function initTables() {
  for (let mask = 0; mask < 8192; mask++) {
    let bits = 0;
    let m = mask;
    while (m) {
      bits += m & 1;
      m >>>= 1;
    }
    POPCOUNT[mask] = bits;
    if (bits !== 5) continue;

    // Check straight
    let straightHigh = 0;
    for (let i = 0; i < STRAIGHT_MASKS.length; i++) {
      if (mask === STRAIGHT_MASKS[i].mask) {
        straightHigh = STRAIGHT_MASKS[i].highRank;
        break;
      }
    }

    if (straightHigh > 0) {
      FLUSH_SCORE[mask] = (CAT_STRAIGHT_FLUSH << 20) | (straightHigh << 16);
      UNIQUE5_SCORE[mask] = (CAT_STRAIGHT << 20) | (straightHigh << 16);
    } else {
      let packed = 0;
      let shift = 16;
      for (let r = 12; r >= 0; r--) {
        if ((mask & (1 << r)) !== 0) {
          packed |= (r + 2) << shift;
          shift -= 4;
        }
      }
      FLUSH_SCORE[mask] = (CAT_FLUSH << 20) | packed;
      UNIQUE5_SCORE[mask] = (CAT_HIGH_CARD << 20) | packed;
    }
  }
})();

export function scoreCategory(score: number): number {
  return (score >>> 20) & 0xf;
}

export function scoreV0(score: number): number {
  return (score >>> 16) & 0xf;
}

export function scoreV1(score: number): number {
  return (score >>> 12) & 0xf;
}

export function scoreV2(score: number): number {
  return (score >>> 8) & 0xf;
}

/**
 * Evaluate a 5-card poker hand (Middle or Bottom row) into a comparable integer.
 * Zero allocations.
 */
function eval5Natural(c0: Card, c1: Card, c2: Card, c3: Card, c4: Card): number {
  const s0 = c0 & 3;
  const isFlush =
    (c1 & 3) === s0 &&
    (c2 & 3) === s0 &&
    (c3 & 3) === s0 &&
    (c4 & 3) === s0;

  const r0i = c0 >> 2;
  const r1i = c1 >> 2;
  const r2i = c2 >> 2;
  const r3i = c3 >> 2;
  const r4i = c4 >> 2;

  const rankMask =
    (1 << r0i) | (1 << r1i) | (1 << r2i) | (1 << r3i) | (1 << r4i);

  if (isFlush) {
    return FLUSH_SCORE[rankMask];
  }
  if (POPCOUNT[rankMask] === 5) {
    return UNIQUE5_SCORE[rankMask];
  }

  // Convert to ranks 2..14 and sort descending via 9-comparator network.
  let a = r0i + 2;
  let b = r1i + 2;
  let c = r2i + 2;
  let d = r3i + 2;
  let e = r4i + 2;
  let t: number;

  if (a < b) { t = a; a = b; b = t; }
  if (d < e) { t = d; d = e; e = t; }
  if (c < e) { t = c; c = e; e = t; }
  if (c < d) { t = c; c = d; d = t; }
  if (a < d) { t = a; a = d; d = t; }
  if (a < c) { t = a; a = c; c = t; }
  if (b < e) { t = b; b = e; e = t; }
  if (b < d) { t = b; b = d; d = t; }
  if (b < c) { t = b; b = c; c = t; }

  // Quads (4 + 1)
  if (a === d) {
    return (CAT_QUADS << 20) | (a << 16) | (e << 12);
  }
  if (b === e) {
    return (CAT_QUADS << 20) | (b << 16) | (a << 12);
  }

  // Full House (3 + 2)
  if (a === c && d === e) {
    return (CAT_FULL_HOUSE << 20) | (a << 16) | (d << 12);
  }
  if (a === b && c === e) {
    return (CAT_FULL_HOUSE << 20) | (c << 16) | (a << 12);
  }

  // Trips (3 + 1 + 1)
  if (a === c) {
    return (CAT_TRIPS << 20) | (a << 16) | (d << 12) | (e << 8);
  }
  if (b === d) {
    return (CAT_TRIPS << 20) | (b << 16) | (a << 12) | (e << 8);
  }
  if (c === e) {
    return (CAT_TRIPS << 20) | (c << 16) | (a << 12) | (b << 8);
  }

  // Two Pair (2 + 2 + 1)
  if (a === b && c === d) {
    return (CAT_TWO_PAIR << 20) | (a << 16) | (c << 12) | (e << 8);
  }
  if (a === b && d === e) {
    return (CAT_TWO_PAIR << 20) | (a << 16) | (d << 12) | (c << 8);
  }
  if (b === c && d === e) {
    return (CAT_TWO_PAIR << 20) | (b << 16) | (d << 12) | (a << 8);
  }

  // One Pair (2 + 1 + 1 + 1)
  if (a === b) {
    return (CAT_ONE_PAIR << 20) | (a << 16) | (c << 12) | (d << 8) | (e << 4);
  }
  if (b === c) {
    return (CAT_ONE_PAIR << 20) | (b << 16) | (a << 12) | (d << 8) | (e << 4);
  }
  if (c === d) {
    return (CAT_ONE_PAIR << 20) | (c << 16) | (a << 12) | (b << 8) | (e << 4);
  }
  return (CAT_ONE_PAIR << 20) | (d << 16) | (a << 12) | (b << 8) | (c << 4);
}

export function eval5(c0: Card, c1: Card, c2: Card, c3: Card, c4: Card): number {
  const cards = [c0, c1, c2, c3, c4];
  const wild = cards.reduce<number[]>((out, card, i) => (isJoker(card) ? [...out, i] : out), []);
  if (!wild.length) return eval5Natural(c0, c1, c2, c3, c4);
  const used = new Set(cards.filter((c) => !isJoker(c)));
  let best = 0;
  // Restore joker markers after each recursive branch.
  const originals = [c0, c1, c2, c3, c4];
  const run = (depth: number): void => {
    if (depth === wild.length) { best = Math.max(best, eval5Natural(cards[0], cards[1], cards[2], cards[3], cards[4])); return; }
    const idx = wild[depth];
    for (let replacement = 0; replacement < 52; replacement++) {
      if (used.has(replacement)) continue;
      used.add(replacement); cards[idx] = replacement; run(depth + 1); used.delete(replacement);
    }
    cards[idx] = originals[idx];
  };
  run(0);
  return best;
}

/**
 * Evaluate a 3-card Top row hand (High Card, One Pair, or Trips only).
 * Zero allocations.
 */
function eval3Natural(c0: Card, c1: Card, c2: Card): number {
  let a = (c0 >> 2) + 2;
  let b = (c1 >> 2) + 2;
  let c = (c2 >> 2) + 2;
  let t: number;

  if (a < b) { t = a; a = b; b = t; }
  if (b < c) { t = b; b = c; c = t; }
  if (a < b) { t = a; a = b; b = t; }

  if (a === c) {
    return (CAT_TRIPS << 20) | (a << 16);
  }
  if (a === b) {
    return (CAT_ONE_PAIR << 20) | (a << 16) | (c << 12);
  }
  if (b === c) {
    return (CAT_ONE_PAIR << 20) | (b << 16) | (a << 12);
  }
  return (CAT_HIGH_CARD << 20) | (a << 16) | (b << 12) | (c << 8);
}

export function eval3(c0: Card, c1: Card, c2: Card): number {
  const cards = [c0, c1, c2];
  const wild = cards.reduce<number[]>((out, card, i) => (isJoker(card) ? [...out, i] : out), []);
  if (!wild.length) return eval3Natural(c0, c1, c2);
  const originals = cards.slice();
  const used = new Set(cards.filter((c) => !isJoker(c)));
  let best = 0;
  const run = (depth: number): void => {
    if (depth === wild.length) { best = Math.max(best, eval3Natural(cards[0], cards[1], cards[2])); return; }
    const idx = wild[depth];
    for (let replacement = 0; replacement < 52; replacement++) {
      if (used.has(replacement)) continue;
      used.add(replacement); cards[idx] = replacement; run(depth + 1); used.delete(replacement);
    }
    cards[idx] = originals[idx];
  };
  run(0);
  return best;
}

export function eval5Arr(cards: readonly Card[]): number {
  return eval5(cards[0], cards[1], cards[2], cards[3], cards[4]);
}

export function eval3Arr(cards: readonly Card[]): number {
  return eval3(cards[0], cards[1], cards[2]);
}

export function topRoyalty(score: number): number {
  const cat = (score >>> 20) & 0xf;
  const v0 = (score >>> 16) & 0xf;
  if (cat === CAT_ONE_PAIR) {
    return v0 >= 6 ? v0 - 5 : 0;
  }
  if (cat === CAT_TRIPS) {
    return v0 + 8;
  }
  return 0;
}

export function midRoyalty(score: number): number {
  const cat = (score >>> 20) & 0xf;
  switch (cat) {
    case CAT_TRIPS:
      return 2;
    case CAT_STRAIGHT:
      return 4;
    case CAT_FLUSH:
      return 8;
    case CAT_FULL_HOUSE:
      return 12;
    case CAT_QUADS:
      return 20;
    case CAT_STRAIGHT_FLUSH:
      return ((score >>> 16) & 0xf) === 14 ? 50 : 30;
    default:
      return 0;
  }
}

export function botRoyalty(score: number): number {
  const cat = (score >>> 20) & 0xf;
  switch (cat) {
    case CAT_STRAIGHT:
      return 2;
    case CAT_FLUSH:
      return 4;
    case CAT_FULL_HOUSE:
      return 6;
    case CAT_QUADS:
      return 10;
    case CAT_STRAIGHT_FLUSH:
      return ((score >>> 16) & 0xf) === 14 ? 25 : 15;
    default:
      return 0;
  }
}

export function qualifiesFantasylandTop(topScore: number): boolean {
  const cat = (topScore >>> 20) & 0xf;
  const v0 = (topScore >>> 16) & 0xf;
  return cat === CAT_TRIPS || (cat === CAT_ONE_PAIR && v0 >= 12);
}

export function getFLEntryCards(
  topScore: number,
  gameMode: GameMode,
  flMode: FLMode,
): number {
  if (!qualifiesFantasylandTop(topScore)) return 0;
  if (!isPineapple(gameMode)) return 13;
  if (flMode === 'standard') return 14;
  const cat = (topScore >>> 20) & 0xf;
  if (cat === CAT_TRIPS) return 17;
  const v0 = (topScore >>> 16) & 0xf;
  if (v0 === 14) return 16;
  if (v0 === 13) return 15;
  return 14; // QQ
}

export function checkStaysFL(topScore: number, botScore: number): boolean {
  const topCat = (topScore >>> 20) & 0xf;
  const botCat = (botScore >>> 20) & 0xf;
  return topCat === CAT_TRIPS || botCat >= CAT_QUADS;
}

function rowScoreOptions(cards: readonly Card[]): number[] {
  const jokers = cards.flatMap((card, index) => (isJoker(card) ? [index] : []));
  const working = cards.slice();
  const score = () => working.length === 3
    ? eval3Natural(working[0], working[1], working[2])
    : eval5Natural(working[0], working[1], working[2], working[3], working[4]);
  if (jokers.length === 0) return [score()];
  const originals = cards.slice();
  const used = new Set(cards.filter((card) => !isJoker(card)));
  const scores = new Set<number>();
  const visit = (depth: number): void => {
    if (depth === jokers.length) {
      scores.add(score());
      return;
    }
    const index = jokers[depth];
    for (let replacement = 0; replacement < 52; replacement++) {
      if (used.has(replacement)) continue;
      used.add(replacement);
      working[index] = replacement;
      visit(depth + 1);
      used.delete(replacement);
    }
    working[index] = originals[index];
  };
  visit(0);
  return [...scores];
}

export function describeHand(score: number, isTop = false): string {
  const cat = (score >>> 20) & 0xf;
  const v0 = (score >>> 16) & 0xf;
  const v1 = (score >>> 12) & 0xf;
  const v2 = (score >>> 8) & 0xf;

  switch (cat) {
    case CAT_HIGH_CARD:
      return isTop ? `${rankLabel(v0)}-High` : `${rankWord(v0)} High`;
    case CAT_ONE_PAIR:
      return `Pair of ${rankWord(v0, true)}`;
    case CAT_TWO_PAIR:
      return `Two Pair, ${rankLabel(v0)}${rankLabel(v0)} & ${rankLabel(v1)}${rankLabel(v1)}`;
    case CAT_TRIPS:
      return `Trip ${rankWord(v0, true)}`;
    case CAT_STRAIGHT:
      return `${rankLabel(v0)}-High Straight`;
    case CAT_FLUSH:
      return `${rankLabel(v0)}-High Flush`;
    case CAT_FULL_HOUSE:
      return `Full House, ${rankLabel(v0)}s over ${rankLabel(v1)}s`;
    case CAT_QUADS:
      return `Quad ${rankWord(v0, true)}`;
    case CAT_STRAIGHT_FLUSH:
      return v0 === 14 ? 'Royal Flush' : `${rankLabel(v0)}-High Straight Flush`;
    default:
      return `High ${rankLabel(v2)}`;
  }
}

export function evaluateBoard(
  top: readonly Card[],
  mid: readonly Card[],
  bot: readonly Card[],
  gameMode: GameMode = 'pineapple',
  flMode: FLMode = 'progressive',
): BoardEval {
  if (top.length !== 3 || mid.length !== 5 || bot.length !== 5) {
    throw new Error(
      `Complete board requires 3/5/5 cards, got ${top.length}/${mid.length}/${bot.length}`,
    );
  }
  const topOptions = rowScoreOptions(top);
  const midOptions = rowScoreOptions(mid);
  const botOptions = rowScoreOptions(bot);
  let topScore = Math.max(...topOptions);
  let midScore = Math.max(...midOptions);
  let botScore = Math.max(...botOptions);
  let bestBoardScore = Number.NEGATIVE_INFINITY;
  let hasValidAssignment = false;
  for (const t of topOptions) {
    for (const m of midOptions) {
      if (m < t) continue;
      for (const b of botOptions) {
        if (b < m) continue;
        const boardScore = t + m + b;
        if (!hasValidAssignment || boardScore > bestBoardScore) {
          hasValidAssignment = true;
          bestBoardScore = boardScore;
          topScore = t;
          midScore = m;
          botScore = b;
        }
      }
    }
  }

  const fouled = !hasValidAssignment;
  const tRoy = fouled ? 0 : topRoyalty(topScore);
  const mRoy = fouled ? 0 : midRoyalty(midScore);
  const bRoy = fouled ? 0 : botRoyalty(botScore);
  const totalRoyalty = tRoy + mRoy + bRoy;

  const qualifiesFL = !fouled && qualifiesFantasylandTop(topScore);
  const flEntryCards = fouled ? 0 : getFLEntryCards(topScore, gameMode, flMode);
  const staysFL = !fouled && checkStaysFL(topScore, botScore);

  return {
    topScore,
    midScore,
    botScore,
    topRoyalty: tRoy,
    midRoyalty: mRoy,
    botRoyalty: bRoy,
    totalRoyalty,
    fouled,
    qualifiesFL,
    flEntryCards,
    staysFL,
    topLabel: describeHand(topScore, true),
    midLabel: describeHand(midScore, false),
    botLabel: describeHand(botScore, false),
  };
}

function cmpRow(a: number, b: number): -1 | 0 | 1 {
  return a > b ? 1 : a < b ? -1 : 0;
}

export function scoreShowdown(p0: BoardEval, p1: BoardEval): ShowdownResult {
  if (p0.fouled && p1.fouled) {
    return {
      rowResults: [0, 0, 0],
      linePoints: 0,
      scoopBonus: 0,
      foulBonus: 0,
      royaltyDiff: 0,
      totalP0: 0,
    };
  }
  if (p0.fouled) {
    const foulBonus = -6;
    const royaltyDiff = -p1.totalRoyalty;
    return {
      rowResults: [-1, -1, -1],
      linePoints: -3,
      scoopBonus: -3,
      foulBonus,
      royaltyDiff,
      totalP0: foulBonus + royaltyDiff,
    };
  }
  if (p1.fouled) {
    const foulBonus = 6;
    const royaltyDiff = p0.totalRoyalty;
    return {
      rowResults: [1, 1, 1],
      linePoints: 3,
      scoopBonus: 3,
      foulBonus,
      royaltyDiff,
      totalP0: foulBonus + royaltyDiff,
    };
  }

  const rTop = cmpRow(p0.topScore, p1.topScore);
  const rMid = cmpRow(p0.midScore, p1.midScore);
  const rBot = cmpRow(p0.botScore, p1.botScore);
  const linePoints = rTop + rMid + rBot;
  const scoopBonus = linePoints === 3 ? 3 : linePoints === -3 ? -3 : 0;
  const royaltyDiff = p0.totalRoyalty - p1.totalRoyalty;

  return {
    rowResults: [rTop, rMid, rBot],
    linePoints,
    scoopBonus,
    foulBonus: 0,
    royaltyDiff,
    totalP0: linePoints + scoopBonus + royaltyDiff,
  };
}

export function scoreMultiShowdown(
  evals: readonly BoardEval[],
): MultiShowdownResult {
  const n = evals.length;
  const totals = new Array<number>(n).fill(0);
  const pairResults: Array<Array<ShowdownResult | null>> = Array.from(
    { length: n },
    () => new Array<ShowdownResult | null>(n).fill(null),
  );

  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const resIJ = scoreShowdown(evals[i], evals[j]);
      pairResults[i][j] = resIJ;
      pairResults[j][i] = {
        rowResults: [
          (-resIJ.rowResults[0]) as -1 | 0 | 1,
          (-resIJ.rowResults[1]) as -1 | 0 | 1,
          (-resIJ.rowResults[2]) as -1 | 0 | 1,
        ],
        linePoints: -resIJ.linePoints,
        scoopBonus: -resIJ.scoopBonus,
        foulBonus: -resIJ.foulBonus,
        royaltyDiff: -resIJ.royaltyDiff,
        totalP0: -resIJ.totalP0,
      };
      totals[i] += resIJ.totalP0;
      totals[j] -= resIJ.totalP0;
    }
  }

  return { totals, pairResults };
}
