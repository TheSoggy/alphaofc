import type { Card } from './cards';
import {
  CAT_FLUSH,
  CAT_FULL_HOUSE,
  CAT_HIGH_CARD,
  CAT_ONE_PAIR,
  CAT_QUADS,
  CAT_STRAIGHT,
  CAT_STRAIGHT_FLUSH,
  CAT_TRIPS,
  CAT_TWO_PAIR,
  botRoyalty,
  eval3,
  eval5,
  evaluateBoard,
  midRoyalty,
  qualifiesFantasylandTop,
  scoreCategory,
  scoreV0,
  scoreV1,
  topRoyalty,
} from './evaluator';
import { estimateRowWinProb, getStayFLEV } from './fantasyland';
import type { Board, FLMode, GameMode, Move, Placement, RowId } from './types';
import { ROW_CAPACITY } from './types';

export interface LiveDeckState {
  ranks: Int32Array; // length 13 (rankIdx 0..12)
  suits: Int32Array; // length 4 (suit 0..3)
  suitMasks: Int32Array; // length 4 (13-bit mask of live cards per suit)
  unseenCount: number;
}

const STRAIGHT_WINDOW_MASKS = new Int32Array([
  0b1111100000000, // A-K-Q-J-T
  0b0111110000000, // K-Q-J-T-9
  0b0011111000000, // Q-J-T-9-8
  0b0001111100000, // J-T-9-8-7
  0b0000111110000, // T-9-8-7-6
  0b0000011111000, // 9-8-7-6-5
  0b0000001111100, // 8-7-6-5-4
  0b0000000111110, // 7-6-5-4-3
  0b0000000011111, // 6-5-4-3-2
  0b1000000001111, // A-5-4-3-2
]);

// Reusable scratch buffers for zero-GC inner-loop evaluation.
const SCRATCH_SEEN = new Uint8Array(54);
const SCRATCH_RANK_COUNTS = new Int32Array(13);
const SCRATCH_SUIT_COUNTS = new Int32Array(4);
const SCRATCH_OUT_SEEN = new Uint8Array(13);

export function createLiveDeckState(): LiveDeckState {
  return {
    ranks: new Int32Array(13),
    suits: new Int32Array(4),
    suitMasks: new Int32Array(4),
    unseenCount: 52,
  };
}

export function computeLiveDeckState(
  knownCards: readonly Card[],
  out: LiveDeckState = createLiveDeckState(),
  includeJokers = false,
): LiveDeckState {
  SCRATCH_SEEN.fill(0);
  for (let i = 0; i < knownCards.length; i++) {
    SCRATCH_SEEN[knownCards[i]] = 1;
  }
  out.ranks.fill(0);
  out.suits.fill(0);
  out.suitMasks.fill(0);
  let unseen = 0;
  for (let c = 0; c < (includeJokers ? 54 : 52); c++) {
    if (SCRATCH_SEEN[c] === 0) {
      if (c >= 52) { unseen++; continue; }
      const r = c >> 2;
      const s = c & 3;
      out.ranks[r]++;
      out.suits[s]++;
      out.suitMasks[s] |= 1 << r;
      unseen++;
    }
  }
  out.unseenCount = unseen;
  return out;
}

export function updateLiveDeckFromLists(
  myBoard: Board,
  myDiscards: readonly Card[],
  myDealt: readonly Card[],
  oppBoard: Board,
  out: LiveDeckState = createLiveDeckState(),
  includeJokers = false,
): LiveDeckState {
  SCRATCH_SEEN.fill(0);
  for (let i = 0; i < myBoard.top.length; i++) SCRATCH_SEEN[myBoard.top[i]] = 1;
  for (let i = 0; i < myBoard.mid.length; i++) SCRATCH_SEEN[myBoard.mid[i]] = 1;
  for (let i = 0; i < myBoard.bot.length; i++) SCRATCH_SEEN[myBoard.bot[i]] = 1;
  for (let i = 0; i < myDiscards.length; i++) SCRATCH_SEEN[myDiscards[i]] = 1;
  for (let i = 0; i < myDealt.length; i++) SCRATCH_SEEN[myDealt[i]] = 1;
  for (let i = 0; i < oppBoard.top.length; i++) SCRATCH_SEEN[oppBoard.top[i]] = 1;
  for (let i = 0; i < oppBoard.mid.length; i++) SCRATCH_SEEN[oppBoard.mid[i]] = 1;
  for (let i = 0; i < oppBoard.bot.length; i++) SCRATCH_SEEN[oppBoard.bot[i]] = 1;

  out.ranks.fill(0);
  out.suits.fill(0);
  out.suitMasks.fill(0);
  let unseen = 0;
  for (let c = 0; c < (includeJokers ? 54 : 52); c++) {
    if (SCRATCH_SEEN[c] === 0) {
      if (c >= 52) { unseen++; continue; }
      const r = c >> 2;
      const s = c & 3;
      out.ranks[r]++;
      out.suits[s]++;
      out.suitMasks[s] |= 1 << r;
      unseen++;
    }
  }
  out.unseenCount = unseen;
  return out;
}

/** Hypergeometric probability of hitting >= 1 of `outs` in `draws` from `unseen`. */
export function probAtLeast1(outs: number, unseen: number, draws: number): number {
  if (outs <= 0 || draws <= 0 || unseen <= 0) return 0;
  const d = Math.min(unseen, Math.floor(draws));
  if (outs > unseen - d) return 1;
  let miss = 1.0;
  for (let i = 0; i < d; i++) {
    miss *= (unseen - outs - i) / (unseen - i);
  }
  return 1 - miss;
}

/** Hypergeometric probability of hitting >= 2 of `outs` in `draws` from `unseen`. */
export function probAtLeast2(outs: number, unseen: number, draws: number): number {
  if (outs < 2 || draws < 2 || unseen < 2) return 0;
  const d = Math.min(unseen, Math.floor(draws));
  if (outs > unseen - d + 1) return 1;
  let p0 = 1.0;
  for (let i = 0; i < d; i++) {
    p0 *= (unseen - outs - i) / (unseen - i);
  }
  // P(exactly 1 hit) = d * outs / (unseen - d + 1) * prod_{i=0..d-2} (unseen - outs - i)/(unseen - i)
  let p1 = (d * outs) / unseen;
  for (let i = 0; i < d - 1; i++) {
    p1 *= (unseen - outs - i) / (unseen - 1 - i);
  }
  const p = 1 - p0 - p1;
  return p < 0 ? 0 : p > 1 ? 1 : p;
}

function getFLEntryValue(topScore: number, gameMode: GameMode, flMode: FLMode): number {
  if (!qualifiesFantasylandTop(topScore)) return 0;
  if (!gameMode.startsWith('pineapple')) return 8.5;
  if (flMode === 'standard') return 9.5;
  const cat = scoreCategory(topScore);
  if (cat === CAT_TRIPS) return 26.0;
  const v0 = scoreV0(topScore);
  if (v0 === 14) return 21.0;
  if (v0 === 13) return 14.0;
  return 9.5;
}

/**
 * Map a complete hand score (3 or 5 cards) onto a continuous comparable strength
 * axis [0..12] so Top vs Middle and Middle vs Bottom foul risks can be estimated cleanly.
 */
function scoreToStrength(score: number): number {
  const cat = scoreCategory(score);
  const v0 = scoreV0(score);
  const v1 = scoreV1(score);
  switch (cat) {
    case CAT_HIGH_CARD:
      return (v0 - 2) / 13.0 + (v1 - 2) / 180.0; // ~0.0..0.99
    case CAT_ONE_PAIR:
      return 1.2 + ((v0 - 2) / 12.0) * 1.45 + (v1 - 2) / 180.0; // ~1.2..2.73
    case CAT_TWO_PAIR:
      return 3.0 + ((v0 - 3) / 11.0) * 1.25 + (v1 - 2) / 120.0; // ~3.0..4.35
    case CAT_TRIPS:
      return 4.6 + ((v0 - 2) / 12.0) * 1.1; // ~4.6..5.7
    case CAT_STRAIGHT:
      return 6.0 + ((v0 - 5) / 9.0) * 0.85; // ~6.0..6.85
    case CAT_FLUSH:
      return 7.1 + ((v0 - 7) / 7.0) * 0.85; // ~7.1..7.95
    case CAT_FULL_HOUSE:
      return 8.3 + ((v0 - 2) / 12.0) * 1.1 + (v1 - 2) / 150.0; // ~8.3..9.48
    case CAT_QUADS:
      return 9.8 + ((v0 - 2) / 12.0) * 0.9; // ~9.8..10.7
    default:
      return 11.0 + ((v0 - 5) / 9.0) * 0.8; // ~11.0..11.8
  }
}

interface RowSummary {
  complete: boolean;
  exactScore: number;
  minMadeCat: number;
  minMadeScore: number;
  strength: number;
  strengthFloor: number;
  strengthCeil: number;
  expectedRoyalty: number;
  expectedWinProb: number;
  expectedWinVal: number; // 2*p - 1
  expectedStayVal: number;
  expectedFLVal: number;
  maxPossibleCat: number;
  brickPenalty: number;
}

function summarizeTopRow(
  top: readonly Card[],
  live: LiveDeckState,
  effDraws: number,
  gameMode: GameMode,
  flMode: FLMode,
  oppInFL: boolean,
): RowSummary {
  const len = top.length;
  if (len === 3) {
    const sc = eval3(top[0], top[1], top[2]);
    const st = scoreToStrength(sc);
    const roy = topRoyalty(sc);
    const p = estimateRowWinProb(0, sc, oppInFL);
    const flVal = getFLEntryValue(sc, gameMode, flMode);
    const cat = scoreCategory(sc);
    return {
      complete: true,
      exactScore: sc,
      minMadeCat: cat,
      minMadeScore: sc,
      strength: st,
      strengthFloor: st,
      strengthCeil: st,
      expectedRoyalty: roy,
      expectedWinProb: p,
      expectedWinVal: 2 * p - 1,
      expectedStayVal: cat === CAT_TRIPS ? getStayFLEV(gameMode) : 0,
      expectedFLVal: flVal,
      maxPossibleCat: cat,
      brickPenalty: 0,
    };
  }

  const unseen = live.unseenCount;
  const stayEV = getStayFLEV(gameMode);

  if (len === 2) {
    const r0 = (top[0] >> 2) + 2;
    const r1 = (top[1] >> 2) + 2;
    const hi = r0 >= r1 ? r0 : r1;
    const lo = r0 >= r1 ? r1 : r0;

    if (hi === lo) {
      // Paired on Top with 1 card to come!
      const pairScore = (CAT_ONE_PAIR << 20) | (hi << 16);
      const outsTrip = live.ranks[hi - 2];
      const pTrip = probAtLeast1(outsTrip, unseen, effDraws);
      const royPair = topRoyalty(pairScore);
      const royTrip = hi + 8;
      const expRoy = (1 - pTrip) * royPair + pTrip * royTrip;
      const pWin = estimateRowWinProb(0, pairScore, oppInFL);
      const pWinExp = Math.min(0.99, pWin + pTrip * 0.25);
      const flFromPair = getFLEntryValue(pairScore, gameMode, flMode);
      const flFromTrips = getFLEntryValue((CAT_TRIPS << 20) | (hi << 16), gameMode, flMode);
      const expFL = flFromPair > 0 ? (1 - pTrip) * flFromPair + pTrip * flFromTrips : pTrip * flFromTrips;
      const strBase = scoreToStrength(pairScore);
      return {
        complete: false,
        exactScore: 0,
        minMadeCat: CAT_ONE_PAIR,
        minMadeScore: pairScore,
        strength: strBase + pTrip * 2.5,
        strengthFloor: strBase,
        strengthCeil: 4.6 + ((hi - 2) / 12.0) * 1.1,
        expectedRoyalty: expRoy,
        expectedWinProb: pWinExp,
        expectedWinVal: 2 * pWinExp - 1,
        expectedStayVal: pTrip * stayEV,
        expectedFLVal: expFL,
        maxPossibleCat: outsTrip > 0 ? CAT_TRIPS : CAT_ONE_PAIR,
        brickPenalty: 0,
      };
    }

    // Two unpaired cards on Top, 1 slot left.
    const pPairHi = probAtLeast1(live.ranks[hi - 2], unseen, effDraws);
    const pPairLo = probAtLeast1(live.ranks[lo - 2], unseen, effDraws);
    const pairScoreHi = (CAT_ONE_PAIR << 20) | (hi << 16) | (lo << 12);
    const pairScoreLo = (CAT_ONE_PAIR << 20) | (lo << 16) | (hi << 12);
    const expRoy = pPairHi * topRoyalty(pairScoreHi) + pPairLo * topRoyalty(pairScoreLo);
    const expFL =
      pPairHi * getFLEntryValue(pairScoreHi, gameMode, flMode) +
      pPairLo * getFLEntryValue(pairScoreLo, gameMode, flMode);

    const highCardScore = (CAT_HIGH_CARD << 20) | (hi << 16) | (lo << 12);
    const baseStr = scoreToStrength(highCardScore);
    const expStr =
      (1 - Math.min(0.9, pPairHi + pPairLo)) * baseStr +
      pPairHi * scoreToStrength(pairScoreHi) +
      pPairLo * scoreToStrength(pairScoreLo);

    const pWinBase = estimateRowWinProb(0, highCardScore, oppInFL);
    const pWinExp = Math.min(0.92, pWinBase + pPairHi * 0.42 + pPairLo * 0.35);

    // Slight clutter penalty if placing low junk (<10) on Top without FL seed.
    const brickPenalty = (hi < 10 ? 0.65 : 0) + (lo < 8 ? 0.35 : 0);

    return {
      complete: false,
      exactScore: 0,
      minMadeCat: CAT_HIGH_CARD,
      minMadeScore: highCardScore,
      strength: expStr,
      strengthFloor: baseStr,
      strengthCeil: scoreToStrength(pairScoreHi) + 0.15,
      expectedRoyalty: expRoy,
      expectedWinProb: pWinExp,
      expectedWinVal: 2 * pWinExp - 1,
      expectedStayVal: 0,
      expectedFLVal: expFL,
      maxPossibleCat: CAT_ONE_PAIR,
      brickPenalty,
    };
  }

  if (len === 1) {
    const r = (top[0] >> 2) + 2;
    const outs = live.ranks[r - 2];
    const pPair = probAtLeast1(outs, unseen, effDraws);
    const pTrip = probAtLeast2(outs, unseen, effDraws);
    const pairScore = (CAT_ONE_PAIR << 20) | (r << 16) | (9 << 12);
    const expRoy = pPair * topRoyalty(pairScore) + pTrip * (r + 8);
    const expFL =
      pPair * getFLEntryValue(pairScore, gameMode, flMode) +
      pTrip * getFLEntryValue((CAT_TRIPS << 20) | (r << 16), gameMode, flMode);

    const baseStr = 0.25 + ((r - 2) / 12.0) * 0.65;
    const expStr = baseStr + pPair * 1.1 + pTrip * 1.5;
    const brickPenalty = r <= 5 ? 0.95 : r <= 8 ? 0.35 : 0;
    const pWinExp = Math.min(0.92, Math.max(0.05, ((r >= 12 ? 0.56 : 0.45) + pPair * 0.28)));

    return {
      complete: false,
      exactScore: 0,
      minMadeCat: CAT_HIGH_CARD,
      minMadeScore: (CAT_HIGH_CARD << 20) | (r << 16),
      strength: expStr,
      strengthFloor: baseStr,
      strengthCeil: scoreToStrength(pairScore) + 0.2,
      expectedRoyalty: expRoy,
      expectedWinProb: pWinExp,
      expectedWinVal: 2 * pWinExp - 1,
      expectedStayVal: pTrip * stayEV,
      expectedFLVal: expFL,
      maxPossibleCat: outs >= 2 ? CAT_TRIPS : CAT_ONE_PAIR,
      brickPenalty,
    };
  }

  // Empty Top (0 cards): pure option value (can hold Q/K/A later).
  return {
    complete: false,
    exactScore: 0,
    minMadeCat: CAT_HIGH_CARD,
    minMadeScore: 0,
    strength: 0.75,
    strengthFloor: 0.2,
    strengthCeil: 2.6,
    expectedRoyalty: 0.35,
    expectedWinProb: 0.48,
    expectedWinVal: -0.04,
    expectedStayVal: 0.1,
    expectedFLVal: 0.55,
    maxPossibleCat: CAT_TRIPS,
    brickPenalty: 0,
  };
}

function summarizeFiveRow(
  cards: readonly Card[],
  rowId: 1 | 2,
  live: LiveDeckState,
  effDraws: number,
  gameMode: GameMode,
  oppInFL: boolean,
): RowSummary {
  const len = cards.length;
  const royFn = rowId === 1 ? midRoyalty : botRoyalty;
  const stayEV = rowId === 2 ? getStayFLEV(gameMode) : 0;

  if (len === 5) {
    const sc = eval5(cards[0], cards[1], cards[2], cards[3], cards[4]);
    const st = scoreToStrength(sc);
    const roy = royFn(sc);
    const p = estimateRowWinProb(rowId, sc, oppInFL);
    const cat = scoreCategory(sc);
    return {
      complete: true,
      exactScore: sc,
      minMadeCat: cat,
      minMadeScore: sc,
      strength: st,
      strengthFloor: st,
      strengthCeil: st,
      expectedRoyalty: roy,
      expectedWinProb: p,
      expectedWinVal: 2 * p - 1,
      expectedStayVal: rowId === 2 && cat >= CAT_QUADS ? stayEV : 0,
      expectedFLVal: 0,
      maxPossibleCat: cat,
      brickPenalty: 0,
    };
  }

  const slots = 5 - len;
  const unseen = live.unseenCount;

  if (len === 0) {
    // Empty Middle or Bottom.
    return {
      complete: false,
      exactScore: 0,
      minMadeCat: CAT_HIGH_CARD,
      minMadeScore: 0,
      strength: rowId === 2 ? 3.8 : 2.6,
      strengthFloor: 1.4,
      strengthCeil: 8.5,
      expectedRoyalty: rowId === 2 ? 0.65 : 0.45,
      expectedWinProb: 0.5,
      expectedWinVal: 0,
      expectedStayVal: 0,
      expectedFLVal: 0,
      maxPossibleCat: CAT_STRAIGHT_FLUSH,
      brickPenalty: 0,
    };
  }

  SCRATCH_RANK_COUNTS.fill(0);
  SCRATCH_SUIT_COUNTS.fill(0);
  let rankMask = 0;
  let maxRank = 2;
  let secRank = 2;
  let flushSuit = cards[0] & 3;
  let singleSuited = true;

  for (let i = 0; i < len; i++) {
    const c = cards[i];
    // Partial-row planning treats a joker as an ace of a representative suit;
    // completed rows are evaluated exactly by eval3/eval5 as wild cards.
    const ri = Math.min(12, c >> 2);
    const s = c >= 52 ? 3 : c & 3;
    const r = ri + 2;
    SCRATCH_RANK_COUNTS[ri]++;
    SCRATCH_SUIT_COUNTS[s]++;
    rankMask |= 1 << ri;
    if (s !== flushSuit) singleSuited = false;
    if (r >= maxRank) {
      secRank = maxRank;
      maxRank = r;
    } else if (r > secRank) {
      secRank = r;
    }
  }

  // Classify current duplicates.
  let quadR = 0;
  let tripR = 0;
  let pairHi = 0;
  let pairLo = 0;
  let singletons = 0;
  for (let ri = 12; ri >= 0; ri--) {
    const cnt = SCRATCH_RANK_COUNTS[ri];
    if (cnt === 4) quadR = ri + 2;
    else if (cnt === 3) tripR = ri + 2;
    else if (cnt === 2) {
      if (pairHi === 0) pairHi = ri + 2;
      else pairLo = ri + 2;
    } else if (cnt === 1) {
      singletons++;
    }
  }

  // Draw capacities scale conservatively if fewer slots remain.
  const rowDraws = Math.min(unseen, effDraws);

  let pFlush = 0;
  let pStraight = 0;
  let pQuads = 0;
  let pFH = 0;
  let pTrips = 0;
  let pTwoPair = 0;
  let pOnePair = 0;

  let estStrength = 0.5;
  let floorStrength = 0.5;
  let ceilStrength = 3.0;
  let maxCat = CAT_HIGH_CARD;
  let brickPenalty = 0;

  // Flush draw equity if all current cards share one suit.
  if (singleSuited) {
    const suitOuts = live.suits[flushSuit];
    if (suitOuts >= slots) {
      if (slots === 1) {
        pFlush = probAtLeast1(suitOuts, unseen, rowDraws);
      } else if (slots === 2) {
        pFlush = probAtLeast2(suitOuts, unseen, rowDraws) * 0.92;
      } else if (slots === 3) {
        // 2-card suited base (Street 1-2): meaningful flush upside.
        pFlush = Math.min(0.24, Math.max(0.05, (suitOuts - 5) * 0.028)) *
          Math.min(1, rowDraws / 6.0);
      } else {
        pFlush = 0.035;
      }
      if (pFlush > 0.01) maxCat = Math.max(maxCat, CAT_FLUSH);
    }
  }

  // Straight draw equity if no duplicates yet.
  if (quadR === 0 && tripR === 0 && pairHi === 0) {
    SCRATCH_OUT_SEEN.fill(0);
    let oneCardStraightOuts = 0;
    let twoCardStraightCombos = 0;
    let threeCardConnected = 0;

    for (let w = 0; w < 10; w++) {
      const wMask = STRAIGHT_WINDOW_MASKS[w];
      if ((rankMask & ~wMask) !== 0) continue; // Current cards conflict with this straight.
      const missing = wMask & ~rankMask;
      if (slots === 1) {
        // Exactly 1 missing rank.
        const mIdx = Math.clz32(missing) ^ 31;
        if (SCRATCH_OUT_SEEN[mIdx] === 0 && live.ranks[mIdx] > 0) {
          SCRATCH_OUT_SEEN[mIdx] = 1;
          oneCardStraightOuts += live.ranks[mIdx];
        }
      } else if (slots === 2) {
        // 2 missing ranks: check if both live.
        const lsb = missing & -missing;
        const m0 = Math.clz32(lsb) ^ 31;
        const m1 = Math.clz32(missing ^ lsb) ^ 31;
        if (live.ranks[m0] > 0 && live.ranks[m1] > 0) {
          twoCardStraightCombos += (live.ranks[m0] * live.ranks[m1]) / 16;
        }
      } else if (slots === 3) {
        threeCardConnected++;
      }
    }

    if (slots === 1 && oneCardStraightOuts > 0) {
      pStraight = probAtLeast1(oneCardStraightOuts, unseen, rowDraws);
      maxCat = Math.max(maxCat, CAT_STRAIGHT);
    } else if (slots === 2 && twoCardStraightCombos > 0) {
      pStraight =
        Math.min(0.32, twoCardStraightCombos * 0.085) *
        Math.min(1, rowDraws / 5.5);
      maxCat = Math.max(maxCat, CAT_STRAIGHT);
    } else if (slots === 3 && threeCardConnected > 0) {
      pStraight = Math.min(0.11, threeCardConnected * 0.032) * Math.min(1, rowDraws / 7.5);
      maxCat = Math.max(maxCat, CAT_STRAIGHT);
    }
  }

  let minMadeCat = CAT_HIGH_CARD;
  let minMadeScore =
    (CAT_HIGH_CARD << 20) |
    (maxRank << 16) |
    (len >= 2 ? secRank << 12 : 0);

  // Made hand & pairing upgrades (disjoint probability mixtures).
  if (quadR > 0) {
    pQuads = 1;
    maxCat = CAT_QUADS;
    minMadeCat = CAT_QUADS;
    minMadeScore = (CAT_QUADS << 20) | (quadR << 16);
    estStrength = 9.8 + ((quadR - 2) / 12.0) * 0.9;
    floorStrength = estStrength;
    ceilStrength = estStrength;
  } else if (tripR > 0) {
    pTrips = 1;
    minMadeCat = CAT_TRIPS;
    minMadeScore = (CAT_TRIPS << 20) | (tripR << 16);
    const qOuts = live.ranks[tripR - 2];
    pQuads = slots >= 1 ? probAtLeast1(qOuts, unseen, rowDraws) : 0;

    let fhOuts = 0;
    for (let ri = 0; ri < 13; ri++) {
      if (SCRATCH_RANK_COUNTS[ri] === 1) fhOuts += live.ranks[ri];
    }
    if (slots === 1) {
      pFH = probAtLeast1(fhOuts, unseen, rowDraws) * (1 - pQuads);
    } else {
      pFH =
        Math.min(0.45, probAtLeast1(fhOuts, unseen, rowDraws) + 0.16 * Math.min(1, rowDraws / 4.0)) *
        (1 - pQuads);
    }
    const wTrips = Math.max(0, 1 - pQuads - pFH);
    const baseTrips = 4.6 + ((tripR - 2) / 12.0) * 1.1;
    estStrength = wTrips * baseTrips + pFH * 8.6 + pQuads * 10.1;
    floorStrength = baseTrips;
    ceilStrength = qOuts > 0 ? 10.2 : 8.9;
    maxCat = qOuts > 0 ? CAT_QUADS : CAT_FULL_HOUSE;
  } else if (pairHi > 0 && pairLo > 0) {
    pTwoPair = 1;
    minMadeCat = CAT_TWO_PAIR;
    minMadeScore = (CAT_TWO_PAIR << 20) | (pairHi << 16) | (pairLo << 12);
    const fhOuts = live.ranks[pairHi - 2] + live.ranks[pairLo - 2];
    pFH = probAtLeast1(fhOuts, unseen, rowDraws);
    const baseTwoPair = 3.0 + ((pairHi - 3) / 11.0) * 1.25 + (pairLo - 2) / 120.0;
    estStrength = (1 - pFH) * baseTwoPair + pFH * 8.6;
    floorStrength = baseTwoPair;
    ceilStrength = fhOuts > 0 ? 8.9 : baseTwoPair;
    maxCat = fhOuts > 0 ? CAT_FULL_HOUSE : CAT_TWO_PAIR;
  } else if (pairHi > 0) {
    pOnePair = 1;
    minMadeCat = CAT_ONE_PAIR;
    minMadeScore = (CAT_ONE_PAIR << 20) | (pairHi << 16);
    const tripOuts = live.ranks[pairHi - 2];
    let kickerOuts = 0;
    for (let ri = 0; ri < 13; ri++) {
      if (SCRATCH_RANK_COUNTS[ri] === 1) kickerOuts += live.ranks[ri];
    }

    if (slots === 1) {
      pTrips = probAtLeast1(tripOuts, unseen, rowDraws);
      pTwoPair = probAtLeast1(kickerOuts, unseen, rowDraws) * (1 - pTrips);
    } else if (slots === 2) {
      pTrips = probAtLeast1(tripOuts, unseen, rowDraws);
      pFH = probAtLeast2(tripOuts, unseen, rowDraws) * 0.45 + pTrips * 0.14;
      pTwoPair = Math.min(0.62, probAtLeast1(kickerOuts, unseen, rowDraws) * 0.85 + 0.12) * (1 - pTrips);
    } else {
      pTrips = probAtLeast1(tripOuts, unseen, rowDraws);
      pTwoPair = Math.min(0.72, probAtLeast1(kickerOuts, unseen, rowDraws) + 0.18) * (1 - pTrips);
      pFH = pTrips * 0.24;
    }

    const wFH = Math.min(1, pFH);
    const wTrips = Math.max(0, pTrips - wFH);
    const wTwo = Math.max(0, Math.min(1 - wFH - wTrips, pTwoPair));
    const wPair = Math.max(0, 1 - wFH - wTrips - wTwo);
    const basePair = 1.2 + ((pairHi - 2) / 12.0) * 1.45;
    estStrength =
      wPair * basePair +
      wTwo * (basePair + 1.85) +
      wTrips * (basePair + 3.45) +
      wFH * 8.6;
    floorStrength = basePair;
    ceilStrength =
      slots >= 2
        ? 8.5
        : tripOuts > 0
          ? 5.5
          : kickerOuts > 0
            ? 4.0
            : basePair;
    maxCat = Math.max(
      maxCat,
      slots >= 2 ? CAT_FULL_HOUSE : tripOuts > 0 ? CAT_TRIPS : kickerOuts > 0 ? CAT_TWO_PAIR : CAT_ONE_PAIR,
    );
  } else {
    // High card only so far: allocate disjoint outcome probability mass.
    let pairOuts = 0;
    for (let ri = 0; ri < 13; ri++) {
      if (SCRATCH_RANK_COUNTS[ri] === 1) pairOuts += live.ranks[ri];
    }
    const rawOnePair = probAtLeast1(pairOuts, unseen, rowDraws);
    const rawTwoPair =
      slots >= 2
        ? Math.min(0.42, probAtLeast2(pairOuts, unseen, rowDraws) * 0.65 + (slots >= 3 ? 0.14 : 0.04))
        : 0;
    const rawTrips =
      slots >= 2
        ? Math.min(0.14, singletons * 0.035 * Math.min(1, rowDraws / 5.0))
        : 0;

    let rem = 1.0;
    pFlush = Math.min(rem, pFlush);
    rem *= 1 - pFlush;
    pStraight = pStraight * rem;
    rem = Math.max(0, rem - pStraight);
    pTrips = rawTrips * rem;
    rem = Math.max(0, rem - pTrips);
    pTwoPair = rawTwoPair * rem;
    rem = Math.max(0, rem - pTwoPair);
    pOnePair = rawOnePair * rem;
    const pHighOnly = Math.max(0, rem - pOnePair);

    const highBase = (maxRank - 2) / 13.0 + (secRank - 2) / 180.0;
    estStrength =
      pHighOnly * highBase +
      pOnePair * (1.55 + highBase * 0.5) +
      pTwoPair * 3.55 +
      pTrips * 5.0 +
      pStraight * 6.3 +
      pFlush * 7.4;
    floorStrength = highBase;

    if (pFlush > 0.02) ceilStrength = Math.max(ceilStrength, 7.8);
    else if (pStraight > 0.02) ceilStrength = Math.max(ceilStrength, 6.7);
    else if (slots >= 3) ceilStrength = 5.4;
    else if (slots === 2) ceilStrength = 4.1;
    else ceilStrength = 2.6;

    if (slots >= 2) maxCat = Math.max(maxCat, CAT_TWO_PAIR);
    else if (maxCat === CAT_HIGH_CARD && pairOuts > 0) maxCat = CAT_ONE_PAIR;

    // Dead/brick Bottom penalty: disconnected low cards occupying Bottom slots with no flush/straight draw!
    if (rowId === 2 && len >= 2 && pFlush < 0.05 && pStraight < 0.05) {
      const lowPenaltyScale = maxRank <= 9 ? 1.15 : maxRank <= 11 ? 0.6 : 0.25;
      brickPenalty = (len - 1) * lowPenaltyScale * (slots <= 2 ? 1.25 : 0.75);
    }
  }

  // Royalty & Win-Probability approximations for incomplete rows.
  let expRoy = 0;
  if (rowId === 1) {
    // Middle royalties: Trips +2, Straight +4, Flush +8, FH +12, Quads +20
    expRoy =
      pTrips * 2.0 +
      pStraight * 4.0 +
      pFlush * 8.0 +
      pFH * 12.0 +
      pQuads * 20.0;
  } else {
    // Bottom royalties: Straight +2, Flush +4, FH +6, Quads +10
    expRoy =
      pStraight * 2.0 +
      pFlush * 4.0 +
      pFH * 6.0 +
      pQuads * 10.0;
  }

  // Approximate win probability from expected strength.
  const winMidRef = rowId === 1 ? 2.8 : 4.2;
  const winSlope = rowId === 1 ? 0.78 : 0.65;
  let approxWin = 1 / (1 + Math.exp(-winSlope * (estStrength - winMidRef)));
  if (oppInFL) approxWin = Math.pow(approxWin, 1.35);

  return {
    complete: false,
    exactScore: 0,
    minMadeCat,
    minMadeScore,
    strength: estStrength,
    strengthFloor: floorStrength,
    strengthCeil: ceilStrength,
    expectedRoyalty: expRoy,
    expectedWinProb: approxWin,
    expectedWinVal: 2 * approxWin - 1,
    expectedStayVal: rowId === 2 ? pQuads * stayEV : 0,
    expectedFLVal: 0,
    maxPossibleCat: maxCat,
    brickPenalty,
  };
}

/**
 * Evaluate any partial or complete OFC board using exact live-deck outs,
 * Fantasyland equity, foul-risk penalties, and optional visible opponent board.
 */
export function evaluatePartialBoard(
  board: Board,
  live: LiveDeckState,
  streetsLeft: number,
  gameMode: GameMode,
  flMode: FLMode,
  oppBoard?: Board,
  oppInFL = false,
): number {
  const effDraws =
    gameMode.startsWith('pineapple')
      ? Math.max(0, streetsLeft * 2.75)
      : Math.max(0, streetsLeft * 1.0);

  const topS = summarizeTopRow(board.top, live, effDraws, gameMode, flMode, oppInFL);
  const midS = summarizeFiveRow(board.mid, 1, live, effDraws, gameMode, oppInFL);
  const botS = summarizeFiveRow(board.bot, 2, live, effDraws, gameMode, oppInFL);

  // A completed joker board must be judged using one globally legal set of
  // wildcard assignments. Independent row maxima can foul a board even when
  // lowering a joker's value makes all three rows legal.
  if (
    gameMode.endsWith('-jokers') &&
    board.top.length === 3 &&
    board.mid.length === 5 &&
    board.bot.length === 5
  ) {
    const exact = evaluateBoard(board.top, board.mid, board.bot, gameMode, flMode);
    if (exact.fouled) return -120;

    const syncExactRow = (
      row: RowSummary,
      score: number,
      royalty: number,
      rowId: 0 | 1 | 2,
    ) => {
      const category = scoreCategory(score);
      const strength = scoreToStrength(score);
      const winProb = estimateRowWinProb(rowId, score, oppInFL);
      row.exactScore = score;
      row.minMadeCat = category;
      row.minMadeScore = score;
      row.maxPossibleCat = category;
      row.strength = strength;
      row.strengthFloor = strength;
      row.strengthCeil = strength;
      row.expectedRoyalty = royalty;
      row.expectedWinProb = winProb;
      row.expectedWinVal = 2 * winProb - 1;
      row.expectedStayVal =
        rowId === 0
          ? category === CAT_TRIPS ? getStayFLEV(gameMode) : 0
          : rowId === 2 && category >= CAT_QUADS
            ? getStayFLEV(gameMode)
            : 0;
      row.expectedFLVal = rowId === 0
        ? getFLEntryValue(score, gameMode, flMode)
        : 0;
    };

    syncExactRow(topS, exact.topScore, exact.topRoyalty, 0);
    syncExactRow(midS, exact.midScore, exact.midRoyalty, 1);
    syncExactRow(botS, exact.botScore, exact.botRoyalty, 2);
  }

  // Hard foul checks (exact scores, monotonic lower bounds, and category feasibility).
  if (topS.complete && midS.complete && midS.exactScore < topS.exactScore) {
    return -120;
  }
  if (midS.complete && botS.complete && botS.exactScore < midS.exactScore) {
    return -120;
  }
  if (topS.complete && botS.complete && botS.exactScore < topS.exactScore) {
    return -120;
  }
  if (botS.complete && midS.minMadeScore > botS.exactScore) {
    return -120;
  }
  if (midS.complete && topS.minMadeScore > midS.exactScore) {
    return -120;
  }
  if (botS.complete && topS.minMadeScore > botS.exactScore) {
    return -120;
  }
  if (topS.minMadeCat > midS.maxPossibleCat) {
    return -115;
  }
  if (midS.minMadeCat > botS.maxPossibleCat) {
    return -115;
  }
  if (topS.minMadeCat > botS.maxPossibleCat) {
    return -115;
  }

  // Foul risk estimation across Top->Mid and Mid->Bot.
  const midSlots = 5 - board.mid.length;
  const botSlots = 5 - board.bot.length;
  const topSlots = 3 - board.top.length;

  let pFoulTM = 0;
  if (topS.complete && midS.complete) {
    pFoulTM = midS.exactScore < topS.exactScore ? 1 : 0;
  } else {
    const gapTM = midS.strength - topS.strength;
    const scaleTM = 0.75 + 0.30 * (midSlots + topSlots);
    pFoulTM = 1 / (1 + Math.exp((gapTM / scaleTM) * 2.8));
    if (topS.complete && scoreCategory(topS.exactScore) >= CAT_ONE_PAIR && midS.strengthFloor < topS.strength) {
      const floorPenalty = 1 / (1 + Math.exp((midS.strength - topS.strength) * 1.9));
      pFoulTM = Math.max(pFoulTM, floorPenalty);
    }
    if (midSlots <= 1 && gapTM < 0) {
      pFoulTM = Math.max(pFoulTM, 0.72);
    }
  }

  let pFoulMB = 0;
  if (midS.complete && botS.complete) {
    pFoulMB = botS.exactScore < midS.exactScore ? 1 : 0;
  } else {
    const gapMB = botS.strength - midS.strength;
    const scaleMB = 0.78 + 0.32 * (botSlots + midSlots);
    pFoulMB = 1 / (1 + Math.exp((gapMB / scaleMB) * 2.8));
    if (midS.complete && scoreCategory(midS.exactScore) >= CAT_TWO_PAIR && botS.strengthFloor < midS.strength) {
      const floorPenalty = 1 / (1 + Math.exp((botS.strength - midS.strength) * 1.85));
      pFoulMB = Math.max(pFoulMB, floorPenalty);
    }
    if (botSlots <= 1 && gapMB < 0) {
      pFoulMB = Math.max(pFoulMB, 0.72);
    }
  }

  const pFoul = Math.min(0.98, 1 - (1 - pFoulTM) * (1 - pFoulMB));

  // Optional opponent board adjustment (only visible cards).
  let oppRoyaltyEst = oppInFL ? 7.5 : 2.2;
  let oppFouled = false;
  let oppAdjustment = 0;

  if (oppBoard && !oppInFL) {
    const oppComplete =
      oppBoard.top.length === 3 &&
      oppBoard.mid.length === 5 &&
      oppBoard.bot.length === 5;

    if (oppComplete) {
      const ot = eval3(oppBoard.top[0], oppBoard.top[1], oppBoard.top[2]);
      const om = eval5(
        oppBoard.mid[0],
        oppBoard.mid[1],
        oppBoard.mid[2],
        oppBoard.mid[3],
        oppBoard.mid[4],
      );
      const ob = eval5(
        oppBoard.bot[0],
        oppBoard.bot[1],
        oppBoard.bot[2],
        oppBoard.bot[3],
        oppBoard.bot[4],
      );
      if (ob < om || om < ot) {
        oppFouled = true;
        oppRoyaltyEst = 0;
      } else {
        oppRoyaltyEst = topRoyalty(ot) + midRoyalty(om) + botRoyalty(ob);
        // Compare locked rows directly when ours are complete or near-complete.
        if (topS.complete) {
          oppAdjustment += topS.exactScore > ot ? 0.55 : topS.exactScore < ot ? -0.55 : 0;
        }
        if (midS.complete) {
          oppAdjustment += midS.exactScore > om ? 0.65 : midS.exactScore < om ? -0.65 : 0;
        }
        if (botS.complete) {
          oppAdjustment += botS.exactScore > ob ? 0.65 : botS.exactScore < ob ? -0.65 : 0;
        }
      }
    } else if (
      oppBoard.top.length === 3 ||
      oppBoard.mid.length === 5 ||
      oppBoard.bot.length === 5
    ) {
      let lockedOppRoy = 0;
      if (oppBoard.top.length === 3) {
        const ot = eval3(oppBoard.top[0], oppBoard.top[1], oppBoard.top[2]);
        lockedOppRoy += topRoyalty(ot);
        if (topS.complete) {
          oppAdjustment += topS.exactScore > ot ? 0.45 : topS.exactScore < ot ? -0.45 : 0;
        }
      }
      if (oppBoard.mid.length === 5) {
        const om = eval5(
          oppBoard.mid[0],
          oppBoard.mid[1],
          oppBoard.mid[2],
          oppBoard.mid[3],
          oppBoard.mid[4],
        );
        lockedOppRoy += midRoyalty(om);
        if (midS.complete) {
          oppAdjustment += midS.exactScore > om ? 0.55 : midS.exactScore < om ? -0.55 : 0;
        }
      }
      if (oppBoard.bot.length === 5) {
        const ob = eval5(
          oppBoard.bot[0],
          oppBoard.bot[1],
          oppBoard.bot[2],
          oppBoard.bot[3],
          oppBoard.bot[4],
        );
        lockedOppRoy += botRoyalty(ob);
        if (botS.complete) {
          oppAdjustment += botS.exactScore > ob ? 0.55 : botS.exactScore < ob ? -0.55 : 0;
        }
      }
      oppRoyaltyEst = Math.max(oppRoyaltyEst, lockedOppRoy);
    }
  }

  const totalOwnRoyalty =
    topS.expectedRoyalty + midS.expectedRoyalty + botS.expectedRoyalty;
  const totalFL = topS.expectedFLVal + botS.expectedStayVal;
  const scoopEV =
    topS.complete && midS.complete && botS.complete && !oppBoard?.top?.length
      ? 3.0 *
        (topS.expectedWinProb * midS.expectedWinProb * botS.expectedWinProb -
          (1 - topS.expectedWinProb) *
            (1 - midS.expectedWinProb) *
            (1 - botS.expectedWinProb))
      : 0;
  const lineWinEV =
    topS.expectedWinVal + midS.expectedWinVal + botS.expectedWinVal + scoopEV;

  if (oppFouled) {
    // Opponent already fouled: line wins are automatic +6 if we don't foul!
    const safeEV = (1 - pFoul) * (6 + totalOwnRoyalty + totalFL) - pFoul * 2.0;
    return safeEV - (topS.brickPenalty + botS.brickPenalty) * 0.4;
  }

  const foulStake = 6.0 + totalOwnRoyalty + oppRoyaltyEst + totalFL * 0.5;
  const rawEV =
    (1 - pFoul) * (totalOwnRoyalty + totalFL + lineWinEV + oppAdjustment) -
    pFoul * foulStake;

  // Mild preference for keeping Top/Bottom clean and preserving Middle flexibility.
  const shapeBonus =
    (board.bot.length >= board.mid.length ? 0.15 : -0.1) -
    topS.brickPenalty -
    botS.brickPenalty * 0.85;

  return rawEV + shapeBonus;
}

/** Generate all legal moves for Street 2+ (Pineapple: 3 cards place 2 discard 1; Classic: 1 card place 1). */
export function generateLegalMoves(
  board: Board,
  dealt: readonly Card[],
  placeCount: number,
): Move[] {
  const tOpen = ROW_CAPACITY[0] - board.top.length;
  const mOpen = ROW_CAPACITY[1] - board.mid.length;
  const bOpen = ROW_CAPACITY[2] - board.bot.length;
  const moves: Move[] = [];

  if (placeCount === 1 && dealt.length === 1) {
    const c = dealt[0];
    if (tOpen >= 1) moves.push({ placements: [{ card: c, row: 0 }], discard: null });
    if (mOpen >= 1) moves.push({ placements: [{ card: c, row: 1 }], discard: null });
    if (bOpen >= 1) moves.push({ placements: [{ card: c, row: 2 }], discard: null });
    return moves;
  }

  if (placeCount === 2 && dealt.length === 3) {
    const open = [tOpen, mOpen, bOpen];
    for (let dIdx = 0; dIdx < 3; dIdx++) {
      const discard = dealt[dIdx];
      const c0 = dealt[dIdx === 0 ? 1 : 0];
      const c1 = dealt[dIdx === 2 ? 1 : 2];
      for (let r0 = 0 as RowId; r0 < 3; r0 = (r0 + 1) as RowId) {
        if (open[r0] < 1) continue;
        open[r0]--;
        for (let r1 = 0 as RowId; r1 < 3; r1 = (r1 + 1) as RowId) {
          if (open[r1] < 1) continue;
          moves.push({
            placements: [
              { card: c0, row: r0 },
              { card: c1, row: r1 },
            ],
            discard,
          });
        }
        open[r0]++;
      }
    }
    return moves;
  }

  throw new Error(
    `Unsupported move generation: dealt=${dealt.length}, placeCount=${placeCount}`,
  );
}

/** Generate all 232 legal Street-1 assignments of 5 cards to (Top, Mid, Bot) with |Top| <= 3. */
export function generateStreet1Moves(dealt: readonly Card[]): Move[] {
  if (dealt.length !== 5) {
    throw new Error(`Street 1 expects 5 dealt cards, got ${dealt.length}`);
  }
  const moves: Move[] = [];
  const rows: [RowId, RowId, RowId, RowId, RowId] = [0, 0, 0, 0, 0];

  for (let r0 = 0 as RowId; r0 < 3; r0 = (r0 + 1) as RowId) {
    rows[0] = r0;
    const t0 = r0 === 0 ? 1 : 0;
    for (let r1 = 0 as RowId; r1 < 3; r1 = (r1 + 1) as RowId) {
      rows[1] = r1;
      const t1 = t0 + (r1 === 0 ? 1 : 0);
      for (let r2 = 0 as RowId; r2 < 3; r2 = (r2 + 1) as RowId) {
        rows[2] = r2;
        const t2 = t1 + (r2 === 0 ? 1 : 0);
        for (let r3 = 0 as RowId; r3 < 3; r3 = (r3 + 1) as RowId) {
          rows[3] = r3;
          const t3 = t2 + (r3 === 0 ? 1 : 0);
          if (t3 > 3) continue;
          for (let r4 = 0 as RowId; r4 < 3; r4 = (r4 + 1) as RowId) {
            if (t3 + (r4 === 0 ? 1 : 0) > 3) continue;
            rows[4] = r4;
            const placements: Placement[] = [
              { card: dealt[0], row: r0 },
              { card: dealt[1], row: r1 },
              { card: dealt[2], row: r2 },
              { card: dealt[3], row: r3 },
              { card: dealt[4], row: r4 },
            ];
            moves.push({ placements, discard: null });
          }
        }
      }
    }
  }
  return moves;
}

export function applyMoveToBoardMut(board: Board, move: Move): void {
  for (let i = 0; i < move.placements.length; i++) {
    const pl = move.placements[i];
    if (pl.row === 0) board.top.push(pl.card);
    else if (pl.row === 1) board.mid.push(pl.card);
    else board.bot.push(pl.card);
  }
}

export function undoMoveFromBoardMut(board: Board, move: Move): void {
  for (let i = move.placements.length - 1; i >= 0; i--) {
    const row = move.placements[i].row;
    if (row === 0) board.top.pop();
    else if (row === 1) board.mid.pop();
    else board.bot.pop();
  }
}

/**
 * Fast rollout policy used inside Monte Carlo simulations and as the HeuristicOnly baseline.
 */
export function fastSelectMove(
  board: Board,
  dealt: readonly Card[],
  placeCount: number,
  live: LiveDeckState,
  streetsLeft: number,
  gameMode: GameMode,
  flMode: FLMode,
  oppBoard?: Board,
  oppInFL = false,
): Move {
  const moves =
    dealt.length === 5 && placeCount === 5
      ? generateStreet1Moves(dealt)
      : generateLegalMoves(board, dealt, placeCount);

  if (moves.length === 1) {
    return moves[0];
  }

  let bestMove = moves[0];
  let bestVal = -1e9;

  for (let i = 0; i < moves.length; i++) {
    const m = moves[i];
    applyMoveToBoardMut(board, m);
    const val = evaluatePartialBoard(
      board,
      live,
      streetsLeft,
      gameMode,
      flMode,
      oppBoard,
      oppInFL,
    );
    undoMoveFromBoardMut(board, m);
    if (val > bestVal) {
      bestVal = val;
      bestMove = m;
    }
  }

  return bestMove;
}

/**
 * Simple naive greedy baseline for benchmark comparison:
 * maximizes immediate made-hand row ranks without live-deck outs or FL lookahead.
 */
export function greedyBaselineMove(
  board: Board,
  dealt: readonly Card[],
  placeCount: number,
): Move {
  const moves =
    dealt.length === 5 && placeCount === 5
      ? generateStreet1Moves(dealt)
      : generateLegalMoves(board, dealt, placeCount);

  let best = moves[0];
  let bestScore = -1e9;

  for (let i = 0; i < moves.length; i++) {
    const m = moves[i];
    applyMoveToBoardMut(board, m);
    const s = scoreGreedyBoard(board);
    undoMoveFromBoardMut(board, m);
    if (s > bestScore) {
      bestScore = s;
      best = m;
    }
  }
  return best;
}

function rowQuickStrength(cards: readonly Card[], isTop: boolean): number {
  if (cards.length === 0) return 0;
  if (isTop && cards.length === 3) {
    const sc = eval3(cards[0], cards[1], cards[2]);
    return scoreToStrength(sc) + topRoyalty(sc) * 0.4;
  }
  if (!isTop && cards.length === 5) {
    const sc = eval5(cards[0], cards[1], cards[2], cards[3], cards[4]);
    return scoreToStrength(sc);
  }
  const counts = new Int32Array(13);
  let sum = 0;
  for (let i = 0; i < cards.length; i++) {
    const ri = Math.min(12, cards[i] >> 2);
    counts[ri]++;
    sum += (ri + 2) * 0.04;
  }
  let bonus = 0;
  for (let ri = 0; ri < 13; ri++) {
    if (counts[ri] === 2) bonus += 1.5 + ri * 0.1;
    else if (counts[ri] === 3) bonus += 4.5 + ri * 0.1;
    else if (counts[ri] === 4) bonus += 9.5;
  }
  return bonus + sum;
}

function scoreGreedyBoard(board: Board): number {
  const tComplete = board.top.length === 3;
  const mComplete = board.mid.length === 5;
  const bComplete = board.bot.length === 5;
  if (tComplete && mComplete && bComplete) {
    const ts = eval3(board.top[0], board.top[1], board.top[2]);
    const ms = eval5(board.mid[0], board.mid[1], board.mid[2], board.mid[3], board.mid[4]);
    const bs = eval5(board.bot[0], board.bot[1], board.bot[2], board.bot[3], board.bot[4]);
    if (bs < ms || ms < ts) return -1000;
    return 10 + topRoyalty(ts) + midRoyalty(ms) + botRoyalty(bs);
  }

  const ts = rowQuickStrength(board.top, true);
  const ms = rowQuickStrength(board.mid, false);
  const bs = rowQuickStrength(board.bot, false);
  let penalty = 0;
  if (ts > ms + 0.5 && board.mid.length > 0) penalty += (ts - ms) * 5;
  if (ms > bs + 0.5 && board.bot.length > 0) penalty += (ms - bs) * 5;
  return bs * 1.1 + ms * 1.0 + ts * 0.8 - penalty;
}
