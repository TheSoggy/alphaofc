import type { Card } from './cards';
import {
  CAT_HIGH_CARD,
  CAT_ONE_PAIR,
  CAT_QUADS,
  CAT_STRAIGHT,
  CAT_TRIPS,
  CAT_TWO_PAIR,
  botRoyalty,
  eval3,
  eval5,
  midRoyalty,
  qualifiesFantasylandTop,
  scoreCategory,
  scoreV0,
  scoreV1,
  topRoyalty,
} from './evaluator';
import type { Board, BotObservation, RowId } from './types';

export const FEATURE_DIM = 352;

const STRAIGHT_MASKS_288 = new Int32Array([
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

function rowStrengthFromScore288(score: number): number {
  const cat = scoreCategory(score);
  const v0 = scoreV0(score);
  const v1 = scoreV1(score);
  switch (cat) {
    case CAT_HIGH_CARD:
      return (v0 - 2) / 13.0 + (v1 - 2) / 180.0;
    case CAT_ONE_PAIR:
      return 1.2 + ((v0 - 2) / 12.0) * 1.45 + (v1 - 2) / 180.0;
    case CAT_TWO_PAIR:
      return 3.0 + ((v0 - 3) / 11.0) * 1.25 + (v1 - 2) / 120.0;
    case CAT_TRIPS:
      return 4.6 + ((v0 - 2) / 12.0) * 1.1;
    case CAT_STRAIGHT:
      return 6.0 + ((v0 - 5) / 9.0) * 0.85;
    case 5: // Flush
      return 7.1 + ((v0 - 7) / 7.0) * 0.85;
    case 6: // Full House
      return 8.3 + ((v0 - 2) / 12.0) * 1.1 + (v1 - 2) / 150.0;
    case CAT_QUADS:
      return 9.8 + ((v0 - 2) / 12.0) * 0.9;
    default: // Straight Flush
      return 11.0 + ((v0 - 5) / 9.0) * 0.8;
  }
}

interface SimpleRowStats {
  complete: boolean;
  exactScore: number;
  minMadeCat: number;
  minMadeScore: number;
  strength: number;
  royalty: number;
  maxPossibleCat: number;
  madeCat: number;
  maxSameSuit: number;
  singleSuited: boolean;
  straightLive: number;
  flOrStayFlag: number;
  pairHi: number;
  tripR: number;
  quadR: number;
  pairImproveOuts: number;
  liveFlushOuts: number;
  liveFlTopOuts: number;
}

const RANK_CNT_SCRATCH = new Int32Array(13);
const SUIT_CNT_SCRATCH = new Int32Array(4);

function computeRowStats(
  cards: readonly Card[],
  rowId: RowId,
  liveRanks: Int32Array,
  liveSuits: Int32Array,
  out: Float32Array,
  offset: number,
  writeToOut: boolean,
): SimpleRowStats {
  const isTop = rowId === 0;
  const cap = isTop ? 3 : 5;
  const len = cards.length;
  const complete = len === cap;

  if (len === 0) {
    if (writeToOut) {
      for (let i = 0; i < 10; i++) out[offset + i] = 0;
    }
    return {
      complete: false,
      exactScore: 0,
      minMadeCat: CAT_HIGH_CARD,
      minMadeScore: 0,
      strength: 0,
      royalty: 0,
      maxPossibleCat: isTop ? CAT_TRIPS : 8,
      madeCat: CAT_HIGH_CARD,
      maxSameSuit: 0,
      singleSuited: false,
      straightLive: 0,
      flOrStayFlag: 0,
      pairHi: 0,
      tripR: 0,
      quadR: 0,
      pairImproveOuts: 0,
      liveFlushOuts: 0,
      liveFlTopOuts: 0,
    };
  }

  RANK_CNT_SCRATCH.fill(0);
  SUIT_CNT_SCRATCH.fill(0);
  let rankMask = 0;
  let maxRank = 2;
  let secRank = 2;
  let flushSuit = cards[0] & 3;

  for (let i = 0; i < len; i++) {
    const c = cards[i];
    const ri = Math.min(12, c >> 2);
    const s = c >= 52 ? 3 : c & 3;
    const r = ri + 2;
    RANK_CNT_SCRATCH[ri]++;
    SUIT_CNT_SCRATCH[s]++;
    rankMask |= 1 << ri;
    if (r >= maxRank) {
      secRank = maxRank;
      maxRank = r;
    } else if (r > secRank) {
      secRank = r;
    }
  }

  let maxSameSuit = 0;
  for (let s = 0; s < 4; s++) {
    if (SUIT_CNT_SCRATCH[s] > maxSameSuit) maxSameSuit = SUIT_CNT_SCRATCH[s];
  }
  const singleSuited = maxSameSuit === len;

  let quadR = 0;
  let tripR = 0;
  let pairHi = 0;
  let pairLo = 0;
  let distinctRanks = 0;
  for (let ri = 12; ri >= 0; ri--) {
    const cnt = RANK_CNT_SCRATCH[ri];
    if (cnt > 0) distinctRanks++;
    if (cnt === 4) quadR = ri + 2;
    else if (cnt === 3) tripR = ri + 2;
    else if (cnt === 2) {
      if (pairHi === 0) pairHi = ri + 2;
      else pairLo = ri + 2;
    }
  }

  let exactScore = 0;
  let madeCat = CAT_HIGH_CARD;
  let minMadeCat = CAT_HIGH_CARD;
  let minMadeScore =
    (CAT_HIGH_CARD << 20) |
    (maxRank << 16) |
    (len >= 2 ? secRank << 12 : 0);
  let strength = 0;
  let royalty = 0;
  let maxPossibleCat = isTop ? CAT_TRIPS : 8;

  if (quadR > 0) {
    minMadeCat = CAT_QUADS;
    minMadeScore = (CAT_QUADS << 20) | (quadR << 16);
  } else if (tripR > 0) {
    minMadeCat = CAT_TRIPS;
    minMadeScore = (CAT_TRIPS << 20) | (tripR << 16);
  } else if (pairHi > 0 && pairLo > 0) {
    minMadeCat = CAT_TWO_PAIR;
    minMadeScore = (CAT_TWO_PAIR << 20) | (pairHi << 16) | (pairLo << 12);
  } else if (pairHi > 0) {
    minMadeCat = CAT_ONE_PAIR;
    minMadeScore = (CAT_ONE_PAIR << 20) | (pairHi << 16);
  }

  if (complete) {
    exactScore = isTop
      ? eval3(cards[0], cards[1], cards[2])
      : eval5(cards[0], cards[1], cards[2], cards[3], cards[4]);
    madeCat = scoreCategory(exactScore);
    minMadeCat = madeCat;
    minMadeScore = exactScore;
    maxPossibleCat = madeCat;
    strength = rowStrengthFromScore288(exactScore);
    royalty = isTop
      ? topRoyalty(exactScore)
      : rowId === 1
        ? midRoyalty(exactScore)
        : botRoyalty(exactScore);
  } else {
    madeCat = minMadeCat;
    if (quadR > 0) {
      strength = 9.8 + ((quadR - 2) / 12.0) * 0.9;
    } else if (tripR > 0) {
      strength = 4.6 + ((tripR - 2) / 12.0) * 1.1;
    } else if (pairHi > 0 && pairLo > 0) {
      strength = 3.0 + ((pairHi - 3) / 11.0) * 1.25 + (pairLo - 2) / 120.0;
    } else if (pairHi > 0) {
      strength = 1.2 + ((pairHi - 2) / 12.0) * 1.45;
    } else {
      strength = (maxRank - 2) / 13.0 + (len >= 2 ? (secRank - 2) / 180.0 : 0);
    }

    // Exact maxPossibleCat for partial rows (matching heuristic invariants).
    const slots = cap - len;
    if (isTop) {
      if (len === 2) {
        maxPossibleCat =
          pairHi > 0 && liveRanks[pairHi - 2] > 0 ? CAT_TRIPS : CAT_ONE_PAIR;
      } else {
        maxPossibleCat =
          liveRanks[maxRank - 2] >= 2 ? CAT_TRIPS : CAT_ONE_PAIR;
      }
    } else {
      if (quadR > 0) {
        maxPossibleCat = CAT_QUADS;
      } else if (tripR > 0) {
        maxPossibleCat = liveRanks[tripR - 2] > 0 ? CAT_QUADS : 6; // Full House
      } else if (pairHi > 0 && pairLo > 0) {
        maxPossibleCat =
          liveRanks[pairHi - 2] + liveRanks[pairLo - 2] > 0 ? 6 : CAT_TWO_PAIR;
      } else if (pairHi > 0) {
        if (slots >= 2) maxPossibleCat = 6;
        else maxPossibleCat = liveRanks[pairHi - 2] > 0 ? CAT_TRIPS : CAT_TWO_PAIR;
      } else {
        let bestCat = slots >= 2 ? CAT_TWO_PAIR : CAT_ONE_PAIR;
        if (singleSuited && liveSuits[flushSuit] >= slots) {
          bestCat = 5; // Flush
        }
        // Check live straight possibility
        if (slots <= 2) {
          for (let w = 0; w < 10; w++) {
            const wMask = STRAIGHT_MASKS_288[w];
            if ((rankMask & ~wMask) !== 0) continue;
            const missing = wMask & ~rankMask;
            let ok = true;
            for (let ri = 0; ri < 13; ri++) {
              if ((missing & (1 << ri)) !== 0 && liveRanks[ri] <= 0) {
                ok = false;
                break;
              }
            }
            if (ok && bestCat < CAT_STRAIGHT) bestCat = CAT_STRAIGHT;
          }
        } else {
          bestCat = Math.max(bestCat, 6); // 3+ slots left can still hit FH/Straight/Flush
        }
        maxPossibleCat = bestCat;
      }
    }
  }

  let straightLive = 0;
  if (!isTop && minMadeCat === CAT_HIGH_CARD) {
    for (let w = 0; w < 10; w++) {
      const wMask = STRAIGHT_MASKS_288[w];
      if ((rankMask & ~wMask) !== 0) continue;
      const missing = wMask & ~rankMask;
      let ok = true;
      for (let ri = 0; ri < 13; ri++) {
        if ((missing & (1 << ri)) !== 0 && liveRanks[ri] <= 0) {
          ok = false;
          break;
        }
      }
      if (ok) straightLive++;
    }
  }

  let flOrStayFlag = 0;
  if (rowId === 0) {
    flOrStayFlag = complete
      ? qualifiesFantasylandTop(exactScore)
        ? 1
        : 0
      : len === 2 && pairHi >= 12
        ? 1
        : 0;
  } else if (rowId === 1) {
    flOrStayFlag = madeCat >= CAT_TRIPS ? 1 : 0;
  } else {
    flOrStayFlag =
      madeCat >= CAT_STRAIGHT ||
      (singleSuited && len >= 3 && liveSuits[flushSuit] >= 5 - len)
        ? 1
        : 0;
  }

  let pairImproveOuts = 0;
  if (!complete && quadR === 0) {
    if (tripR > 0) {
      pairImproveOuts = liveRanks[tripR - 2];
    } else if (pairHi > 0 && pairLo > 0) {
      pairImproveOuts = liveRanks[pairHi - 2] + liveRanks[pairLo - 2];
    } else if (pairHi > 0) {
      pairImproveOuts = liveRanks[pairHi - 2];
    } else {
      for (let ri = 0; ri < 13; ri++) {
        if (RANK_CNT_SCRATCH[ri] === 1) pairImproveOuts += liveRanks[ri];
      }
    }
  }

  let liveFlushOuts = 0;
  if (
    !isTop &&
    !complete &&
    len >= 2 &&
    singleSuited &&
    liveSuits[flushSuit] >= cap - len
  ) {
    liveFlushOuts = liveSuits[flushSuit];
  }

  let liveFlTopOuts = 0;
  if (isTop && !complete) {
    if (pairHi >= 12) {
      liveFlTopOuts = liveRanks[pairHi - 2];
    } else if (pairHi === 0) {
      for (let ri = 10; ri < 13; ri++) {
        if (RANK_CNT_SCRATCH[ri] === 1) liveFlTopOuts += liveRanks[ri];
      }
    }
  }

  if (writeToOut) {
    out[offset + 0] = complete ? 1.0 : 0.0;
    out[offset + 1] = strength / 12.0;
    out[offset + 2] = madeCat / 8.0;
    out[offset + 3] = maxSameSuit / 5.0;
    out[offset + 4] = singleSuited ? 1.0 : 0.0;
    out[offset + 5] = distinctRanks / 5.0;
    out[offset + 6] = straightLive / 10.0;
    out[offset + 7] = maxRank / 14.0;
    out[offset + 8] = royalty / 25.0;
    out[offset + 9] = flOrStayFlag;
  }

  return {
    complete,
    exactScore,
    minMadeCat,
    minMadeScore,
    strength,
    royalty,
    maxPossibleCat,
    madeCat,
    maxSameSuit,
    singleSuited,
    straightLive,
    flOrStayFlag,
    pairHi,
    tripR,
    quadR,
    pairImproveOuts,
    liveFlushOuts,
    liveFlTopOuts,
  };
}

const SEEN_52_SCRATCH = new Uint8Array(54);
const DUMMY_ROW_OUT = new Float32Array(10);

export interface ObsFeatureCache {
  liveRanks: Int32Array;
  liveSuits: Int32Array;
  deadAndLive: Float32Array;
  tail: Float32Array;
  oppActive: [boolean, boolean];
  oppTop: [SimpleRowStats | null, SimpleRowStats | null];
  oppMid: [SimpleRowStats | null, SimpleRowStats | null];
  oppBot: [SimpleRowStats | null, SimpleRowStats | null];
  oppExtra: [Float32Array, Float32Array];
}

export function buildObsFeatureCache(
  obs: BotObservation,
  extraKnownCards?: readonly Card[],
): ObsFeatureCache {
  SEEN_52_SCRATCH.fill(0);
  for (let i = 0; i < obs.myBoard.top.length; i++) SEEN_52_SCRATCH[obs.myBoard.top[i]] = 1;
  for (let i = 0; i < obs.myBoard.mid.length; i++) SEEN_52_SCRATCH[obs.myBoard.mid[i]] = 1;
  for (let i = 0; i < obs.myBoard.bot.length; i++) SEEN_52_SCRATCH[obs.myBoard.bot[i]] = 1;
  for (let i = 0; i < obs.myDiscards.length; i++) SEEN_52_SCRATCH[obs.myDiscards[i]] = 1;
  for (let i = 0; i < obs.dealtCards.length; i++) SEEN_52_SCRATCH[obs.dealtCards[i]] = 1;
  if (extraKnownCards) {
    for (let i = 0; i < extraKnownCards.length; i++) {
      SEEN_52_SCRATCH[extraKnownCards[i]] = 1;
    }
  }
  for (let o = 0; o < obs.opponents.length; o++) {
    const opp = obs.opponents[o];
    if (!opp.inFL) {
      for (let i = 0; i < opp.board.top.length; i++) SEEN_52_SCRATCH[opp.board.top[i]] = 1;
      for (let i = 0; i < opp.board.mid.length; i++) SEEN_52_SCRATCH[opp.board.mid[i]] = 1;
      for (let i = 0; i < opp.board.bot.length; i++) SEEN_52_SCRATCH[opp.board.bot[i]] = 1;
    }
  }

  const liveRanks = new Int32Array(13);
  const liveSuits = new Int32Array(4);
  const deadAndLive = new Float32Array(69);
  for (let c = 0; c < 52; c++) {
    if (SEEN_52_SCRATCH[c] === 1) {
      deadAndLive[c] = 1.0;
    } else {
      liveRanks[c >> 2]++;
      liveSuits[c & 3]++;
    }
  }
  for (let r = 0; r < 13; r++) deadAndLive[52 + r] = liveRanks[r] / 4.0;
  for (let s = 0; s < 4; s++) deadAndLive[65 + s] = liveSuits[s] / 13.0;

  const tail = new Float32Array(29);
  const maxStreets = obs.gameMode.startsWith('pineapple') ? 5.0 : 9.0;
  let oppInFLCount = 0;
  for (let o = 0; o < obs.opponents.length; o++) {
    if (obs.opponents[o].inFL) oppInFLCount++;
  }
  tail[0] = obs.street / maxStreets;
  tail[1] = Math.max(0, maxStreets - obs.street) / maxStreets;
  tail[2] = obs.button === obs.playerIndex ? 1.0 : 0.0;
  tail[3] = obs.isLastToActOnStreet ? 1.0 : 0.0;
  tail[4] = obs.numPlayers === 3 ? 1.0 : 0.0;
  tail[5] = obs.flMode === 'progressive' ? 1.0 : 0.0;
  tail[6] = oppInFLCount / 2.0;

  const oppActive: [boolean, boolean] = [false, false];
  const oppTop: [SimpleRowStats | null, SimpleRowStats | null] = [null, null];
  const oppMid: [SimpleRowStats | null, SimpleRowStats | null] = [null, null];
  const oppBot: [SimpleRowStats | null, SimpleRowStats | null] = [null, null];
  const oppExtra: [Float32Array, Float32Array] = [new Float32Array(22), new Float32Array(22)];

  for (let slot = 0; slot < 2; slot++) {
    const base = 7 + slot * 11;
    if (slot >= obs.opponents.length) continue;
    const opp = obs.opponents[slot];
    tail[base + 0] = 1.0;
    tail[base + 1] = opp.inFL ? 1.0 : 0.0;
    tail[base + 2] = opp.inFL ? opp.flCardCount / 17.0 : 0.0;

    if (!opp.inFL) {
      tail[base + 3] = opp.board.top.length / 3.0;
      tail[base + 4] = opp.board.mid.length / 5.0;
      tail[base + 5] = opp.board.bot.length / 5.0;

      const ot = computeRowStats(opp.board.top, 0, liveRanks, liveSuits, DUMMY_ROW_OUT, 0, false);
      const om = computeRowStats(opp.board.mid, 1, liveRanks, liveSuits, DUMMY_ROW_OUT, 0, false);
      const ob = computeRowStats(opp.board.bot, 2, liveRanks, liveSuits, DUMMY_ROW_OUT, 0, false);

      tail[base + 6] = ot.strength / 12.0;
      tail[base + 7] = om.strength / 12.0;
      tail[base + 8] = ob.strength / 12.0;
      tail[base + 9] = (ot.royalty + om.royalty + ob.royalty) / 25.0;

      const oppFouled =
        (ot.complete && om.complete && om.exactScore < ot.exactScore) ||
        (om.complete && ob.complete && ob.exactScore < om.exactScore) ||
        (ot.complete && ob.complete && ob.exactScore < ot.exactScore);
      tail[base + 10] = oppFouled ? 1.0 : 0.0;

      oppActive[slot] = true;
      oppTop[slot] = ot;
      oppMid[slot] = om;
      oppBot[slot] = ob;

      const ex = oppExtra[slot];
      ex[0] = ot.complete ? 1.0 : 0.0;
      ex[1] = ot.madeCat / 8.0;
      ex[2] = ot.maxSameSuit / 5.0;
      ex[3] = ot.singleSuited ? 1.0 : 0.0;
      ex[4] = ot.royalty / 25.0;
      ex[5] = ot.flOrStayFlag;
      ex[6] = ot.liveFlTopOuts / 6.0;

      ex[7] = om.complete ? 1.0 : 0.0;
      ex[8] = om.madeCat / 8.0;
      ex[9] = om.maxSameSuit / 5.0;
      ex[10] = om.singleSuited ? 1.0 : 0.0;
      ex[11] = om.straightLive / 10.0;
      ex[12] = om.royalty / 25.0;
      ex[13] = om.liveFlushOuts / 11.0;

      ex[14] = ob.complete ? 1.0 : 0.0;
      ex[15] = ob.madeCat / 8.0;
      ex[16] = ob.maxSameSuit / 5.0;
      ex[17] = ob.singleSuited ? 1.0 : 0.0;
      ex[18] = ob.straightLive / 10.0;
      ex[19] = ob.royalty / 25.0;
      ex[20] = ob.liveFlushOuts / 11.0;

      const foulTension =
        (Math.max(0, ot.strength - om.strength) + Math.max(0, om.strength - ob.strength)) / 12.0;
      ex[21] = foulTension < 0 ? 0 : foulTension > 1 ? 1 : foulTension;
    }
  }

  return {
    liveRanks,
    liveSuits,
    deadAndLive,
    tail,
    oppActive,
    oppTop,
    oppMid,
    oppBot,
    oppExtra,
  };
}

/**
 * Compute 352-float canonical afterstate encoding using precomputed ObsFeatureCache.
 * Must stay 100% identical to C++20 `training/cpp/features.hpp`.
 */
export function encodeAfterstateCached(
  cache: ObsFeatureCache,
  candidateBoard: Board,
  out: Float32Array = new Float32Array(FEATURE_DIM),
): Float32Array {
  out.fill(0, 0, 156);
  for (let i = 0; i < candidateBoard.top.length; i++) out[candidateBoard.top[i]] = 1.0;
  for (let i = 0; i < candidateBoard.mid.length; i++) out[52 + candidateBoard.mid[i]] = 1.0;
  for (let i = 0; i < candidateBoard.bot.length; i++) out[104 + candidateBoard.bot[i]] = 1.0;

  out.set(cache.deadAndLive, 156);

  out[225] = candidateBoard.top.length / 3.0;
  out[226] = candidateBoard.mid.length / 5.0;
  out[227] = candidateBoard.bot.length / 5.0;

  const topS = computeRowStats(
    candidateBoard.top,
    0,
    cache.liveRanks,
    cache.liveSuits,
    out,
    228,
    true,
  );
  const midS = computeRowStats(
    candidateBoard.mid,
    1,
    cache.liveRanks,
    cache.liveSuits,
    out,
    238,
    true,
  );
  const botS = computeRowStats(
    candidateBoard.bot,
    2,
    cache.liveRanks,
    cache.liveSuits,
    out,
    248,
    true,
  );

  out.set(cache.tail, 258);

  const hardFoul =
    (topS.complete && midS.complete && midS.exactScore < topS.exactScore) ||
    (midS.complete && botS.complete && botS.exactScore < midS.exactScore) ||
    (topS.complete && botS.complete && botS.exactScore < topS.exactScore) ||
    (botS.complete && midS.minMadeScore > botS.exactScore) ||
    (midS.complete && topS.minMadeScore > midS.exactScore) ||
    (botS.complete && topS.minMadeScore > botS.exactScore) ||
    topS.minMadeCat > midS.maxPossibleCat ||
    midS.minMadeCat > botS.maxPossibleCat ||
    topS.minMadeCat > botS.maxPossibleCat;

  out[287] = hardFoul ? 1.0 : 0.0;

  out[288] = topS.pairImproveOuts / 9.0;
  out[289] = midS.pairImproveOuts / 12.0;
  out[290] = botS.pairImproveOuts / 12.0;
  out[291] = midS.liveFlushOuts / 11.0;
  out[292] = botS.liveFlushOuts / 11.0;
  out[293] = topS.liveFlTopOuts / 6.0;
  out[294] = (midS.strength - topS.strength) / 12.0;
  out[295] = (botS.strength - midS.strength) / 12.0;
  out[296] = (midS.minMadeCat - topS.minMadeCat) / 8.0;
  out[297] = (botS.minMadeCat - midS.minMadeCat) / 8.0;
  out[298] = topS.minMadeScore > midS.minMadeScore && !midS.complete ? 1.0 : 0.0;
  out[299] = midS.minMadeScore > botS.minMadeScore && !botS.complete ? 1.0 : 0.0;
  out[300] = (topS.royalty + midS.royalty + botS.royalty) / 30.0;
  out[301] =
    (13 - (candidateBoard.top.length + candidateBoard.mid.length + candidateBoard.bot.length)) /
    13.0;
  out[302] = (topS.pairHi > 0 ? topS.pairHi : topS.tripR) / 14.0;
  out[303] =
    (midS.pairHi > 0 ? midS.pairHi : midS.tripR > 0 ? midS.tripR : midS.quadR) / 14.0;

  for (let slot = 0; slot < 2; slot++) {
    const base = 304 + slot * 24;
    if (!cache.oppActive[slot]) {
      out.fill(0, base, base + 24);
      continue;
    }
    const ot = cache.oppTop[slot]!;
    const om = cache.oppMid[slot]!;
    const ob = cache.oppBot[slot]!;
    out.set(cache.oppExtra[slot], base);
    out[base + 22] =
      (topS.strength - ot.strength + (midS.strength - om.strength) + (botS.strength - ob.strength)) /
      24.0;
    let lockedDiff = 0;
    if (topS.complete && ot.complete) {
      lockedDiff += topS.exactScore > ot.exactScore ? 1 : topS.exactScore < ot.exactScore ? -1 : 0;
    }
    if (midS.complete && om.complete) {
      lockedDiff += midS.exactScore > om.exactScore ? 1 : midS.exactScore < om.exactScore ? -1 : 0;
    }
    if (botS.complete && ob.complete) {
      lockedDiff += botS.exactScore > ob.exactScore ? 1 : botS.exactScore < ob.exactScore ? -1 : 0;
    }
    out[base + 23] = lockedDiff / 3.0;
  }

  return out;
}

/**
 * Compute exact 352-float canonical afterstate encoding.
 * Must stay 100% identical to C++20 `training/cpp/features.hpp`.
 */
export function encodeAfterstateFromObservation(
  obs: BotObservation,
  candidateBoard: Board,
  extraKnownCards?: readonly Card[],
  out: Float32Array = new Float32Array(FEATURE_DIM),
): Float32Array {
  const cache = buildObsFeatureCache(obs, extraKnownCards);
  return encodeAfterstateCached(cache, candidateBoard, out);
}
