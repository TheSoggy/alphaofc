import { describe, expect, it } from 'vitest';
import { createDeck, createRng, parseCards, shuffleInPlace } from '../cards';
import {
  CAT_QUADS,
  CAT_TRIPS,
  botRoyalty,
  eval3,
  eval5,
  midRoyalty,
  scoreCategory,
  topRoyalty,
} from '../evaluator';
import {
  estimateRowWinProb,
  getStayFLEV,
  solveFantasyland,
} from '../fantasyland';
import type { GameMode } from '../types';

/** Brute-force reference solver to certify exactness of branch-and-bound pruning. */
function bruteForceFantasyland(
  cards: number[],
  gameMode: GameMode,
  oppInFL: boolean,
): number {
  const n = cards.length;
  const stayEV = getStayFLEV(gameMode);
  let best = -1e9;

  const chooseCombos = (indices: number[], k: number): number[][] => {
    const out: number[][] = [];
    const cur: number[] = [];
    const dfs = (start: number) => {
      if (cur.length === k) {
        out.push(cur.slice());
        return;
      }
      for (let i = start; i <= indices.length - (k - cur.length); i++) {
        cur.push(indices[i]);
        dfs(i + 1);
        cur.pop();
      }
    };
    dfs(0);
    return out;
  };

  const allIdx = Array.from({ length: n }, (_, i) => i);
  for (const bIdx of chooseCombos(allIdx, 5)) {
    const bScore = eval5(
      cards[bIdx[0]],
      cards[bIdx[1]],
      cards[bIdx[2]],
      cards[bIdx[3]],
      cards[bIdx[4]],
    );
    const bSet = new Set(bIdx);
    const rem1 = allIdx.filter((i) => !bSet.has(i));
    for (const mIdx of chooseCombos(rem1, 5)) {
      const mScore = eval5(
        cards[mIdx[0]],
        cards[mIdx[1]],
        cards[mIdx[2]],
        cards[mIdx[3]],
        cards[mIdx[4]],
      );
      if (bScore < mScore) continue;
      const mSet = new Set(mIdx);
      const rem2 = rem1.filter((i) => !mSet.has(i));
      for (const tIdx of chooseCombos(rem2, 3)) {
        const tScore = eval3(cards[tIdx[0]], cards[tIdx[1]], cards[tIdx[2]]);
        if (mScore < tScore) continue;

        const pB = estimateRowWinProb(2, bScore, oppInFL);
        const pM = estimateRowWinProb(1, mScore, oppInFL);
        const pT = estimateRowWinProb(0, tScore, oppInFL);

        const stays =
          scoreCategory(bScore) >= CAT_QUADS || scoreCategory(tScore) === CAT_TRIPS;

        const val =
          botRoyalty(bScore) +
          (2 * pB - 1) +
          midRoyalty(mScore) +
          (2 * pM - 1) +
          topRoyalty(tScore) +
          (2 * pT - 1) +
          (stays ? stayEV : 0) +
          3 * (pB * pM * pT - (1 - pB) * (1 - pM) * (1 - pT));

        if (val > best) best = val;
      }
    }
  }
  return best;
}

describe('fantasyland solver', () => {
  it('matches exact brute-force oracle on 13-card and 14-card random hands', () => {
    const rng = createRng(424242);
    const deck = createDeck();

    // 10 random 13-card Classic FL hands
    for (let i = 0; i < 10; i++) {
      shuffleInPlace(deck, rng);
      const hand = deck.slice(0, 13);
      const oppInFL = i % 3 === 0;
      const solverRes = solveFantasyland(hand, {
        gameMode: 'classic',
        flMode: 'standard',
        oppInFL,
      });
      const oracleVal = bruteForceFantasyland(hand, 'classic', oppInFL);
      expect(solverRes.evalResult.fouled).toBe(false);
      expect(solverRes.objectiveValue).toBeCloseTo(oracleVal, 8);
    }

    // 4 random 14-card Pineapple FL hands
    for (let i = 0; i < 4; i++) {
      shuffleInPlace(deck, rng);
      const hand = deck.slice(0, 14);
      const solverRes = solveFantasyland(hand, {
        gameMode: 'pineapple',
        flMode: 'progressive',
        oppInFL: false,
      });
      const oracleVal = bruteForceFantasyland(hand, 'pineapple', false);
      expect(solverRes.evalResult.fouled).toBe(false);
      expect(solverRes.objectiveValue).toBeCloseTo(oracleVal, 8);
    }
  });

  it('never double-counts stay-in-FL bonus when both Trips Top and Quads Bot are possible', () => {
    // Hand has 4 Aces, 3 Kings, 3 Queens, plus filler -> can make Quad Aces Bot & Trip Kings Top!
    const hand = parseCards('As Ah Ad Ac Ks Kh Kd Qs Qh Qd 9c 8c 7c 2d');
    const res = solveFantasyland(hand, {
      gameMode: 'pineapple',
      flMode: 'progressive',
    });
    expect(res.evalResult.fouled).toBe(false);
    expect(res.evalResult.staysFL).toBe(true);
    // Exact check: verify objectiveValue matches bruteForce (which counts stayEV once).
    const oracle = bruteForceFantasyland(hand, 'pineapple', false);
    expect(res.objectiveValue).toBeCloseTo(oracle, 8);
  });

  it('solves 15, 16, and 17-card Fantasyland hands fast and finds Stay-in-FL / monster lines', () => {
    // 17-card monster hand with Royal Flush in Spades possible + Trips/Pairs
    const hand17 = parseCards(
      'As Ks Qs Js Ts Ad Ac Ah Kd Kh 9h 9d 6c 5c 4c 3c 2c',
    );
    const res17 = solveFantasyland(hand17, {
      gameMode: 'pineapple',
      flMode: 'progressive',
      timeBudgetMs: 1000,
    });
    expect(res17.evalResult.fouled).toBe(false);
    expect(res17.timedOut).toBe(false);
    expect(res17.elapsedMs).toBeLessThan(350);
    // Should generate massive royalties + stay in FL
    expect(res17.evalResult.totalRoyalty).toBeGreaterThanOrEqual(30);
    expect(res17.evalResult.staysFL).toBe(true);

    // Random 17-card hands benchmarked under 250ms each
    const rng = createRng(7777);
    const deck = createDeck();
    for (let i = 0; i < 5; i++) {
      shuffleInPlace(deck, rng);
      const h = deck.slice(0, 17);
      const r = solveFantasyland(h, { timeBudgetMs: 500 });
      expect(r.evalResult.fouled).toBe(false);
      expect(r.timedOut).toBe(false);
      expect(r.elapsedMs).toBeLessThan(250);
    }
  });
});
