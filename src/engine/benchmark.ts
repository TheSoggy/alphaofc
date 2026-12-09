/**
 * Duplicate-deal benchmark harness for Pineapple OFC Bot strength & latency.
 * Evaluates both raw base hands AND full chained Fantasyland sequences!
 * Usage: bun run src/engine/benchmark.ts
 */
import { createDeck, createRng, shuffleInPlace } from './cards';
import { chooseBotMove, greedyBotMove, heuristicBotMove } from './bot';
import { solveFantasyland } from './fantasyland';
import {
  applyFantasylandMove,
  applyNormalMove,
  buildBotObservation,
  createMatchState,
  dealNewHand,
} from './game';
import type { BoardEval, BotObservation, Move } from './types';

type PolicyFn = (
  obs: BotObservation,
  seed: number,
) => {
  move: Move | null;
  flMove?: ReturnType<typeof chooseBotMove>['fantasylandMove'];
  elapsedMs: number;
};

interface MatchSummary {
  name: string;
  pairs: number;
  baseHands: number;
  totalHandsWithFL: number;
  baseNetP0: number;
  basePtsPerHand: number;
  matchNetP0: number;
  matchPtsPerBaseHand: number;
  stdErrMatch: number;
  p0WinPairs: number;
  p0FoulPct: number;
  p1FoulPct: number;
  p0FLPct: number;
  p1FLPct: number;
  p0AvgRoy: number;
  p1AvgRoy: number;
  p0AvgMsPerMove: number;
}

function playHandSequence(
  baseDecks: number[][],
  buttonStart: 0 | 1,
  policy0: PolicyFn,
  policy1: PolicyFn,
  seed: number,
): {
  baseScoreP0: number;
  totalScoreP0: number;
  handsInSeq: number;
  baseEval0: BoardEval;
  baseEval1: BoardEval;
  p0Time: number;
  p0Moves: number;
} {
  let state = createMatchState({
    gameMode: 'pineapple',
    flMode: 'progressive',
    seed,
    button: buttonStart,
  });

  let p0Time = 0;
  let p0Moves = 0;
  let baseScoreP0 = 0;
  let totalScoreP0 = 0;
  let baseEval0!: BoardEval;
  let baseEval1!: BoardEval;
  let handsInSeq = 0;

  // Play the initial hand, plus any chained Fantasyland hands earned!
  const MAX_CHAIN = 4;
  for (let idx = 0; idx < MAX_CHAIN; idx++) {
    state = dealNewHand(state, { customDeck: baseDecks[idx] });
    while (state.phase !== 'SHOWDOWN') {
      const actor = state.activePlayer!;
      const obs = buildBotObservation(state, actor);
      const res =
        actor === 0
          ? policy0(obs, seed + idx * 101 + p0Moves)
          : policy1(obs, seed + idx * 101 + 999);
      if (actor === 0) {
        p0Time += res.elapsedMs;
        p0Moves++;
      }
      if (res.flMove) {
        state = applyFantasylandMove(state, res.flMove);
      } else {
        state = applyNormalMove(state, res.move!);
      }
    }

    const sd = state.showdown!.totalP0;
    totalScoreP0 += sd;
    handsInSeq++;
    if (idx === 0) {
      baseScoreP0 = sd;
      baseEval0 = state.evals[0]!;
      baseEval1 = state.evals[1]!;
    }
    if (state.nextFLCards[0] === 0 && state.nextFLCards[1] === 0) {
      break;
    }
  }

  return {
    baseScoreP0,
    totalScoreP0,
    handsInSeq,
    baseEval0,
    baseEval1,
    p0Time,
    p0Moves,
  };
}

function runDuplicateMatch(
  name: string,
  pairs: number,
  policyA: PolicyFn,
  policyB: PolicyFn,
  seed: number,
): MatchSummary {
  const rng = createRng(seed);
  const baseDeck = createDeck();

  let baseSumDiff = 0;
  let matchSumDiff = 0;
  let sumPairDiffSq = 0;
  let aWinPairs = 0;
  let totalHandsWithFL = 0;

  let aFouls = 0;
  let bFouls = 0;
  let aFL = 0;
  let bFL = 0;
  let aRoy = 0;
  let bRoy = 0;
  let aTime = 0;
  let aMoves = 0;

  for (let i = 0; i < pairs; i++) {
    const decks = [
      shuffleInPlace(baseDeck.slice(), rng),
      shuffleInPlace(baseDeck.slice(), rng),
      shuffleInPlace(baseDeck.slice(), rng),
      shuffleInPlace(baseDeck.slice(), rng),
    ];
    const button = (i & 1) as 0 | 1;

    const r1 = playHandSequence(decks, button, policyA, policyB, seed + i * 2 + 1);
    const r2 = playHandSequence(decks, button, policyB, policyA, seed + i * 2 + 2);

    totalHandsWithFL += r1.handsInSeq + r2.handsInSeq;

    const basePairNet = r1.baseScoreP0 - r2.baseScoreP0;
    const matchPairNet = r1.totalScoreP0 - r2.totalScoreP0;

    baseSumDiff += basePairNet;
    matchSumDiff += matchPairNet;
    sumPairDiffSq += matchPairNet * matchPairNet;
    if (matchPairNet > 0) aWinPairs++;

    aFouls += (r1.baseEval0.fouled ? 1 : 0) + (r2.baseEval1.fouled ? 1 : 0);
    bFouls += (r1.baseEval1.fouled ? 1 : 0) + (r2.baseEval0.fouled ? 1 : 0);
    aFL += (r1.baseEval0.qualifiesFL ? 1 : 0) + (r2.baseEval1.qualifiesFL ? 1 : 0);
    bFL += (r1.baseEval1.qualifiesFL ? 1 : 0) + (r2.baseEval0.qualifiesFL ? 1 : 0);
    aRoy += r1.baseEval0.totalRoyalty + r2.baseEval1.totalRoyalty;
    bRoy += r1.baseEval1.totalRoyalty + r2.baseEval0.totalRoyalty;
    aTime += r1.p0Time;
    aMoves += r1.p0Moves;
  }

  const baseHands = pairs * 2;
  const meanPair = matchSumDiff / pairs;
  const varPair = Math.max(0, sumPairDiffSq / pairs - meanPair * meanPair);
  const stdErrMatch = Math.sqrt(varPair / pairs) / 2;

  return {
    name,
    pairs,
    baseHands,
    totalHandsWithFL,
    baseNetP0: baseSumDiff,
    basePtsPerHand: baseSumDiff / baseHands,
    matchNetP0: matchSumDiff,
    matchPtsPerBaseHand: matchSumDiff / baseHands,
    stdErrMatch,
    p0WinPairs: aWinPairs,
    p0FoulPct: (aFouls / baseHands) * 100,
    p1FoulPct: (bFouls / baseHands) * 100,
    p0FLPct: (aFL / baseHands) * 100,
    p1FLPct: (bFL / baseHands) * 100,
    p0AvgRoy: aRoy / baseHands,
    p1AvgRoy: bRoy / baseHands,
    p0AvgMsPerMove: aMoves > 0 ? aTime / aMoves : 0,
  };
}

const sharkPolicy: PolicyFn = (obs, seed) => {
  const d = chooseBotMove(obs, 'shark', seed);
  return { move: d.move, flMove: d.fantasylandMove, elapsedMs: d.elapsedMs };
};

const grandmasterPolicy: PolicyFn = (obs, seed) => {
  const d = chooseBotMove(obs, 'grandmaster', seed);
  return { move: d.move, flMove: d.fantasylandMove, elapsedMs: d.elapsedMs };
};

const heuristicPolicy: PolicyFn = (obs) => {
  const t0 = performance.now();
  if (obs.myInFL) {
    const res = solveFantasyland(obs.dealtCards, {
      gameMode: obs.gameMode,
      flMode: obs.flMode,
      oppInFL: obs.oppInFL,
    });
    return { move: null, flMove: res.move, elapsedMs: performance.now() - t0 };
  }
  const move = heuristicBotMove(obs);
  return { move, elapsedMs: performance.now() - t0 };
};

const greedyPolicy: PolicyFn = (obs) => {
  const t0 = performance.now();
  if (obs.myInFL) {
    const res = solveFantasyland(obs.dealtCards, {
      gameMode: obs.gameMode,
      flMode: obs.flMode,
      oppInFL: obs.oppInFL,
    });
    return { move: null, flMove: res.move, elapsedMs: performance.now() - t0 };
  }
  const move = greedyBotMove(obs);
  return { move, elapsedMs: performance.now() - t0 };
};

function printSummary(s: MatchSummary) {
  console.log(
    `\n=== ${s.name} (${s.pairs} duplicate pairs = ${s.baseHands} base / ${s.totalHandsWithFL} total w/ FL) ===`,
  );
  console.log(
    `Match EV (incl. FL): ${s.matchNetP0 >= 0 ? '+' : ''}${s.matchNetP0} pts | ` +
      `${s.matchPtsPerBaseHand >= 0 ? '+' : ''}${s.matchPtsPerBaseHand.toFixed(2)} +/- ${s.stdErrMatch.toFixed(2)} pts/deal | ` +
      `Pairs won: ${s.p0WinPairs}/${s.pairs}`,
  );
  console.log(
    `Base EV (excl. FL):  ${s.baseNetP0 >= 0 ? '+' : ''}${s.baseNetP0} pts | ` +
      `${s.basePtsPerHand >= 0 ? '+' : ''}${s.basePtsPerHand.toFixed(2)} pts/hand`,
  );
  console.log(
    `Foul%: P0 ${s.p0FoulPct.toFixed(1)}% vs P1 ${s.p1FoulPct.toFixed(1)}% | ` +
      `FL%: P0 ${s.p0FLPct.toFixed(1)}% vs P1 ${s.p1FLPct.toFixed(1)}%`,
  );
  console.log(
    `Avg Royalties: P0 +${s.p0AvgRoy.toFixed(2)} vs P1 +${s.p1AvgRoy.toFixed(2)} | ` +
      `P0 Latency: ${s.p0AvgMsPerMove.toFixed(1)} ms/move`,
  );
}

console.log('Running Pineapple OFC Duplicate-Deal Benchmarks (incl. Chained Fantasyland)...');

const s1 = runDuplicateMatch('Shark vs GreedyBaseline', 80, sharkPolicy, greedyPolicy, 10001);
printSummary(s1);

const s2 = runDuplicateMatch('Shark vs HeuristicOnly', 80, sharkPolicy, heuristicPolicy, 20002);
printSummary(s2);

const s3 = runDuplicateMatch('Grandmaster vs HeuristicOnly', 50, grandmasterPolicy, heuristicPolicy, 30003);
printSummary(s3);

const s4 = runDuplicateMatch('Grandmaster vs Shark', 40, grandmasterPolicy, sharkPolicy, 40004);
printSummary(s4);
