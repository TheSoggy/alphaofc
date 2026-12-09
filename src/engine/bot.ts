import { solveFantasyland } from './fantasyland';
import { streetPlaceCount, cloneBoard, maxStreetsFor } from './game';
import {
  fastSelectMove,
  greedyBaselineMove,
  updateLiveDeckFromLists,
} from './heuristic';
import type { AlphaOFCModel } from './nn';
import { mergePuctShards, runPuctShard, type SearchBudgetTier } from './puct';
import type { BotDecision, BotObservation, Move } from './types';
import { normalizeDifficulty } from './types';

export { collectUnseenCardsFromObs as collectUnseenCards } from './puct';

/**
 * Fast heuristic-only move (used as a benchmark baseline).
 */
export function heuristicBotMove(obs: BotObservation): Move {
  const live = updateLiveDeckFromLists(
    obs.myBoard,
    obs.myDiscards,
    obs.dealtCards,
    obs.oppBoard,
    undefined,
    obs.gameMode.endsWith('-jokers'),
  );
  if (obs.opponents.length > 1 && !obs.opponents[1].inFL) {
    const b2 = obs.opponents[1].board;
    for (const c of [...b2.top, ...b2.mid, ...b2.bot]) {
      if (c >= 52) { live.unseenCount--; continue; }
      live.ranks[c >> 2]--;
      live.suits[c & 3]--;
      live.suitMasks[c & 3] &= ~(1 << (c >> 2));
      live.unseenCount--;
    }
  }
  const maxStreets = maxStreetsFor(obs.gameMode);
  const streetsLeft = Math.max(0, maxStreets - obs.street);
  const placeCount = streetPlaceCount(obs.gameMode, obs.street);
  return fastSelectMove(
    cloneBoard(obs.myBoard),
    obs.dealtCards,
    placeCount,
    live,
    streetsLeft,
    obs.gameMode,
    obs.flMode,
    obs.oppBoard,
    obs.oppInFL,
  );
}

/**
 * Naive greedy move exported for benchmark comparisons.
 */
export function greedyBotMove(obs: BotObservation): Move {
  const placeCount = streetPlaceCount(obs.gameMode, obs.street);
  return greedyBaselineMove(cloneBoard(obs.myBoard), obs.dealtCards, placeCount);
}

/**
 * Synchronous single-thread entry point for bot moves & tests.
 * Uses exact Branch-and-Bound solver for Fantasyland, and AlphaZero PUCT
 * (with optional quantized NN weights) for normal streets.
 */
export function chooseBotMove(
  obs: BotObservation,
  difficulty: SearchBudgetTier | string = 'alphaofc',
  seed = 1337,
  model: AlphaOFCModel | null = null,
): BotDecision {
  const start = performance.now();
  const tier: SearchBudgetTier =
    difficulty === 'deep' ? 'deep' : normalizeDifficulty(difficulty);

  if (obs.myInFL) {
    const oppInFL = obs.opponents.some((o) => o.inFL);
    const res = solveFantasyland(obs.dealtCards, {
      gameMode: obs.gameMode,
      flMode: obs.flMode,
      oppInFL,
      numOpponents: obs.numPlayers - 1,
      timeBudgetMs: tier === 'fast' ? 200 : 500,
    });
    return {
      move: null,
      fantasylandMove: res.move,
      ev: res.objectiveValue,
      foulRate: res.evalResult.fouled ? 1 : 0,
      flRate: res.evalResult.staysFL ? 1 : 0,
      avgRoyalties: res.evalResult.totalRoyalty,
      candidates: [],
      rolloutsRun: res.nodesVisited,
      elapsedMs: performance.now() - start,
      usedNeuralNet: false,
    };
  }

  const shard = runPuctShard(obs, tier, model, seed);
  return mergePuctShards([shard]);
}

export function analyzePosition(
  obs: BotObservation,
  difficulty: SearchBudgetTier | string = 'alphaofc',
  seed = 4242,
  model: AlphaOFCModel | null = null,
): BotDecision {
  return chooseBotMove(obs, difficulty, seed, model);
}
