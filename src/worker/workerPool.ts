import type { Card } from '../engine/cards';
import type { FantasylandSolveResult } from '../engine/fantasyland';
import { boardCardCount, maxStreetsFor } from '../engine/game';
import {
  finalizeRankedCandidates,
  generateRootMoves,
  mergePuctShards,
  scoreRootMoveSlice,
  selectRound1Finalists,
  serializeMoveKey,
  TIER_CONFIG,
  type PreRankedCandidate,
  type PuctShardResult,
  type SearchBudgetTier,
} from '../engine/puct';
import type {
  BotDecision,
  BotObservation,
  CandidateAnalysis,
  Difficulty,
  FLMode,
  GameMode,
  StreetSnapshot,
} from '../engine/types';
import { normalizeDifficulty } from '../engine/types';
import type {
  ModelUrls,
  RootChunkResult,
  WorkerRequest,
  WorkerResponse,
} from './botWorker';

export class BotCancelledError extends Error {
  constructor() {
    super('Bot request cancelled');
    this.name = 'BotCancelledError';
  }
}

export type ReviewGrade = 'Best' | 'Good' | 'Inaccuracy' | 'Mistake' | 'Blunder';

export interface StreetReviewEntry {
  snapshot: StreetSnapshot;
  playedEV: number;
  bestEV: number;
  evLoss: number;
  grade: ReviewGrade;
  topCandidates: CandidateAnalysis[];
  playedSummary: string;
  bestSummary: string;
}

export interface HandReviewReport {
  accuracyPct: number;
  totalEvLoss: number;
  entries: StreetReviewEntry[];
}

type WorkerPayload = WorkerRequest extends infer T
  ? T extends WorkerRequest
    ? Omit<T, 'id'>
    : never
  : never;

interface PendingEntry {
  resolve: (value: unknown) => void;
  reject: (reason?: unknown) => void;
}

function resolveModelUrls(): ModelUrls | undefined {
  if (typeof window === 'undefined') return undefined;
  return {
    p2: new URL('models/ofc_2p.bin', window.location.href).href,
    p3: new URL('models/ofc_3p.bin', window.location.href).href,
  };
}

function classifyEvLoss(loss: number): ReviewGrade {
  if (loss < 0.15) return 'Best';
  if (loss < 0.55) return 'Good';
  if (loss < 1.3) return 'Inaccuracy';
  if (loss < 2.6) return 'Mistake';
  return 'Blunder';
}

class ParallelBotWorkerPool {
  private workers: Worker[] = [];
  private nextId = 1;
  private cancelEpoch = 0;
  private pendingByWorker: Array<Map<number, PendingEntry>> = [];
  private lastUsedNN = false;

  getPoolSize(): number {
    if (typeof navigator === 'undefined') return 2;
    const cores = navigator.hardwareConcurrency || 4;
    const isMobile = /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent);
    return Math.min(isMobile ? 4 : 6, Math.max(2, cores - 1));
  }

  getLastUsedNN(): boolean {
    return this.lastUsedNN;
  }

  private ensurePool(): Worker[] {
    const target = this.getPoolSize();
    while (this.workers.length < target) {
      const idx = this.workers.length;
      const w = new Worker(new URL('./botWorker.ts', import.meta.url), {
        type: 'module',
      });
      const map = new Map<number, PendingEntry>();
      w.onmessage = (event: MessageEvent<WorkerResponse>) => {
        const res = event.data;
        const entry = map.get(res.id);
        if (!entry) return;
        map.delete(res.id);
        if (res.ok) entry.resolve(res.result);
        else entry.reject(new Error(res.error));
      };
      w.onerror = (err) => {
        const error = new Error(err.message || 'Bot worker failed');
        for (const [, entry] of map) entry.reject(error);
        map.clear();
      };
      this.workers[idx] = w;
      this.pendingByWorker[idx] = map;
    }
    return this.workers;
  }

  private sendTo<T>(workerIdx: number, payload: WorkerPayload): Promise<T> {
    const workers = this.ensurePool();
    const w = workers[workerIdx % workers.length];
    const map = this.pendingByWorker[workerIdx % workers.length];
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      map.set(id, { resolve: resolve as (v: unknown) => void, reject });
      w.postMessage({ ...payload, id } as WorkerRequest);
    });
  }

  cancelPending(): void {
    this.cancelEpoch++;
    let anyPending = false;
    for (const map of this.pendingByWorker) {
      if (map.size > 0) {
        anyPending = true;
        for (const [, entry] of map) entry.reject(new BotCancelledError());
        map.clear();
      }
    }
    if (anyPending) {
      for (const w of this.workers) w.terminate();
      this.workers = [];
      this.pendingByWorker = [];
    }
  }

  solveFantasyland(
    cards: Card[],
    gameMode: GameMode,
    flMode: FLMode,
    oppInFL: boolean,
    numOpponents = 1,
  ): Promise<FantasylandSolveResult> {
    return this.sendTo<FantasylandSolveResult>(0, {
      type: 'SOLVE_FANTASYLAND',
      cards,
      gameMode,
      flMode,
      oppInFL,
      numOpponents,
    });
  }

  async computeMove(
    obs: BotObservation,
    difficulty: SearchBudgetTier | Difficulty | string,
    seed: number,
  ): Promise<BotDecision> {
    const myEpoch = this.cancelEpoch;
    const tier: SearchBudgetTier =
      difficulty === 'deep' ? 'deep' : normalizeDifficulty(difficulty);

    if (obs.myInFL) {
      const oppInFL = obs.opponents.some((o) => o.inFL);
      const res = await this.solveFantasyland(
        obs.dealtCards,
        obs.gameMode,
        obs.flMode,
        oppInFL,
        obs.numPlayers - 1,
      );
      if (this.cancelEpoch !== myEpoch) throw new BotCancelledError();
      return {
        move: null,
        fantasylandMove: res.move,
        ev: res.objectiveValue,
        foulRate: res.evalResult.fouled ? 1 : 0,
        flRate: res.evalResult.staysFL ? 1 : 0,
        avgRoyalties: res.evalResult.totalRoyalty,
        candidates: [],
        rolloutsRun: res.nodesVisited,
        elapsedMs: res.elapsedMs,
        usedNeuralNet: false,
      };
    }

    const cfg = TIER_CONFIG[tier];
    const modelUrls = cfg.useNN ? resolveModelUrls() : undefined;
    const maxStreets = maxStreetsFor(obs.gameMode);
    const allOppsComplete = obs.opponents.every(
      (o) => !o.inFL && boardCardCount(o.board) === 13,
    );

    // Single-worker execution for Fast tier or Exact Street 5 IP
    if (!cfg.useSearch || (obs.street === maxStreets && allOppsComplete)) {
      const shard = await this.sendTo<PuctShardResult>(0, {
        type: 'RUN_PUCT_SHARD',
        obs,
        tier,
        seed,
        modelUrls,
      });
      if (this.cancelEpoch !== myEpoch) throw new BotCancelledError();
      this.lastUsedNN = shard.usedNeuralNet;
      return mergePuctShards([shard]);
    }

    const t0 = performance.now();
    const poolSize = this.getPoolSize();

    // Stage 0: Evaluate root candidate moves ONCE across workers (avoids 4x redundant S1 NN work)
    const allMoves = generateRootMoves(obs);
    let ranked: PreRankedCandidate[];
    let usedNN = false;

    if (!cfg.useNN) {
      const scored = scoreRootMoveSlice(obs, allMoves, 0, allMoves.length, null);
      ranked = finalizeRankedCandidates(scored, obs, cfg.s1PoolSize, false);
    } else if (allMoves.length > 24) {
      const chunkSize = Math.ceil(allMoves.length / poolSize);
      const promises: Array<Promise<RootChunkResult>> = [];
      for (let wIdx = 0; wIdx < poolSize; wIdx++) {
        const startIdx = wIdx * chunkSize;
        const endIdx = Math.min(allMoves.length, startIdx + chunkSize);
        if (startIdx >= endIdx) break;
        promises.push(
          this.sendTo<RootChunkResult>(wIdx, {
            type: 'EVAL_ROOT_CHUNK',
            obs,
            moves: allMoves,
            startIdx,
            endIdx,
            useNN: true,
            modelUrls,
          }),
        );
      }
      const chunks = await Promise.all(promises);
      if (this.cancelEpoch !== myEpoch) throw new BotCancelledError();
      usedNN = chunks.some((c) => c.usedNeuralNet);
      const scored = chunks.flatMap((c) => c.scored);
      ranked = finalizeRankedCandidates(scored, obs, cfg.s1PoolSize, usedNN);
    } else {
      const chunk = await this.sendTo<RootChunkResult>(0, {
        type: 'EVAL_ROOT_CHUNK',
        obs,
        moves: allMoves,
        startIdx: 0,
        endIdx: allMoves.length,
        useNN: true,
        modelUrls,
      });
      if (this.cancelEpoch !== myEpoch) throw new BotCancelledError();
      usedNN = chunk.usedNeuralNet;
      ranked = finalizeRankedCandidates(chunk.scored, obs, cfg.s1PoolSize, usedNN);
    }

    if (ranked.length <= 1) {
      const only = ranked[0];
      this.lastUsedNN = usedNN;
      return {
        move: only.move,
        fantasylandMove: null,
        ev: only.evEst,
        foulRate: only.foulProb,
        flRate: only.flProb,
        avgRoyalties: 0,
        candidates: [
          {
            move: only.move,
            ev: only.evEst,
            foulRate: only.foulProb,
            flRate: only.flProb,
            avgRoyalties: 0,
            prior: only.prior,
            visits: 1,
          },
        ],
        rolloutsRun: 1,
        elapsedMs: performance.now() - t0,
        usedNeuralNet: usedNN,
      };
    }

    const isEndgame = obs.street >= maxStreets - 1;
    const useLeaf =
      cfg.searchKind === 'leaf1ply_sh' &&
      usedNN &&
      obs.gameMode.startsWith('pineapple') &&
      !isEndgame;

    const k1 = Math.min(ranked.length, cfg.k1);
    const k2 = Math.min(k1, cfg.k2);
    const r1Candidates = ranked.slice(0, k1);

    // If few candidates exist (e.g., Street 4-5), run one equalized CRN round across workers.
    if (k1 <= k2) {
      const totalBudget = isEndgame
        ? cfg.endgameSamples
        : useLeaf
          ? cfg.leafRound1Total + cfg.leafRound2Total
          : cfg.round1Total + cfg.round2Total;
      const perWorker = Math.max(2, Math.ceil(totalBudget / (k1 * poolSize)));
      const remBudget = Math.max(200, cfg.timeBudgetMs - (performance.now() - t0));

      const shards = await Promise.all(
        Array.from({ length: poolSize }, (_, wIdx) =>
          this.sendTo<PuctShardResult>(wIdx, {
            type: 'RUN_EVAL_ROUND',
            obs,
            tier,
            candidates: r1Candidates,
            samplesPerCand: perWorker,
            budgetMs: remBudget,
            useLeaf1Ply: useLeaf,
            seed: (seed + wIdx * 7919) >>> 0,
            modelUrls,
          }),
        ),
      );
      if (this.cancelEpoch !== myEpoch) throw new BotCancelledError();
      const merged = mergePuctShards(shards);
      merged.elapsedMs = performance.now() - t0;
      merged.usedNeuralNet = usedNN;
      this.lastUsedNN = usedNN;
      return merged;
    }

    // Stage 1: Round 1 evaluation across all k1 contenders with equalized CRN samples.
    const r1Total = isEndgame
      ? Math.floor(cfg.endgameSamples * 0.4)
      : useLeaf
        ? cfg.leafRound1Total
        : cfg.round1Total;
    const r1PerWorker = Math.max(1, Math.ceil(r1Total / (k1 * poolSize)));
    const r1Budget = Math.floor(cfg.timeBudgetMs * 0.45);

    const r1Shards = await Promise.all(
      Array.from({ length: poolSize }, (_, wIdx) =>
        this.sendTo<PuctShardResult>(wIdx, {
          type: 'RUN_EVAL_ROUND',
          obs,
          tier,
          candidates: r1Candidates,
          samplesPerCand: r1PerWorker,
          budgetMs: r1Budget,
          useLeaf1Ply: useLeaf,
          seed: (seed + wIdx * 7919) >>> 0,
          modelUrls,
        }),
      ),
    );
    if (this.cancelEpoch !== myEpoch) throw new BotCancelledError();

    const r1Visits = new Map<string, number>();
    const r1EvSums = new Map<string, number>();
    for (const s of r1Shards) {
      for (const c of s.candidates) {
        r1Visits.set(c.moveKey, (r1Visits.get(c.moveKey) ?? 0) + c.visits);
        r1EvSums.set(c.moveKey, (r1EvSums.get(c.moveKey) ?? 0) + c.sumEv);
      }
    }

    const armsForCut = r1Candidates.map((cand) => ({
      candidate: cand,
      visits: r1Visits.get(cand.moveKey) ?? 0,
      sumEv: r1EvSums.get(cand.moveKey) ?? 0,
    }));
    const finalists = selectRound1Finalists(
      armsForCut,
      k2,
      obs.street,
      isEndgame,
      usedNN,
      useLeaf,
    );

    // Stage 2: Deep synchronized CRN evaluation across the k2 surviving finalists.
    const r2Total = isEndgame
      ? Math.max(1, cfg.endgameSamples - r1Total)
      : useLeaf
        ? cfg.leafRound2Total
        : cfg.round2Total;
    const r2PerWorker = Math.max(2, Math.ceil(r2Total / (finalists.length * poolSize)));
    const remBudget = Math.max(200, cfg.timeBudgetMs - (performance.now() - t0));

    const r2Shards = await Promise.all(
      Array.from({ length: poolSize }, (_, wIdx) =>
        this.sendTo<PuctShardResult>(wIdx, {
          type: 'RUN_EVAL_ROUND',
          obs,
          tier,
          candidates: finalists,
          samplesPerCand: r2PerWorker,
          budgetMs: remBudget,
          useLeaf1Ply: useLeaf,
          seed: ((seed ^ 0x517cc1b7) + wIdx * 104729) >>> 0,
          modelUrls,
        }),
      ),
    );
    if (this.cancelEpoch !== myEpoch) throw new BotCancelledError();

    const merged = mergePuctShards([...r1Shards, ...r2Shards]);
    merged.elapsedMs = performance.now() - t0;
    merged.usedNeuralNet = usedNN;
    this.lastUsedNN = usedNN;
    return merged;
  }

  analyzePosition(
    obs: BotObservation,
    tier: SearchBudgetTier | string = 'alphaofc',
    seed = 4242,
  ): Promise<BotDecision> {
    return this.computeMove(obs, tier, seed);
  }

  async reviewHand(
    snapshots: readonly StreetSnapshot[],
    humanSeat = 0,
    tier: SearchBudgetTier = 'alphaofc',
    onProgress?: (done: number, total: number) => void,
  ): Promise<HandReviewReport> {
    const humanSnaps = snapshots.filter(
      (s) => s.player === humanSeat && !s.isFantasyland && s.move !== null,
    );
    const entries: StreetReviewEntry[] = [];
    let totalEvLoss = 0;

    for (let i = 0; i < humanSnaps.length; i++) {
      const snap = humanSnaps[i];
      onProgress?.(i, humanSnaps.length);
      const dec = await this.computeMove(
        snap.observation,
        tier,
        9001 + i * 131,
      );
      const playedKey = serializeMoveKey(snap.move!);
      const bestCand = dec.candidates[0];
      const playedCand = dec.candidates.find(
        (c) => serializeMoveKey(c.move) === playedKey,
      );
      const bestEV = bestCand ? bestCand.ev : dec.ev;
      const playedEV = playedCand ? playedCand.ev : bestEV - 1.5;
      const evLoss = Math.max(0, bestEV - playedEV);
      totalEvLoss += evLoss;

      entries.push({
        snapshot: snap,
        playedEV,
        bestEV,
        evLoss,
        grade: classifyEvLoss(evLoss),
        topCandidates: dec.candidates.slice(0, 3),
        playedSummary: '',
        bestSummary: '',
      });
    }
    onProgress?.(humanSnaps.length, humanSnaps.length);

    // Chess.com-style exponential accuracy from average EV loss per street.
    const avgLoss = humanSnaps.length > 0 ? totalEvLoss / humanSnaps.length : 0;
    const accuracyPct = Math.round(
      Math.max(0, Math.min(100, 100 * Math.exp(-0.22 * avgLoss))),
    );

    return {
      accuracyPct,
      totalEvLoss,
      entries,
    };
  }
}

export const workerPool = new ParallelBotWorkerPool();
