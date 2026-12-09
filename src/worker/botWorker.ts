import type { Card } from '../engine/cards';
import { solveFantasyland, type FantasylandSolveResult } from '../engine/fantasyland';
import { loadModelFromBuffer, type AlphaOFCModel } from '../engine/nn';
import {
  runEvalRoundShard,
  runPuctShard,
  scoreRootMoveSlice,
  TIER_CONFIG,
  type PreRankedCandidate,
  type PuctShardResult,
  type ScoredRootEntry,
  type SearchBudgetTier,
} from '../engine/puct';
import type { BotObservation, FLMode, GameMode, Move } from '../engine/types';

export interface ModelUrls {
  p2: string;
  p3: string;
}

export interface RootChunkResult {
  scored: ScoredRootEntry[];
  usedNeuralNet: boolean;
}

export type WorkerRequest =
  | {
      id: number;
      type: 'RUN_PUCT_SHARD';
      obs: BotObservation;
      tier: SearchBudgetTier;
      sims?: number;
      budgetMs?: number;
      seed: number;
      modelUrls?: ModelUrls;
    }
  | {
      id: number;
      type: 'EVAL_ROOT_CHUNK';
      obs: BotObservation;
      moves: Move[];
      startIdx: number;
      endIdx: number;
      useNN: boolean;
      modelUrls?: ModelUrls;
    }
  | {
      id: number;
      type: 'RUN_EVAL_ROUND';
      obs: BotObservation;
      tier: SearchBudgetTier;
      candidates: PreRankedCandidate[];
      samplesPerCand: number;
      budgetMs: number;
      useLeaf1Ply: boolean;
      seed: number;
      modelUrls?: ModelUrls;
    }
  | {
      id: number;
      type: 'SOLVE_FANTASYLAND';
      cards: Card[];
      gameMode: GameMode;
      flMode: FLMode;
      oppInFL: boolean;
      numOpponents: number;
    };

export type WorkerResponse =
  | {
      id: number;
      ok: true;
      type: 'RUN_PUCT_SHARD';
      result: PuctShardResult;
    }
  | {
      id: number;
      ok: true;
      type: 'EVAL_ROOT_CHUNK';
      result: RootChunkResult;
    }
  | {
      id: number;
      ok: true;
      type: 'RUN_EVAL_ROUND';
      result: PuctShardResult;
    }
  | {
      id: number;
      ok: true;
      type: 'SOLVE_FANTASYLAND';
      result: FantasylandSolveResult;
    }
  | {
      id: number;
      ok: false;
      error: string;
    };

const modelCache = new Map<string, Promise<AlphaOFCModel | null>>();

async function getOrLoadModel(url: string | undefined): Promise<AlphaOFCModel | null> {
  if (!url) return null;
  let promise = modelCache.get(url);
  if (!promise) {
    promise = fetch(url)
      .then((res) => {
        if (!res.ok) return null;
        return res.arrayBuffer();
      })
      .then((buf) => (buf ? loadModelFromBuffer(buf) : null))
      .catch(() => null);
    modelCache.set(url, promise);
  }
  return promise;
}

const ctx = self as unknown as DedicatedWorkerGlobalScope;

ctx.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  try {
    if (req.type === 'RUN_PUCT_SHARD') {
      const cfg = TIER_CONFIG[req.tier];
      const url = cfg.useNN
        ? req.obs.numPlayers === 3
          ? req.modelUrls?.p3
          : req.modelUrls?.p2
        : undefined;
      const model = await getOrLoadModel(url);
      const result = runPuctShard(
        req.obs,
        req.tier,
        model,
        req.seed,
        req.sims,
        req.budgetMs,
      );
      const msg: WorkerResponse = {
        id: req.id,
        ok: true,
        type: 'RUN_PUCT_SHARD',
        result,
      };
      ctx.postMessage(msg);
    } else if (req.type === 'EVAL_ROOT_CHUNK') {
      const url = req.useNN
        ? req.obs.numPlayers === 3
          ? req.modelUrls?.p3
          : req.modelUrls?.p2
        : undefined;
      const model = await getOrLoadModel(url);
      const scored = scoreRootMoveSlice(
        req.obs,
        req.moves,
        req.startIdx,
        req.endIdx,
        model,
      );
      const msg: WorkerResponse = {
        id: req.id,
        ok: true,
        type: 'EVAL_ROOT_CHUNK',
        result: { scored, usedNeuralNet: Boolean(model) },
      };
      ctx.postMessage(msg);
    } else if (req.type === 'RUN_EVAL_ROUND') {
      const cfg = TIER_CONFIG[req.tier];
      const url = cfg.useNN
        ? req.obs.numPlayers === 3
          ? req.modelUrls?.p3
          : req.modelUrls?.p2
        : undefined;
      const model = await getOrLoadModel(url);
      const result = runEvalRoundShard(
        req.obs,
        req.tier,
        model,
        req.seed,
        req.candidates,
        req.samplesPerCand,
        req.budgetMs,
        req.useLeaf1Ply,
      );
      const msg: WorkerResponse = {
        id: req.id,
        ok: true,
        type: 'RUN_EVAL_ROUND',
        result,
      };
      ctx.postMessage(msg);
    } else if (req.type === 'SOLVE_FANTASYLAND') {
      const result = solveFantasyland(req.cards, {
        gameMode: req.gameMode,
        flMode: req.flMode,
        oppInFL: req.oppInFL,
        numOpponents: req.numOpponents,
      });
      const msg: WorkerResponse = {
        id: req.id,
        ok: true,
        type: 'SOLVE_FANTASYLAND',
        result,
      };
      ctx.postMessage(msg);
    }
  } catch (err) {
    const msg: WorkerResponse = {
      id: req.id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    };
    ctx.postMessage(msg);
  }
};
