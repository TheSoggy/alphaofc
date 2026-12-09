import type { Card, Rng } from './cards';
import { createRng, shuffleInPlace } from './cards';
import {
  CAT_ONE_PAIR,
  CAT_TRIPS,
  botRoyalty,
  eval3,
  eval5,
  evaluateBoard,
  midRoyalty,
  qualifiesFantasylandTop,
  scoreCategory,
  scoreMultiShowdown,
  scoreV0,
  topRoyalty,
} from './evaluator';
import { getStayFLEV, solveFantasyland } from './fantasyland';
import {
  buildObsFeatureCache,
  encodeAfterstateCached,
  FEATURE_DIM,
} from './features';
import { boardCardCount, cloneBoard, maxStreetsFor, streetDealCount, streetPlaceCount } from './game';
import {
  applyMoveToBoardMut,
  evaluatePartialBoard,
  fastSelectMove,
  generateLegalMoves,
  generateStreet1Moves,
  undoMoveFromBoardMut,
  updateLiveDeckFromLists,
} from './heuristic';
import type { LiveDeckState } from './heuristic';
import type { AlphaOFCModel, NNScratch } from './nn';
import { createNNScratch, evaluateAfterstateNN } from './nn';
import type {
  Board,
  BoardEval,
  BotDecision,
  BotObservation,
  CandidateAnalysis,
  Difficulty,
  FLMode,
  GameMode,
  Move,
  OpponentObservation,
  PlayerId,
} from './types';

export type SearchBudgetTier = Difficulty | 'deep';
export type SearchKind = 'none' | 'rollout_sh' | 'leaf1ply_sh';

export interface TierConfig {
  useNN: boolean;
  searchKind: SearchKind;
  s1PoolSize: number;
  k1: number;
  k2: number;
  totalSims: number;
  round1Total: number;
  round2Total: number;
  leafCap: number;
  leafRound1Total: number;
  leafRound2Total: number;
  endgameSamples: number;
  flSamples: number;
  timeBudgetMs: number;
  useSearch: boolean;
}

export const TIER_CONFIG: Record<SearchBudgetTier, TierConfig> = {
  fast: {
    useNN: false,
    searchKind: 'none',
    s1PoolSize: 12,
    k1: 12,
    k2: 4,
    totalSims: 1,
    round1Total: 0,
    round2Total: 0,
    leafCap: 0,
    leafRound1Total: 0,
    leafRound2Total: 0,
    endgameSamples: 32,
    flSamples: 14,
    timeBudgetMs: 120,
    useSearch: false,
  },
  club: {
    useNN: false,
    searchKind: 'rollout_sh',
    s1PoolSize: 20,
    k1: 8,
    k2: 4,
    totalSims: 224,
    round1Total: 112,
    round2Total: 112,
    leafCap: 0,
    leafRound1Total: 0,
    leafRound2Total: 0,
    endgameSamples: 240,
    flSamples: 20,
    timeBudgetMs: 700,
    useSearch: true,
  },
  shark: {
    useNN: true,
    searchKind: 'rollout_sh',
    s1PoolSize: 24,
    k1: 8,
    k2: 4,
    totalSims: 480,
    round1Total: 160,
    round2Total: 320,
    leafCap: 0,
    leafRound1Total: 0,
    leafRound2Total: 0,
    endgameSamples: 480,
    flSamples: 32,
    timeBudgetMs: 1500,
    useSearch: true,
  },
  alphaofc: {
    useNN: true,
    searchKind: 'leaf1ply_sh',
    s1PoolSize: 28,
    k1: 8,
    k2: 4,
    totalSims: 192,
    round1Total: 160,
    round2Total: 400,
    leafCap: 6,
    leafRound1Total: 64,
    leafRound2Total: 128,
    endgameSamples: 1000,
    flSamples: 48,
    timeBudgetMs: 3200,
    useSearch: true,
  },
  deep: {
    useNN: true,
    searchKind: 'leaf1ply_sh',
    s1PoolSize: 28,
    k1: 12,
    k2: 4,
    totalSims: 528,
    round1Total: 288,
    round2Total: 800,
    leafCap: 10,
    leafRound1Total: 144,
    leafRound2Total: 384,
    endgameSamples: 3000,
    flSamples: 72,
    timeBudgetMs: 8000,
    useSearch: true,
  },
};

export interface ScoredRootEntry {
  move: Move;
  priorScore: number;
  evEst: number;
  foulProb: number;
  flProb: number;
  topLen: number;
  botSuited2: boolean;
}

export interface PreRankedCandidate {
  moveKey: string;
  move: Move;
  priorScore: number;
  prior: number;
  priorDelta: number;
  evEst: number;
  foulProb: number;
  flProb: number;
}

export interface PuctCandidateStats {
  moveKey: string;
  move: Move;
  prior: number;
  visits: number;
  sumEv: number;
  sumFoul: number;
  sumFl: number;
  sumRoy: number;
}

export interface PuctShardResult {
  candidates: PuctCandidateStats[];
  totalSims: number;
  elapsedMs: number;
  usedNeuralNet: boolean;
}

export function serializeMoveKey(move: Move): string {
  const parts = move.placements
    .slice()
    .sort((a, b) => a.row - b.row || a.card - b.card)
    .map((p) => `${p.row}:${p.card}`);
  return `${parts.join(',')}|${move.discard ?? -1}`;
}

function getFLBonusForPlayer(
  ev: BoardEval,
  wasInFL: boolean,
  gameMode: GameMode,
  flMode: FLMode,
  numOpponents: number,
): number {
  if (ev.fouled) return 0;
  if (wasInFL) {
    return ev.staysFL ? getStayFLEV(gameMode) * numOpponents : 0;
  }
  if (!qualifiesFantasylandTop(ev.topScore)) return 0;
  let base = 9.5;
  if (!gameMode.startsWith('pineapple')) base = 8.5;
  else if (flMode === 'progressive') {
    const cat = scoreCategory(ev.topScore);
    if (cat === CAT_TRIPS) base = 26.0;
    else {
      const v0 = scoreV0(ev.topScore);
      base = v0 === 14 ? 21.0 : v0 === 13 ? 14.0 : 9.5;
    }
  }
  return base * numOpponents;
}

function scoreMultiTerminalOutcome(
  evals: readonly BoardEval[],
  wasInFL: readonly boolean[],
  myIdx: number,
  gameMode: GameMode,
  flMode: FLMode,
): number {
  const n = evals.length;
  const numOpps = n - 1;
  const msd = scoreMultiShowdown(evals);
  let total = msd.totals[myIdx];
  const myFL = getFLBonusForPlayer(
    evals[myIdx],
    wasInFL[myIdx],
    gameMode,
    flMode,
    numOpps,
  );
  total += myFL;
  for (let i = 0; i < n; i++) {
    if (i === myIdx) continue;
    total -= getFLBonusForPlayer(evals[i], wasInFL[i], gameMode, flMode, 1);
  }
  return total;
}

export function collectUnseenCardsFromObs(obs: BotObservation): Card[] {
  const seen = new Uint8Array(54);
  for (const c of obs.myBoard.top) seen[c] = 1;
  for (const c of obs.myBoard.mid) seen[c] = 1;
  for (const c of obs.myBoard.bot) seen[c] = 1;
  for (const c of obs.myDiscards) seen[c] = 1;
  for (const c of obs.dealtCards) seen[c] = 1;

  for (const opp of obs.opponents) {
    if (!opp.inFL) {
      for (const c of opp.board.top) seen[c] = 1;
      for (const c of opp.board.mid) seen[c] = 1;
      for (const c of opp.board.bot) seen[c] = 1;
    }
  }

  const unseen: Card[] = [];
  for (let c = 0; c < (obs.gameMode.endsWith('-jokers') ? 54 : 52); c++) {
    if (seen[c] === 0) unseen.push(c);
  }
  return unseen;
}

function consumeCardsFromLive(live: LiveDeckState, cards: readonly Card[]): void {
  for (let i = 0; i < cards.length; i++) {
    const c = cards[i];
    if (c >= 52) { live.unseenCount--; continue; }
    live.ranks[c >> 2]--;
    live.suits[c & 3]--;
    live.suitMasks[c & 3] &= ~(1 << (c >> 2));
    live.unseenCount--;
  }
}

function cloneLive(src: LiveDeckState): LiveDeckState {
  return {
    ranks: src.ranks.slice(),
    suits: src.suits.slice(),
    suitMasks: src.suitMasks.slice(),
    unseenCount: src.unseenCount,
  };
}

function bestFinalResponseAgainstCompleted(
  board: Board,
  dealt: readonly Card[],
  placeCount: number,
  seatIdx: number,
  completedEvals: BoardEval[],
  wasInFL: readonly boolean[],
  gameMode: GameMode,
  flMode: FLMode,
): { move: Move; evalResult: BoardEval; seatPayoff: number } {
  const moves = generateLegalMoves(board, dealt, placeCount);
  let bestMove = moves[0];
  let bestEval = completedEvals[seatIdx];
  let bestPayoff = -1e9;

  for (let i = 0; i < moves.length; i++) {
    const m = moves[i];
    applyMoveToBoardMut(board, m);
    const ev = evaluateBoard(board.top, board.mid, board.bot, gameMode, flMode);
    undoMoveFromBoardMut(board, m);

    completedEvals[seatIdx] = ev;
    const payoff = scoreMultiTerminalOutcome(
      completedEvals,
      wasInFL,
      seatIdx,
      gameMode,
      flMode,
    );
    if (payoff > bestPayoff) {
      bestPayoff = payoff;
      bestMove = m;
      bestEval = ev;
    }
  }
  completedEvals[seatIdx] = bestEval;
  return { move: bestMove, evalResult: bestEval, seatPayoff: bestPayoff };
}

function computeBaseLiveFromObs(obs: BotObservation): LiveDeckState {
  const baseLive = updateLiveDeckFromLists(
    obs.myBoard,
    obs.myDiscards,
    obs.dealtCards,
    obs.oppBoard,
    undefined,
    obs.gameMode.endsWith('-jokers'),
  );
  if (obs.opponents.length > 1) {
    const opp2 = obs.opponents[1];
    if (!opp2.inFL) {
      consumeCardsFromLive(baseLive, [
        ...opp2.board.top,
        ...opp2.board.mid,
        ...opp2.board.bot,
      ]);
    }
  }
  return baseLive;
}

export function generateRootMoves(obs: BotObservation): Move[] {
  const placeCount = streetPlaceCount(obs.gameMode, obs.street);
  return obs.street === 1
    ? generateStreet1Moves(obs.dealtCards)
    : generateLegalMoves(obs.myBoard, obs.dealtCards, placeCount);
}

/**
 * Evaluate a slice [startIdx, endIdx) of root candidate moves with optional NN or heuristic.
 * Designed so parallel workers can shard S1 root inference with zero duplicate work.
 */
export function scoreRootMoveSlice(
  obs: BotObservation,
  moves: readonly Move[],
  startIdx: number,
  endIdx: number,
  model: AlphaOFCModel | null,
): ScoredRootEntry[] {
  const lo = Math.max(0, startIdx);
  const hi = Math.min(moves.length, endIdx);
  if (lo >= hi) return [];

  const board = cloneBoard(obs.myBoard);
  const maxStreets = maxStreetsFor(obs.gameMode);
  const streetsLeft = Math.max(0, maxStreets - obs.street);
  const out = new Array<ScoredRootEntry>(hi - lo);

  if (model) {
    const obsCache = buildObsFeatureCache(obs);
    const feat = new Float32Array(FEATURE_DIM);
    const scratch = createNNScratch(model.hiddenDim);

    for (let i = lo; i < hi; i++) {
      const m = moves[i];
      applyMoveToBoardMut(board, m);
      encodeAfterstateCached(obsCache, board, feat);
      const nnOut = evaluateAfterstateNN(model, feat, scratch);
      const hardFoul = feat[287] > 0.5;
      const nnEv = hardFoul ? Math.min(nnOut.ev, -18.0) : nnOut.ev;
      const priorScore =
        nnOut.policyLogit + nnEv * 0.22 - (hardFoul ? 30.0 : 0.0);

      let botSuited2 = false;
      if (board.bot.length >= 2) {
        const sc = [0, 0, 0, 0];
        for (const c of board.bot) {
          if (++sc[c & 3] >= 2) botSuited2 = true;
        }
      }
      const topLen = board.top.length;
      undoMoveFromBoardMut(board, m);

      out[i - lo] = {
        move: m,
        priorScore,
        evEst: nnEv,
        foulProb: nnOut.foulProb,
        flProb: nnOut.flProb,
        topLen,
        botSuited2,
      };
    }
    return out;
  }

  const live = computeBaseLiveFromObs(obs);
  for (let i = lo; i < hi; i++) {
    const m = moves[i];
    applyMoveToBoardMut(board, m);
    const val = evaluatePartialBoard(
      board,
      live,
      streetsLeft,
      obs.gameMode,
      obs.flMode,
      obs.oppBoard,
      obs.oppInFL,
    );
    let botSuited2 = false;
    if (board.bot.length >= 2) {
      const sc = [0, 0, 0, 0];
      for (const c of board.bot) {
        if (++sc[c & 3] >= 2) botSuited2 = true;
      }
    }
    const topLen = board.top.length;
    undoMoveFromBoardMut(board, m);
    out[i - lo] = {
      move: m,
      priorScore: val,
      evEst: val,
      foulProb: val <= -100 ? 1 : 0.12,
      flProb: 0.12,
      topLen,
      botSuited2,
    };
  }
  return out;
}

/** Sort root scores, inject S1 structural diversity up to 32 candidates, and compute priors. */
export function finalizeRankedCandidates(
  scoredInput: readonly ScoredRootEntry[],
  obs: BotObservation,
  poolSize: number,
  usedNN: boolean,
): PreRankedCandidate[] {
  const scored = scoredInput.slice().sort((a, b) => b.priorScore - a.priorScore);
  const baseCap = Math.min(poolSize, 28);
  let selected: ScoredRootEntry[];

  if (obs.street > 1 || scored.length <= baseCap) {
    selected = scored;
  } else {
    const picked = new Set<Move>();
    selected = [];
    const maxOut = Math.min(32, baseCap + 4);
    for (let i = 0; i < baseCap; i++) {
      picked.add(scored[i].move);
      selected.push(scored[i]);
    }
    for (let tLen = 0; tLen <= 3 && selected.length < maxOut; tLen++) {
      const found = scored.find((s) => s.topLen === tLen && !picked.has(s.move));
      if (found) {
        picked.add(found.move);
        selected.push(found);
      }
    }
    const suited = scored.find((s) => s.botSuited2 && !picked.has(s.move));
    if (suited && selected.length < maxOut) {
      picked.add(suited.move);
      selected.push(suited);
    }
  }

  let maxLogit = -1e9;
  for (const r of selected) {
    if (r.priorScore > maxLogit) maxLogit = r.priorScore;
  }
  const temp = usedNN ? 1.15 : 2.2;
  let expSum = 0;
  const priors = new Float64Array(selected.length);
  for (let i = 0; i < selected.length; i++) {
    const e = Math.exp(Math.max(-20, (selected[i].priorScore - maxLogit) / temp));
    priors[i] = e;
    expSum += e;
  }
  if (expSum <= 0) expSum = 1;

  return selected.map((r, idx) => ({
    moveKey: serializeMoveKey(r.move),
    move: r.move,
    priorScore: r.priorScore,
    prior: priors[idx] / expSum,
    priorDelta: r.priorScore - maxLogit,
    evEst: r.evEst,
    foulProb: r.foulProb,
    flProb: r.flProb,
  }));
}

/**
 * Shared Round-1 -> Round-2 Sequential Halving cut selector.
 * Used identically by single-thread runPuctShard and parallel workerPool.
 */
export function selectRound1Finalists(
  arms: ReadonlyArray<{ candidate: PreRankedCandidate; visits: number; sumEv: number }>,
  k2: number,
  street: number,
  isEndgame: boolean,
  usedNN: boolean,
  isLeaf1Ply: boolean,
): PreRankedCandidate[] {
  const ranked = arms
    .map((a) => {
      const v = Math.max(1, a.visits);
      const meanEv = a.visits > 0 ? a.sumEv / a.visits : a.candidate.evEst;
      const priorTie =
        usedNN && !isEndgame && street <= 2
          ? (isLeaf1Ply ? 0.25 : 0.40) / Math.sqrt(v)
          : 0;
      return {
        candidate: a.candidate,
        score: meanEv + priorTie * a.candidate.priorDelta,
      };
    })
    .sort((a, b) => b.score - a.score);

  return ranked.slice(0, k2).map((r) => r.candidate);
}

/**
 * Simulate one determinized rollout from after candidate move on `obs.street`
 * through completion of all 2 or 3 players, with exact final-street play.
 */
function simulateMultiRollout(
  obs: BotObservation,
  candidateMove: Move,
  sampledDeck: readonly Card[],
  baseLive: LiveDeckState,
  preSolvedOppFL: ReadonlyArray<BoardEval | null>,
): { payoff: number; foulProb: number; flProb: number; royalties: number } {
  const n = obs.numPlayers;
  const myIdx = obs.playerIndex;
  const maxStreets = maxStreetsFor(obs.gameMode);

  const boards: Board[] = new Array(n);
  const streets = new Int32Array(n);
  const inFL: boolean[] = new Array(n).fill(false);
  const completedEvals: Array<BoardEval | null> = new Array(n).fill(null);

  boards[myIdx] = cloneBoard(obs.myBoard);
  applyMoveToBoardMut(boards[myIdx], candidateMove);
  streets[myIdx] = obs.street;

  for (let o = 0; o < obs.opponents.length; o++) {
    const opp = obs.opponents[o];
    const seat = opp.playerIndex;
    inFL[seat] = opp.inFL;
    if (opp.inFL) {
      completedEvals[seat] = preSolvedOppFL[o];
      boards[seat] = cloneBoard(opp.board); // unused
      streets[seat] = maxStreets;
    } else {
      boards[seat] = cloneBoard(opp.board);
      streets[seat] = opp.street;
    }
  }

  const live = cloneLive(baseLive);
  let deckPos = 0;
  let lastActor = myIdx;

  // Step clockwise from `lastActor` until all seats hold 13 cards (or FL locked).
  while (true) {
    let nextSeat: PlayerId | null = null;
    for (let offset = 1; offset <= n; offset++) {
      const cand = ((lastActor + offset) % n) as PlayerId;
      if (!inFL[cand] && boardCardCount(boards[cand]) < 13) {
        nextSeat = cand;
        break;
      }
    }
    if (nextSeat === null) break;

    const st = streets[nextSeat] + 1;
    streets[nextSeat] = st;
    const dealN = streetDealCount(obs.gameMode, st);
    const placeN = streetPlaceCount(obs.gameMode, st);
    const dealt = sampledDeck.slice(deckPos, deckPos + dealN);
    deckPos += dealN;
    consumeCardsFromLive(live, dealt);

    // Check if ALL other seats are already complete (13 cards or FL locked).
    let othersAllDone = true;
    for (let s = 0; s < n; s++) {
      if (s === nextSeat) continue;
      if (!inFL[s] && boardCardCount(boards[s]) < 13) {
        othersAllDone = false;
        break;
      }
    }

    if (st === maxStreets && othersAllDone) {
      // Exact final-street best response against completed boards!
      const evalArr = new Array<BoardEval>(n);
      for (let s = 0; s < n; s++) {
        if (s === nextSeat) continue;
        evalArr[s] =
          completedEvals[s] ??
          evaluateBoard(
            boards[s].top,
            boards[s].mid,
            boards[s].bot,
            obs.gameMode,
            obs.flMode,
          );
      }
      const best = bestFinalResponseAgainstCompleted(
        boards[nextSeat],
        dealt,
        placeN,
        nextSeat,
        evalArr,
        inFL,
        obs.gameMode,
        obs.flMode,
      );
      applyMoveToBoardMut(boards[nextSeat], best.move);
      completedEvals[nextSeat] = best.evalResult;
      break;
    }

    // Choose representative opponent board for heuristic visibility.
    const primaryOppSeat = ((nextSeat + 1) % n) as PlayerId;
    const oppVisBoard = inFL[primaryOppSeat] ? undefined : boards[primaryOppSeat];

    const move = fastSelectMove(
      boards[nextSeat],
      dealt,
      placeN,
      live,
      maxStreets - st,
      obs.gameMode,
      obs.flMode,
      oppVisBoard,
      inFL[primaryOppSeat],
    );
    applyMoveToBoardMut(boards[nextSeat], move);
    if (boardCardCount(boards[nextSeat]) === 13) {
      completedEvals[nextSeat] = evaluateBoard(
        boards[nextSeat].top,
        boards[nextSeat].mid,
        boards[nextSeat].bot,
        obs.gameMode,
        obs.flMode,
      );
    }
    lastActor = nextSeat;
  }

  const finalEvals = new Array<BoardEval>(n);
  for (let s = 0; s < n; s++) {
    finalEvals[s] =
      completedEvals[s] ??
      evaluateBoard(
        boards[s].top,
        boards[s].mid,
        boards[s].bot,
        obs.gameMode,
        obs.flMode,
      );
  }

  const payoff = scoreMultiTerminalOutcome(
    finalEvals,
    inFL,
    myIdx,
    obs.gameMode,
    obs.flMode,
  );
  const myEval = finalEvals[myIdx];
  return {
    payoff,
    foulProb: myEval.fouled ? 1 : 0,
    flProb: myEval.qualifiesFL ? 1 : 0,
    royalties: myEval.totalRoyalty,
  };
}

function estimateLeafRoyalties(board: Board, foulProb: number, flProb: number): number {
  let madeRoy = 0;
  if (board.top.length === 3) {
    madeRoy += topRoyalty(eval3(board.top[0], board.top[1], board.top[2]));
  }
  if (board.mid.length === 5) {
    madeRoy += midRoyalty(
      eval5(board.mid[0], board.mid[1], board.mid[2], board.mid[3], board.mid[4]),
    );
  }
  if (board.bot.length === 5) {
    madeRoy += botRoyalty(
      eval5(board.bot[0], board.bot[1], board.bot[2], board.bot[3], board.bot[4]),
    );
  }
  const remCards = 13 - boardCardCount(board);
  const expectedBonus = remCards > 0 ? flProb * 8.0 + 2.2 : 0;
  return Math.max(0, 1 - foulProb) * (madeRoy + expectedBonus);
}

/**
 * 1-ply neural lookahead evaluation (ported from `training/cpp/puct.hpp`):
 * advances opponents through their intermediate streets, deals hero's next 3-card
 * Pineapple draw, and evaluates the top `leafCap` next-street responses via NN.
 */
function evaluate1PlyLeaf(
  obs: BotObservation,
  candMove: Move,
  sampledDeck: readonly Card[],
  baseLive: LiveDeckState,
  preSolvedOppFL: ReadonlyArray<BoardEval | null>,
  model: AlphaOFCModel,
  leafCap: number,
  featScratch: Float32Array,
  nnScratch: NNScratch,
): { payoff: number; foulProb: number; flProb: number; royalties: number } {
  const maxStreets = maxStreetsFor(obs.gameMode);
  if (obs.street >= maxStreets - 1 || obs.gameMode !== 'pineapple') {
    return simulateMultiRollout(obs, candMove, sampledDeck, baseLive, preSolvedOppFL);
  }

  const n = obs.numPlayers;
  const myIdx = obs.playerIndex;
  const boards: Board[] = new Array(n);
  const streets = new Int32Array(n);
  const inFL: boolean[] = new Array(n).fill(false);
  const flCards = new Int32Array(n);

  boards[myIdx] = cloneBoard(obs.myBoard);
  applyMoveToBoardMut(boards[myIdx], candMove);
  streets[myIdx] = obs.street;

  const myDiscards =
    candMove.discard !== null ? [...obs.myDiscards, candMove.discard] : obs.myDiscards;

  for (let o = 0; o < obs.opponents.length; o++) {
    const opp = obs.opponents[o];
    const seat = opp.playerIndex;
    inFL[seat] = opp.inFL;
    flCards[seat] = opp.flCardCount;
    if (opp.inFL) {
      boards[seat] = cloneBoard(opp.board);
      streets[seat] = maxStreets;
    } else {
      boards[seat] = cloneBoard(opp.board);
      streets[seat] = opp.street;
    }
  }

  const live = cloneLive(baseLive);
  let deckPos = 0;
  let lastActor = myIdx;

  while (true) {
    let nextSeat: PlayerId | null = null;
    for (let offset = 1; offset <= n; offset++) {
      const cand = ((lastActor + offset) % n) as PlayerId;
      if (!inFL[cand] && boardCardCount(boards[cand]) < 13) {
        nextSeat = cand;
        break;
      }
    }
    if (nextSeat === null) {
      return simulateMultiRollout(obs, candMove, sampledDeck, baseLive, preSolvedOppFL);
    }

    const st = ++streets[nextSeat];
    const dealN = streetDealCount(obs.gameMode, st);
    const placeN = streetPlaceCount(obs.gameMode, st);
    if (deckPos + dealN > sampledDeck.length) {
      return simulateMultiRollout(obs, candMove, sampledDeck, baseLive, preSolvedOppFL);
    }
    const dealt = sampledDeck.slice(deckPos, deckPos + dealN);
    deckPos += dealN;
    consumeCardsFromLive(live, dealt);

    if (nextSeat === myIdx) {
      const nextOpps: OpponentObservation[] = new Array(obs.opponents.length);
      let isLast = true;
      for (let o = 0; o < obs.opponents.length; o++) {
        const origOpp = obs.opponents[o];
        const s = origOpp.playerIndex;
        const oppInFL = inFL[s];
        const oppSt = streets[s];
        if (!oppInFL && oppSt < st) isLast = false;
        nextOpps[o] = {
          playerIndex: s,
          board: oppInFL ? { top: [], mid: [], bot: [] } : boards[s],
          inFL: oppInFL,
          flCardCount: origOpp.flCardCount,
          street: oppSt,
        };
      }

      const stepObs: BotObservation = {
        numPlayers: obs.numPlayers,
        gameMode: obs.gameMode,
        flMode: obs.flMode,
        playerIndex: myIdx,
        myBoard: boards[myIdx],
        myDiscards,
        myInFL: false,
        opponents: nextOpps,
        oppBoard: nextOpps[0].board,
        oppInFL: nextOpps[0].inFL,
        oppFlCardCount: nextOpps[0].flCardCount,
        street: st,
        dealtCards: dealt,
        isLastToActOnStreet: isLast,
        button: obs.button,
      };

      const moves = generateLegalMoves(boards[myIdx], dealt, placeN);
      const leafCache = buildObsFeatureCache(stepObs);
      const b = boards[myIdx];

      let evalIndices: number[];
      if (leafCap <= 0 || moves.length <= leafCap) {
        evalIndices = moves.map((_, idx) => idx);
      } else {
        const sLeft = Math.max(0, maxStreets - st);
        const opp0 = nextOpps[0];
        const primaryVis = opp0.inFL ? undefined : opp0.board;
        const meta = new Array<{ idx: number; h: number; special: boolean }>(moves.length);
        for (let j = 0; j < moves.length; j++) {
          const mv = moves[j];
          const prevTopLen = b.top.length;
          const prevMidLen = b.mid.length;
          const prevBotLen = b.bot.length;
          applyMoveToBoardMut(b, mv);
          const h = evaluatePartialBoard(
            b,
            live,
            sLeft,
            obs.gameMode,
            obs.flMode,
            primaryVis,
            opp0.inFL,
          );

          let qqTop = false;
          if (b.top.length === 2 && prevTopLen < 2) {
            const r0 = b.top[0] >> 2;
            const r1 = b.top[1] >> 2;
            if (r0 === r1 && r0 >= 10) qqTop = true;
          } else if (b.top.length === 3 && prevTopLen < 3) {
            if (qualifiesFantasylandTop(eval3(b.top[0], b.top[1], b.top[2]))) {
              qqTop = true;
            }
          }
          let comp5 = false;
          if (b.mid.length === 5 && prevMidLen < 5) {
            if (
              scoreCategory(
                eval5(b.mid[0], b.mid[1], b.mid[2], b.mid[3], b.mid[4]),
              ) >= CAT_ONE_PAIR
            ) {
              comp5 = true;
            }
          }
          if (b.bot.length === 5 && prevBotLen < 5) {
            if (
              scoreCategory(
                eval5(b.bot[0], b.bot[1], b.bot[2], b.bot[3], b.bot[4]),
              ) >= CAT_ONE_PAIR
            ) {
              comp5 = true;
            }
          }
          undoMoveFromBoardMut(b, mv);
          meta[j] = { idx: j, h, special: qqTop || comp5 };
        }
        meta.sort((a, c) => c.h - a.h);

        const picked = new Uint8Array(moves.length);
        evalIndices = [];
        const baseKeep = Math.min(moves.length, Math.max(1, leafCap - 2));
        for (let i = 0; i < baseKeep; i++) {
          evalIndices.push(meta[i].idx);
          picked[meta[i].idx] = 1;
        }
        let extraSpecial = 0;
        for (let i = baseKeep; i < meta.length && evalIndices.length < leafCap && extraSpecial < 2; i++) {
          if (meta[i].special && !picked[meta[i].idx]) {
            evalIndices.push(meta[i].idx);
            picked[meta[i].idx] = 1;
            extraSpecial++;
          }
        }
        for (let i = baseKeep; i < meta.length && evalIndices.length < leafCap; i++) {
          if (!picked[meta[i].idx]) {
            evalIndices.push(meta[i].idx);
            picked[meta[i].idx] = 1;
          }
        }
      }

      const evalCnt = evalIndices.length;
      const logits = new Float64Array(evalCnt);
      const evs = new Float64Array(evalCnt);
      const fouls = new Float64Array(evalCnt);
      const fls = new Float64Array(evalCnt);
      let maxS = -1e9;

      for (let e = 0; e < evalCnt; e++) {
        const mv = moves[evalIndices[e]];
        applyMoveToBoardMut(b, mv);
        encodeAfterstateCached(leafCache, b, featScratch);
        undoMoveFromBoardMut(b, mv);

        const nnOut = evaluateAfterstateNN(model, featScratch, nnScratch);
        const hf = featScratch[287] > 0.5;
        const sc = nnOut.policyLogit - (hf ? 30.0 : 0.0);
        logits[e] = sc;
        evs[e] = hf ? Math.min(nnOut.ev, -18.0) : nnOut.ev;
        fouls[e] = hf ? 1.0 : nnOut.foulProb;
        fls[e] = hf ? 0.0 : nnOut.flProb;
        if (sc > maxS) maxS = sc;
      }

      let wSum = 0;
      const w = new Float64Array(evalCnt);
      for (let e = 0; e < evalCnt; e++) {
        const ej = Math.exp(Math.max(-25.0, (logits[e] - maxS) / 0.35));
        w[e] = ej;
        wSum += ej;
      }
      if (wSum <= 0) wSum = 1;

      let evSum = 0;
      let foulSum = 0;
      let flSum = 0;
      for (let e = 0; e < evalCnt; e++) {
        const pj = w[e] / wSum;
        evSum += pj * evs[e];
        foulSum += pj * fouls[e];
        flSum += pj * fls[e];
      }

      return {
        payoff: evSum,
        foulProb: foulSum,
        flProb: flSum,
        royalties: estimateLeafRoyalties(boards[myIdx], foulSum, flSum),
      };
    }

    const primaryOppSeat = ((nextSeat + 1) % n) as PlayerId;
    const oppVisBoard = inFL[primaryOppSeat] ? undefined : boards[primaryOppSeat];
    const move = fastSelectMove(
      boards[nextSeat],
      dealt,
      placeN,
      live,
      maxStreets - st,
      obs.gameMode,
      obs.flMode,
      oppVisBoard,
      inFL[primaryOppSeat],
    );
    applyMoveToBoardMut(boards[nextSeat], move);
    lastActor = nextSeat;
  }
}

interface FLEntry {
  oppEvals: Array<BoardEval | null>;
  remDeck: Card[];
  live: LiveDeckState;
}

function buildFlEnsemble(
  obs: BotObservation,
  unseen: readonly Card[],
  rng: Rng,
  flCount: number,
): FLEntry[] {
  const flEnsemble: FLEntry[] = [];
  const flPool = unseen.slice();
  for (let i = 0; i < flCount; i++) {
    shuffleInPlace(flPool, rng);
    let ptr = 0;
    const oppEvals: Array<BoardEval | null> = new Array(obs.opponents.length).fill(null);
    for (let o = 0; o < obs.opponents.length; o++) {
      const opp = obs.opponents[o];
      if (opp.inFL) {
        const cnt = Math.max(13, Math.min(17, opp.flCardCount || 14));
        const hand = flPool.slice(ptr, ptr + cnt);
        ptr += cnt;
        const res = solveFantasyland(hand, {
          gameMode: obs.gameMode,
          flMode: obs.flMode,
          oppInFL: false,
          numOpponents: obs.numPlayers - 1,
          timeBudgetMs: 80,
        });
        oppEvals[o] = res.evalResult;
      }
    }
    const remDeck = flPool.slice(ptr);
    const flLive: LiveDeckState = {
      ranks: new Int32Array(13),
      suits: new Int32Array(4),
      suitMasks: new Int32Array(4),
      unseenCount: remDeck.length,
    };
    for (let k = 0; k < remDeck.length; k++) {
      const c = remDeck[k];
      if (c >= 52) continue;
      flLive.ranks[c >> 2]++;
      flLive.suits[c & 3]++;
      flLive.suitMasks[c & 3] |= 1 << (c >> 2);
    }
    flEnsemble.push({ oppEvals, remDeck, live: flLive });
  }
  return flEnsemble;
}

/**
 * Evaluate a fixed list of candidates with equalized CRN rounds (`samplesPerCand` each).
 * Timeout checks occur strictly between full rounds so every candidate receives identical
 * Common Random Numbers sample counts (zero visit-skew distortion).
 */
export function runEvalRoundShard(
  obs: BotObservation,
  tier: SearchBudgetTier,
  model: AlphaOFCModel | null,
  seed: number,
  candidatesInput: readonly PreRankedCandidate[],
  samplesPerCand: number,
  budgetMs: number,
  useLeaf1Ply: boolean,
): PuctShardResult {
  const searchStart = performance.now();
  const cfg = TIER_CONFIG[tier];
  const effModel = cfg.useNN ? model : null;
  const maxStreets = maxStreetsFor(obs.gameMode);
  const streetsLeft = maxStreets - obs.street;
  const isEndgame = obs.street >= maxStreets - 1;
  const doLeaf =
    useLeaf1Ply &&
    effModel !== null &&
    obs.gameMode.startsWith('pineapple') &&
    !isEndgame;

  const stats: PuctCandidateStats[] = candidatesInput.map((c) => ({
    moveKey: c.moveKey,
    move: c.move,
    prior: c.prior,
    visits: 0,
    sumEv: 0,
    sumFoul: 0,
    sumFl: 0,
    sumRoy: 0,
  }));

  if (stats.length === 0 || samplesPerCand <= 0) {
    return {
      candidates: stats,
      totalSims: 0,
      elapsedMs: performance.now() - searchStart,
      usedNeuralNet: Boolean(effModel),
    };
  }

  const unseen = collectUnseenCardsFromObs(obs);
  const baseLive = computeBaseLiveFromObs(obs);
  const rng: Rng = createRng(
    seed ^ (obs.street * 0x9e3779b9) ^ ((obs.dealtCards[0] ?? 0) << 7),
  );

  const hasAnyOppFL = obs.opponents.some((o) => o.inFL);
  const flCount = hasAnyOppFL
    ? Math.min(cfg.flSamples, Math.max(8, samplesPerCand))
    : 0;
  const flEnsemble = hasAnyOppFL
    ? buildFlEnsemble(obs, unseen, rng, flCount)
    : [];

  const rounds = Math.max(1, samplesPerCand);
  const crnDecks: Card[][] = new Array(rounds);
  const crnFlIdx = new Int32Array(rounds);
  for (let v = 0; v < rounds; v++) {
    if (hasAnyOppFL && flEnsemble.length > 0) {
      const fIdx = v % flEnsemble.length;
      crnFlIdx[v] = fIdx;
      const d = flEnsemble[fIdx].remDeck.slice();
      shuffleInPlace(d, rng);
      crnDecks[v] = d;
    } else {
      const d = unseen.slice();
      shuffleInPlace(d, rng);
      crnDecks[v] = d;
    }
  }

  const emptyOppFL: Array<BoardEval | null> = new Array(obs.opponents.length).fill(null);
  const featScratch = doLeaf ? new Float32Array(FEATURE_DIM) : null;
  const nnScratch = doLeaf && effModel ? createNNScratch(effModel.hiddenDim) : null;

  const blendValue = (payoff: number, nnEv: number): number => {
    if (!effModel) return payoff;
    if (doLeaf) {
      return obs.street === 1 ? 0.85 * payoff + 0.15 * nnEv : payoff;
    }
    if (streetsLeft >= 4) return 0.52 * payoff + 0.48 * nnEv;
    if (streetsLeft === 3) return 0.62 * payoff + 0.38 * nnEv;
    if (streetsLeft === 2) return 0.78 * payoff + 0.22 * nnEv;
    return payoff;
  };

  let totalSims = 0;
  for (let r = 0; r < rounds; r++) {
    if (r > 0 && performance.now() - searchStart > budgetMs) {
      break;
    }

    const sampledDeck = crnDecks[r];
    let sampleLive = baseLive;
    let oppFLEvals = emptyOppFL;
    if (hasAnyOppFL && flEnsemble.length > 0) {
      const entry = flEnsemble[crnFlIdx[r]];
      sampleLive = entry.live;
      oppFLEvals = entry.oppEvals;
    }

    for (let i = 0; i < stats.length; i++) {
      const cand = candidatesInput[i];
      const res =
        doLeaf && effModel && featScratch && nnScratch
          ? evaluate1PlyLeaf(
              obs,
              cand.move,
              sampledDeck,
              sampleLive,
              oppFLEvals,
              effModel,
              cfg.leafCap > 0 ? cfg.leafCap : 6,
              featScratch,
              nnScratch,
            )
          : simulateMultiRollout(
              obs,
              cand.move,
              sampledDeck,
              sampleLive,
              oppFLEvals,
            );

      const simVal = blendValue(res.payoff, cand.evEst);
      stats[i].visits += 1;
      stats[i].sumEv += simVal;
      stats[i].sumFoul += res.foulProb;
      stats[i].sumFl += res.flProb;
      stats[i].sumRoy += res.royalties;
      totalSims++;
    }
  }

  return {
    candidates: stats,
    totalSims,
    elapsedMs: performance.now() - searchStart,
    usedNeuralNet: Boolean(effModel),
  };
}

/**
 * Run a single worker's CRN Sequential Halving search (or exact endgame / FL solver).
 * Returns root stats that can be merged across parallel browser Web Workers.
 */
export function runPuctShard(
  obs: BotObservation,
  tier: SearchBudgetTier,
  model: AlphaOFCModel | null,
  seed: number,
  overrideSims?: number,
  overrideBudgetMs?: number,
): PuctShardResult {
  const start = performance.now();
  const cfg = TIER_CONFIG[tier];
  const effModel = cfg.useNN ? model : null;
  const budgetMs = overrideBudgetMs ?? cfg.timeBudgetMs;
  const maxStreets = maxStreetsFor(obs.gameMode);
  const placeCount = streetPlaceCount(obs.gameMode, obs.street);

  // Case 1: Final Street and ALL opponents have 13 cards (none in FL) -> 100% EXACT!
  const allOppsCompleteNormal = obs.opponents.every(
    (o) => !o.inFL && boardCardCount(o.board) === 13,
  );
  if (obs.street === maxStreets && allOppsCompleteNormal) {
    const n = obs.numPlayers;
    const evals = new Array<BoardEval>(n);
    const wasInFL = new Array<boolean>(n).fill(false);
    for (const o of obs.opponents) {
      evals[o.playerIndex] = evaluateBoard(
        o.board.top,
        o.board.mid,
        o.board.bot,
        obs.gameMode,
        obs.flMode,
      );
    }

    const moves = generateLegalMoves(obs.myBoard, obs.dealtCards, placeCount);
    const board = cloneBoard(obs.myBoard);
    const candidates: PuctCandidateStats[] = [];

    for (const m of moves) {
      applyMoveToBoardMut(board, m);
      const ev = evaluateBoard(board.top, board.mid, board.bot, obs.gameMode, obs.flMode);
      undoMoveFromBoardMut(board, m);
      evals[obs.playerIndex] = ev;
      const payoff = scoreMultiTerminalOutcome(
        evals,
        wasInFL,
        obs.playerIndex,
        obs.gameMode,
        obs.flMode,
      );
      candidates.push({
        moveKey: serializeMoveKey(m),
        move: m,
        prior: 1 / moves.length,
        visits: 1,
        sumEv: payoff,
        sumFoul: ev.fouled ? 1 : 0,
        sumFl: ev.qualifiesFL ? 1 : 0,
        sumRoy: ev.totalRoyalty,
      });
    }
    candidates.sort((a, b) => b.sumEv - a.sumEv);
    return {
      candidates,
      totalSims: moves.length,
      elapsedMs: performance.now() - start,
      usedNeuralNet: false,
    };
  }

  // Rank candidates using Neural Network (if enabled and loaded) or Heuristic.
  const allMoves = generateRootMoves(obs);
  const scored = scoreRootMoveSlice(obs, allMoves, 0, allMoves.length, effModel);
  const ranked = finalizeRankedCandidates(scored, obs, cfg.s1PoolSize, Boolean(effModel));

  // Fast tier (or single candidate): return heuristic/direct argmax without search.
  if (!cfg.useSearch || ranked.length === 1) {
    const direct: PuctCandidateStats[] = ranked.map((r) => ({
      moveKey: r.moveKey,
      move: r.move,
      prior: r.prior,
      visits: 1,
      sumEv: r.evEst,
      sumFoul: r.foulProb,
      sumFl: r.flProb,
      sumRoy: 0,
    }));
    direct.sort((a, b) => b.sumEv - a.sumEv);
    return {
      candidates: direct,
      totalSims: direct.length,
      elapsedMs: performance.now() - start,
      usedNeuralNet: Boolean(effModel),
    };
  }

  const isEndgame = obs.street >= maxStreets - 1;
  const useLeaf =
    cfg.searchKind === 'leaf1ply_sh' &&
    effModel !== null &&
    obs.gameMode.startsWith('pineapple') &&
    !isEndgame;

  const k1 = Math.min(ranked.length, cfg.k1);
  const k2 = Math.min(k1, cfg.k2);
  const r1Candidates = ranked.slice(0, k1);

  let r1Total: number;
  let r2Total: number;
  if (overrideSims !== undefined) {
    r1Total = k1 <= k2 ? overrideSims : Math.floor(overrideSims * 0.4);
    r2Total = k1 <= k2 ? 0 : Math.max(0, overrideSims - r1Total);
  } else if (isEndgame) {
    r1Total = k1 <= k2 ? cfg.endgameSamples : Math.floor(cfg.endgameSamples * 0.4);
    r2Total = k1 <= k2 ? 0 : Math.max(1, cfg.endgameSamples - r1Total);
  } else if (useLeaf) {
    r1Total = k1 <= k2 ? cfg.leafRound1Total + cfg.leafRound2Total : cfg.leafRound1Total;
    r2Total = k1 <= k2 ? 0 : cfg.leafRound2Total;
  } else {
    r1Total = k1 <= k2 ? cfg.round1Total + cfg.round2Total : cfg.round1Total;
    r2Total = k1 <= k2 ? 0 : cfg.round2Total;
  }

  if (k1 <= k2 || r2Total === 0) {
    const perArm = Math.max(2, Math.floor((r1Total + r2Total) / k1));
    const singleRound = runEvalRoundShard(
      obs,
      tier,
      effModel,
      seed,
      r1Candidates,
      perArm,
      budgetMs,
      useLeaf,
    );
    return {
      candidates: singleRound.candidates,
      totalSims: singleRound.totalSims,
      elapsedMs: performance.now() - start,
      usedNeuralNet: Boolean(effModel),
    };
  }

  const r1PerArm = Math.max(2, Math.floor(r1Total / k1));
  const r1Res = runEvalRoundShard(
    obs,
    tier,
    effModel,
    seed,
    r1Candidates,
    r1PerArm,
    Math.floor(budgetMs * 0.45),
    useLeaf,
  );

  const armsForCut = r1Res.candidates.map((s, idx) => ({
    candidate: r1Candidates[idx],
    visits: s.visits,
    sumEv: s.sumEv,
  }));
  const finalists = selectRound1Finalists(
    armsForCut,
    k2,
    obs.street,
    isEndgame,
    Boolean(effModel),
    useLeaf,
  );

  const remBudget = Math.max(150, budgetMs - (performance.now() - start));
  const r2PerArm = Math.max(2, Math.floor(r2Total / finalists.length));
  const r2Res = runEvalRoundShard(
    obs,
    tier,
    effModel,
    (seed ^ 0x517cc1b7) >>> 0,
    finalists,
    r2PerArm,
    remBudget,
    useLeaf,
  );

  const byKey = new Map<string, PuctCandidateStats>();
  for (const c of r1Res.candidates) {
    byKey.set(c.moveKey, { ...c });
  }
  for (const c of r2Res.candidates) {
    const existing = byKey.get(c.moveKey);
    if (!existing) {
      byKey.set(c.moveKey, { ...c });
    } else {
      existing.visits += c.visits;
      existing.sumEv += c.sumEv;
      existing.sumFoul += c.sumFoul;
      existing.sumFl += c.sumFl;
      existing.sumRoy += c.sumRoy;
    }
  }

  return {
    candidates: Array.from(byKey.values()),
    totalSims: r1Res.totalSims + r2Res.totalSims,
    elapsedMs: performance.now() - start,
    usedNeuralNet: Boolean(effModel),
  };
}

/** Merge root statistics from 1 or more parallel worker search shards into a unified BotDecision. */
export function mergePuctShards(shards: readonly PuctShardResult[]): BotDecision {
  const byKey = new Map<string, PuctCandidateStats>();
  let totalSims = 0;
  let maxElapsed = 0;
  let usedNN = false;

  for (const s of shards) {
    totalSims += s.totalSims;
    if (s.elapsedMs > maxElapsed) maxElapsed = s.elapsedMs;
    if (s.usedNeuralNet) usedNN = true;

    for (const c of s.candidates) {
      const existing = byKey.get(c.moveKey);
      if (!existing) {
        byKey.set(c.moveKey, { ...c });
      } else {
        existing.visits += c.visits;
        existing.sumEv += c.sumEv;
        existing.sumFoul += c.sumFoul;
        existing.sumFl += c.sumFl;
        existing.sumRoy += c.sumRoy;
      }
    }
  }

  const merged = Array.from(byKey.values());
  let maxVisits = 0;
  for (const c of merged) {
    if (c.visits > maxVisits) maxVisits = c.visits;
  }
  const minQualVisits = Math.max(1, Math.floor(maxVisits * 0.75));
  merged.sort((a, b) => {
    const aQual = a.visits >= minQualVisits;
    const bQual = b.visits >= minQualVisits;
    if (aQual !== bQual) return aQual ? -1 : 1;
    const evA = a.visits > 0 ? a.sumEv / a.visits : -1e9;
    const evB = b.visits > 0 ? b.sumEv / b.visits : -1e9;
    return evB - evA;
  });

  const analyses: CandidateAnalysis[] = merged.slice(0, 5).map((c) => {
    const v = Math.max(1, c.visits);
    return {
      move: c.move,
      ev: c.sumEv / v,
      foulRate: c.sumFoul / v,
      flRate: c.sumFl / v,
      avgRoyalties: c.sumRoy / v,
      prior: c.prior,
      visits: c.visits,
    };
  });

  const best = analyses[0];
  return {
    move: best.move,
    fantasylandMove: null,
    ev: best.ev,
    foulRate: best.foulRate,
    flRate: best.flRate,
    avgRoyalties: best.avgRoyalties,
    candidates: analyses,
    rolloutsRun: totalSims,
    elapsedMs: maxElapsed,
    usedNeuralNet: usedNN,
  };
}
