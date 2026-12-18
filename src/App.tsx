import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, ChevronRight } from 'lucide-react';
import { BotArena } from './components/BotArena';
import { BoardSolver } from './components/BoardSolver';
import { CardTray } from './components/CardTray';
import { CoachDrawer } from './components/CoachDrawer';
import { PlayerBoard } from './components/PlayerBoard';
import { PlayingCard } from './components/PlayingCard';
import { ReviewModal } from './components/ReviewModal';
import { RulesModal } from './components/RulesModal';
import { ShowdownBanner } from './components/ShowdownBanner';
import { SpotTrainer } from './components/SpotTrainer';
import { TopBar } from './components/TopBar';
import { cardToDisplay, type Card } from './engine/cards';
import { eval3, eval5, evaluateBoard } from './engine/evaluator';
import {
  applyFantasylandMove,
  applyNormalMove,
  buildBotObservation,
  createMatchState,
  dealNewHand,
  getLegalActionSpec,
  hasAnyNonFoulingMove,
  maxStreetsFor,
} from './engine/game';
import type {
  Board,
  Difficulty,
  FantasylandMove,
  FLMode,
  GameMode,
  HandRecord,
  MatchState,
  NumPlayers,
  PlayerId,
  RowId,
} from './engine/types';
import { normalizeDifficulty } from './engine/types';
import { useCardDrag } from './hooks/useCardDrag';
import type {
  AppScreen,
  CoachState,
  DraftPlacement,
  SessionStats,
  UserPreferences,
} from './types/ui';
import {
  applyDraftPlacement,
  removeDraftCard,
  sanitizeDraftPlacements,
} from './utils/draftPlacement';
import { haptics } from './utils/haptics';
import { soundFx } from './utils/sound';
import { BotCancelledError, botClient } from './worker/botClient';

const PREFS_KEY = 'alphaofc_prefs_v2';
const STATS_KEY = 'alphaofc_stats_v2';
const ANALYSIS_TIMEOUT_MS = 45_000;

function withAnalysisTimeout<T>(operation: Promise<T>): Promise<T> {
  let timer: ReturnType<typeof setTimeout>;
  const timeout = new Promise<T>((_, reject) => {
    timer = setTimeout(() => {
      reject(new Error('Analysis timed out. Please try again.'));
      botClient.cancelPending();
    }, ANALYSIS_TIMEOUT_MS);
  });
  return Promise.race([operation, timeout]).finally(() => clearTimeout(timer));
}

const DEFAULT_PREFS: UserPreferences = {
  numPlayers: 2,
  difficulty: 'alphaofc',
  gameMode: 'pineapple',
  flMode: 'progressive',
  fourColor: true,
  soundEnabled: true,
  coachOpen: false,
};

const DEFAULT_STATS: SessionStats = {
  handsPlayed: 0,
  netPoints: 0,
  fouls: 0,
  flEntries: 0,
  scoops: 0,
  bestHandRoyalty: 0,
};

function loadPrefs(): UserPreferences {
  try {
    const raw = localStorage.getItem(PREFS_KEY);
    if (!raw) return DEFAULT_PREFS;
    const parsed = JSON.parse(raw) as Partial<UserPreferences>;
    return {
      ...DEFAULT_PREFS,
      ...parsed,
      numPlayers: parsed.numPlayers === 3 ? 3 : 2,
      difficulty: normalizeDifficulty(parsed.difficulty),
    };
  } catch {
    return DEFAULT_PREFS;
  }
}

function loadStats(): SessionStats {
  try {
    const raw = localStorage.getItem(STATS_KEY);
    if (!raw) return DEFAULT_STATS;
    return { ...DEFAULT_STATS, ...JSON.parse(raw) };
  } catch {
    return DEFAULT_STATS;
  }
}

function formatMoveSummary(
  placements: DraftPlacement[],
  discard: Card | null,
): string {
  const rows: [Card[], Card[], Card[]] = [[], [], []];
  for (const p of placements) rows[p.row].push(p.card);
  const parts: string[] = [];
  if (rows[0].length > 0) parts.push(`T: ${rows[0].map(cardToDisplay).join(' ')}`);
  if (rows[1].length > 0) parts.push(`M: ${rows[1].map(cardToDisplay).join(' ')}`);
  if (rows[2].length > 0) parts.push(`B: ${rows[2].map(cardToDisplay).join(' ')}`);
  if (discard !== null) parts.push(`Muck: ${cardToDisplay(discard)}`);
  return parts.join(' · ');
}

function checkPartialBoardFouled(board: Board): boolean {
  const tDone = board.top.length === 3;
  const mDone = board.mid.length === 5;
  const bDone = board.bot.length === 5;
  const ts = tDone ? eval3(board.top[0], board.top[1], board.top[2]) : null;
  const ms = mDone
    ? eval5(board.mid[0], board.mid[1], board.mid[2], board.mid[3], board.mid[4])
    : null;
  const bs = bDone
    ? eval5(board.bot[0], board.bot[1], board.bot[2], board.bot[3], board.bot[4])
    : null;
  if (ts !== null && ms !== null && ms < ts) return true;
  if (ms !== null && bs !== null && bs < ms) return true;
  if (ts !== null && bs !== null && bs < ts) return true;
  return false;
}

export default function App() {
  const [screen, setScreen] = useState<AppScreen>('play');
  const [prefs, setPrefs] = useState<UserPreferences>(loadPrefs);
  const [stats, setStats] = useState<SessionStats>(loadStats);
  const [match, setMatch] = useState<MatchState>(() => {
    const p = loadPrefs();
    return dealNewHand(
      createMatchState({
        numPlayers: p.numPlayers,
        gameMode: p.gameMode,
        flMode: p.flMode,
      }),
    );
  });

  const [draftPlacements, setDraftPlacements] = useState<DraftPlacement[]>([]);
  const [selectedCard, setSelectedCard] = useState<Card | null>(null);
  const [flSortMode, setFlSortMode] = useState<'none' | 'rank' | 'suit'>('none');
  const [flSolverLoading, setFlSolverLoading] = useState(false);
  const [botThinking, setBotThinking] = useState(false);
  const [lastBotMeta, setLastBotMeta] = useState<{
    rollouts: number;
    elapsedMs: number;
    usedNN?: boolean;
  } | null>(null);
  const [rulesOpen, setRulesOpen] = useState(false);
  const [reviewRecord, setReviewRecord] = useState<HandRecord | null>(null);
  const [foulPromptOpen, setFoulPromptOpen] = useState(false);
  const [settingsTrigger, setSettingsTrigger] = useState(0);
  const [peekOppInFL, setPeekOppInFL] = useState(false);
  const [coach, setCoach] = useState<CoachState>({
    loading: false,
    deepLoading: false,
    error: null,
    handNumber: 0,
    street: 0,
    isFantasyland: false,
    candidates: [],
  });
  const [activeCoachIdx, setActiveCoachIdx] = useState<number | null>(null);

  const recordedHandRef = useRef<number>(0);
  const coachReqIdRef = useRef<number>(0);

  useEffect(() => {
    setPeekOppInFL(false);
  }, [match.handNumber, match.phase]);

  useEffect(() => {
    setActiveCoachIdx(null);
  }, [match.handNumber, match.phase, match.players[0].street]);

  useEffect(() => {
    soundFx.setEnabled(prefs.soundEnabled);
    try {
      localStorage.setItem(PREFS_KEY, JSON.stringify(prefs));
    } catch {
      // ignore storage errors
    }
  }, [prefs]);

  useEffect(() => {
    try {
      localStorage.setItem(STATS_KEY, JSON.stringify(stats));
    } catch {
      // ignore storage errors
    }
  }, [stats]);

  // Record showdown statistics & play showdown cue once per completed hand.
  useEffect(() => {
    if (
      match.phase === 'SHOWDOWN' &&
      match.multiShowdown &&
      match.evals[0] &&
      recordedHandRef.current !== match.handNumber
    ) {
      recordedHandRef.current = match.handNumber;
      const p0Eval = match.evals[0];
      const p0Score = match.multiShowdown.totals[0];
      const sd1 = match.multiShowdown.pairResults[0][1];
      const scoopedAny = Boolean(
        sd1 && sd1.scoopBonus > 0 && sd1.foulBonus === 0,
      );

      if (p0Eval.fouled) soundFx.playFoul();
      else if (match.lastHandNextFL[0] > 0) soundFx.playFantasyland();
      else if (p0Score > 0) soundFx.playWin();
      else if (p0Score < 0) soundFx.playLose();

      setStats((prev) => ({
        handsPlayed: prev.handsPlayed + 1,
        netPoints: prev.netPoints + p0Score,
        fouls: prev.fouls + (p0Eval.fouled ? 1 : 0),
        flEntries:
          prev.flEntries + (!match.players[0].inFL && p0Eval.qualifiesFL ? 1 : 0),
        scoops: prev.scoops + (scoopedAny ? 1 : 0),
        bestHandRoyalty: Math.max(prev.bestHandRoyalty, p0Eval.totalRoyalty),
      }));
    }
  }, [match]);

  const actionSpec = useMemo(() => getLegalActionSpec(match), [match]);
  const isHumanTurn =
    screen === 'play' && match.activePlayer === 0 && actionSpec !== null;

  useEffect(() => {
    coachReqIdRef.current++;
    botClient.cancelPending();
    setDraftPlacements([]);
    setFlSortMode('none');
    setFoulPromptOpen(false);
    setCoach((prev) => ({
      ...prev,
      loading: false,
      deepLoading: false,
      candidates: [],
      error: null,
    }));
    if (match.activePlayer === 0 && match.dealtCards.length > 0) {
      setSelectedCard(match.dealtCards[0]);
      soundFx.playDeal();
    } else {
      setSelectedCard(null);
    }
  }, [
    match.handNumber,
    match.phase,
    match.activePlayer,
    match.players[0].street,
    match.dealtCards,
  ]);

  const placedSet = useMemo(
    () => new Set(draftPlacements.map((p) => p.card)),
    [draftPlacements],
  );

  useEffect(() => {
    if (!isHumanTurn || !actionSpec) return;
    if (draftPlacements.length >= actionSpec.placeCount) {
      if (selectedCard !== null) setSelectedCard(null);
      return;
    }
    if (selectedCard === null || placedSet.has(selectedCard)) {
      const next = actionSpec.dealtCards.find((c) => !placedSet.has(c)) ?? null;
      setSelectedCard(next);
    }
  }, [isHumanTurn, actionSpec, draftPlacements.length, placedSet, selectedCard]);

  // Execute Bot turns (Seat 1 or Seat 2) in parallel Web Worker pool.
  useEffect(() => {
    if (screen !== 'play') return;
    if (match.activePlayer === null || match.activePlayer === 0) return;
    if (
      match.phase !== 'NORMAL_TURN' &&
      match.phase !== 'FANTASYLAND_BOT_LOCK'
    ) {
      return;
    }

    let cancelled = false;
    const botSeat: PlayerId = match.activePlayer;
    setBotThinking(true);
    const obs = buildBotObservation(match, botSeat);
    const seed =
      (match.seed ^
        (match.handNumber * 7919) ^
        (match.players[botSeat].street * 31) ^
        botSeat) >>>
      0;

    botClient
      .computeMove(obs, prefs.difficulty, seed)
      .then(async (decision) => {
        const minDelay = match.players[0].inFL ? 320 : 180;
        const waitMs = Math.max(0, minDelay - decision.elapsedMs);
        if (waitMs > 0) await new Promise((r) => setTimeout(r, waitMs));
        if (cancelled) return;

        setLastBotMeta({
          rollouts: decision.rolloutsRun,
          elapsedMs: decision.elapsedMs,
          usedNN: decision.usedNeuralNet,
        });
        setBotThinking(false);

        setMatch((prev) => {
          if (prev.activePlayer !== botSeat) return prev;
          if (decision.fantasylandMove) {
            return applyFantasylandMove(prev, decision.fantasylandMove);
          }
          if (decision.move) {
            return applyNormalMove(prev, decision.move);
          }
          return prev;
        });
      })
      .catch((err) => {
        if (err instanceof BotCancelledError || cancelled) return;
        console.error('Bot worker error:', err);
        setBotThinking(false);
      });

    return () => {
      cancelled = true;
    };
  }, [screen, match, prefs.difficulty]);

  const humanDraftBoard: Board = useMemo(() => {
    const base = match.players[0].board;
    const top = base.top.slice();
    const mid = base.mid.slice();
    const bot = base.bot.slice();
    const seen = new Set<Card>([...top, ...mid, ...bot]);
    for (const pl of draftPlacements) {
      if (seen.has(pl.card)) continue;
      seen.add(pl.card);
      if (pl.row === 0) top.push(pl.card);
      else if (pl.row === 1) mid.push(pl.card);
      else bot.push(pl.card);
    }
    return { top, mid, bot };
  }, [match.players, draftPlacements]);

  const humanDraftEval = useMemo(() => {
    if (
      humanDraftBoard.top.length !== 3 ||
      humanDraftBoard.mid.length !== 5 ||
      humanDraftBoard.bot.length !== 5
    ) return null;
    return evaluateBoard(
      humanDraftBoard.top,
      humanDraftBoard.mid,
      humanDraftBoard.bot,
      prefs.gameMode,
      prefs.flMode,
    );
  }, [humanDraftBoard, prefs.gameMode, prefs.flMode]);

  const isFouledDraft = useMemo(
    () => isHumanTurn && (humanDraftEval?.fouled ?? checkPartialBoardFouled(humanDraftBoard)),
    [isHumanTurn, humanDraftBoard, humanDraftEval],
  );

  const canConfirm = Boolean(
    isHumanTurn && actionSpec && draftPlacements.length === actionSpec.placeCount,
  );

  const placeCardInRow = useCallback(
    (card: Card, targetRow: RowId, swapTargetCard?: Card) => {
      if (!isHumanTurn || !actionSpec) return;

      setActiveCoachIdx(null);
      setDraftPlacements((prev) => {
        const res = applyDraftPlacement(prev, {
          card,
          targetRow,
          swapTargetCard,
          committedBoard: match.players[0].board,
          dealtCards: actionSpec.dealtCards,
          placeCount: actionSpec.placeCount,
        });
        if (!res.changed) return prev;
        soundFx.playCardSnap();
        return res.next;
      });
    },
    [isHumanTurn, actionSpec, match.players],
  );

  const handleUnplaceDraftCard = useCallback((card: Card) => {
    setActiveCoachIdx(null);
    setDraftPlacements((prev) => {
      const res = removeDraftCard(prev, card);
      if (!res.changed) return prev;
      soundFx.playCardSnap();
      return res.next;
    });
    setSelectedCard(card);
  }, []);

  const handleTapCard = useCallback(
    (card: Card, fromBoard: boolean) => {
      if (fromBoard) {
        handleUnplaceDraftCard(card);
      } else {
        setSelectedCard(card);
      }
    },
    [handleUnplaceDraftCard],
  );

  const dragResetKey = `${match.handNumber}:${match.phase}:${match.activePlayer ?? 'none'}:${match.players[0].street}:${match.dealtCards.join(',')}`;

  const {
    drag,
    startCardPointer,
    cancelDrag,
    suppressRowTap,
    shouldIgnoreRowClick,
  } = useCardDrag({
    enabled: isHumanTurn && !foulPromptOpen,
    resetKey: dragResetKey,
    onDropToRow: placeCardInRow,
    onDropToTray: handleUnplaceDraftCard,
    onTapCard: handleTapCard,
  });

  const commitHumanMoveNow = useCallback(() => {
    if (!canConfirm || !actionSpec) return;
    cancelDrag();
    setFoulPromptOpen(false);
    const placed = new Set(draftPlacements.map((p) => p.card));
    soundFx.playSetHand();
    setDraftPlacements([]);
    setSelectedCard(null);

    if (actionSpec.isFantasyland) {
      const top: Card[] = [];
      const mid: Card[] = [];
      const bot: Card[] = [];
      for (const pl of draftPlacements) {
        if (pl.row === 0) top.push(pl.card);
        else if (pl.row === 1) mid.push(pl.card);
        else bot.push(pl.card);
      }
      const discards = actionSpec.dealtCards.filter((c) => !placed.has(c));
      const flMove: FantasylandMove = { top, mid, bot, discards };
      setMatch((prev) => applyFantasylandMove(prev, flMove));
      return;
    }

    const discard =
      actionSpec.discardCount === 1
        ? actionSpec.dealtCards.find((c) => !placed.has(c)) ?? null
        : null;
    setMatch((prev) =>
      applyNormalMove(prev, {
        placements: draftPlacements,
        discard,
      }),
    );
  }, [canConfirm, actionSpec, draftPlacements, cancelDrag]);

  const handleConfirmClick = useCallback(() => {
    if (!canConfirm || !actionSpec) return;
    if (isFouledDraft) {
      const canAvoid = hasAnyNonFoulingMove(
        match.players[0].board,
        actionSpec.dealtCards,
        actionSpec.placeCount,
        actionSpec.isFantasyland,
        match.gameMode,
        match.flMode,
      );
      if (canAvoid) {
        setFoulPromptOpen(true);
        return;
      }
    }
    commitHumanMoveNow();
  }, [
    canConfirm,
    actionSpec,
    isFouledDraft,
    match.players,
    match.gameMode,
    match.flMode,
    commitHumanMoveNow,
  ]);

  const handleClearDraft = useCallback(() => {
    cancelDrag();
    setActiveCoachIdx(null);
    setDraftPlacements([]);
    if (match.dealtCards.length > 0) setSelectedCard(match.dealtCards[0]);
  }, [cancelDrag, match.dealtCards]);

  const handleNextHand = useCallback(() => {
    coachReqIdRef.current++;
    cancelDrag();
    botClient.cancelPending();
    setBotThinking(false);
    setActiveCoachIdx(null);
    setCoach((c) => ({ ...c, candidates: [], error: null }));
    setMatch((prev) => dealNewHand(prev));
  }, [cancelDrag]);

  const handleNewMatch = useCallback(
    (
      overrideNumPlayers?: NumPlayers,
      overrideGameMode?: GameMode,
      overrideFLMode?: FLMode,
    ) => {
      coachReqIdRef.current++;
      cancelDrag();
      botClient.cancelPending();
      setBotThinking(false);
      recordedHandRef.current = 0;
      setLastBotMeta(null);
      setActiveCoachIdx(null);
      setCoach({
        loading: false,
        deepLoading: false,
        error: null,
        handNumber: 0,
        street: 0,
        isFantasyland: false,
        candidates: [],
      });
      const np = overrideNumPlayers ?? prefs.numPlayers;
      const gm = overrideGameMode ?? prefs.gameMode;
      const fm = overrideFLMode ?? prefs.flMode;
      setMatch(
        dealNewHand(
          createMatchState({ numPlayers: np, gameMode: gm, flMode: fm }),
        ),
      );
    },
    [cancelDrag, prefs.numPlayers, prefs.gameMode, prefs.flMode],
  );

  const handleSolverAutoSetFL = useCallback(async () => {
    if (!isHumanTurn || !actionSpec?.isFantasyland) return;
    cancelDrag();
    const reqId = ++coachReqIdRef.current;
    setFlSolverLoading(true);
    try {
      const oppInFL = match.players.some((ps, i) => i !== 0 && ps.inFL);
      const res = await botClient.solveFantasyland(
        actionSpec.dealtCards,
        match.gameMode,
        match.flMode,
        oppInFL,
        match.numPlayers - 1,
      );
      if (coachReqIdRef.current !== reqId) return;
      const next = sanitizeDraftPlacements(
        [
          ...res.move.top.map((card) => ({ card, row: 0 as RowId })),
          ...res.move.mid.map((card) => ({ card, row: 1 as RowId })),
          ...res.move.bot.map((card) => ({ card, row: 2 as RowId })),
        ],
        {
          committedBoard: match.players[0].board,
          dealtCards: actionSpec.dealtCards,
          placeCount: actionSpec.placeCount,
        },
      );
      if (next.length > 0) {
        setDraftPlacements(next);
        soundFx.playCardSnap();
      }
    } catch (err) {
      if (!(err instanceof BotCancelledError)) console.error(err);
    } finally {
      setFlSolverLoading(false);
    }
  }, [cancelDrag, isHumanTurn, actionSpec, match.gameMode, match.flMode, match.players, match.numPlayers]);

  const handleAnalyzeTurn = useCallback(
    async (deep = false) => {
      if (!isHumanTurn || !actionSpec) return;
      const reqId = ++coachReqIdRef.current;
      setActiveCoachIdx(null);
      setCoach((prev) => ({
        ...prev,
        loading: !deep,
        deepLoading: deep,
        error: null,
      }));

      try {
        if (actionSpec.isFantasyland) {
          const oppInFL = match.players.some((ps, i) => i !== 0 && ps.inFL);
          const res = await withAnalysisTimeout(botClient.solveFantasyland(
            actionSpec.dealtCards,
            match.gameMode,
            match.flMode,
            oppInFL,
            match.numPlayers - 1,
          ));
          if (coachReqIdRef.current !== reqId) return;
          const placements: DraftPlacement[] = [
            ...res.move.top.map((card) => ({ card, row: 0 as RowId })),
            ...res.move.mid.map((card) => ({ card, row: 1 as RowId })),
            ...res.move.bot.map((card) => ({ card, row: 2 as RowId })),
          ];
          setCoach({
            loading: false,
            deepLoading: false,
            error: null,
            handNumber: match.handNumber,
            street: 1,
            isFantasyland: true,
            usedNeuralNet: false,
            elapsedMs: res.elapsedMs,
            rolloutsRun: res.nodesVisited,
            candidates: [
              {
                ev: res.objectiveValue,
                foulRate: res.evalResult.fouled ? 1 : 0,
                flRate: res.evalResult.staysFL ? 1 : 0,
                avgRoyalties: res.evalResult.totalRoyalty,
                placements,
                discard: null,
                flMove: res.move,
                summary: `${res.evalResult.topLabel} / ${res.evalResult.midLabel} / ${res.evalResult.botLabel}`,
              },
            ],
          });
          return;
        }

        const obs = buildBotObservation(match, 0);
        const tier = deep ? 'deep' : 'alphaofc';
        const decision = await withAnalysisTimeout(botClient.analyzePosition(
          obs,
          tier,
          (match.seed ^ match.handNumber ^ (actionSpec.street * 97)) >>> 0,
        ));
        if (coachReqIdRef.current !== reqId) return;

        setCoach({
          loading: false,
          deepLoading: false,
          error: null,
          handNumber: match.handNumber,
          street: actionSpec.street,
          isFantasyland: false,
          usedNeuralNet: decision.usedNeuralNet,
          elapsedMs: decision.elapsedMs,
          rolloutsRun: decision.rolloutsRun,
          candidates: decision.candidates.slice(0, 3).map((c) => ({
            ev: c.ev,
            prior: c.prior,
            visits: c.visits,
            foulRate: c.foulRate,
            flRate: c.flRate,
            avgRoyalties: c.avgRoyalties,
            placements: c.move.placements,
            discard: c.move.discard,
            summary: formatMoveSummary(c.move.placements, c.move.discard),
          })),
        });
      } catch (err) {
        if (err instanceof BotCancelledError || coachReqIdRef.current !== reqId) {
          return;
        }
        setCoach((prev) => ({
          ...prev,
          loading: false,
          deepLoading: false,
          error: err instanceof Error ? err.message : 'Analysis failed',
        }));
      } finally {
        if (coachReqIdRef.current === reqId) {
          setCoach((prev) =>
            prev.loading || prev.deepLoading
              ? { ...prev, loading: false, deepLoading: false }
              : prev,
          );
        }
      }
    },
    [isHumanTurn, actionSpec, match],
  );

  const handleApplyCoachCandidate = useCallback(
    (idx: number, closeSheet = true) => {
      const cand = coach.candidates[idx];
      if (!cand || !isHumanTurn || !actionSpec) return;
      if (
        coach.handNumber !== match.handNumber ||
        coach.isFantasyland !== actionSpec.isFantasyland ||
        (!actionSpec.isFantasyland && coach.street !== actionSpec.street)
      ) {
        return;
      }
      const rawPlacements: DraftPlacement[] = cand.flMove
        ? [
            ...cand.flMove.top.map((card) => ({ card, row: 0 as RowId })),
            ...cand.flMove.mid.map((card) => ({ card, row: 1 as RowId })),
            ...cand.flMove.bot.map((card) => ({ card, row: 2 as RowId })),
          ]
        : cand.placements;

      const next = sanitizeDraftPlacements(rawPlacements, {
        committedBoard: match.players[0].board,
        dealtCards: actionSpec.dealtCards,
        placeCount: actionSpec.placeCount,
      });
      if (next.length === 0) return;

      cancelDrag();
      soundFx.playCardSnap();
      setDraftPlacements(next);
      setActiveCoachIdx(idx);
      if (closeSheet && typeof window !== 'undefined' && window.innerWidth < 1024) {
        setPrefs((p) => ({ ...p, coachOpen: false }));
      }
    },
    [coach, isHumanTurn, actionSpec, match.handNumber, match.players, cancelDrag],
  );

  // Keyboard shortcuts on Play screen
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (rulesOpen || reviewRecord || foulPromptOpen) {
        if (e.key === 'Escape') {
          setRulesOpen(false);
          setReviewRecord(null);
          setFoulPromptOpen(false);
        }
        return;
      }
      if (screen !== 'play') return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'SELECT' || tag === 'INPUT' || tag === 'TEXTAREA') return;

      if (match.phase === 'SHOWDOWN') {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          handleNextHand();
        }
        return;
      }

      if (!isHumanTurn || !actionSpec) return;

      if (e.key === '1' || e.key === 't' || e.key === 'T') {
        e.preventDefault();
        if (selectedCard !== null) placeCardInRow(selectedCard, 0);
      } else if (e.key === '2' || e.key === 'm' || e.key === 'M') {
        e.preventDefault();
        if (selectedCard !== null) placeCardInRow(selectedCard, 1);
      } else if (e.key === '3' || e.key === 'b' || e.key === 'B') {
        e.preventDefault();
        if (selectedCard !== null) placeCardInRow(selectedCard, 2);
      } else if (e.key === 'z' || e.key === 'Z' || e.key === 'Backspace') {
        e.preventDefault();
        cancelDrag();
        if (e.shiftKey) {
          handleClearDraft();
        } else if (draftPlacements.length > 0) {
          const popped = draftPlacements[draftPlacements.length - 1];
          setDraftPlacements((prev) => prev.slice(0, -1));
          setSelectedCard(popped.card);
        }
      } else if (e.key === 'Enter') {
        if (canConfirm) {
          e.preventDefault();
          handleConfirmClick();
        }
      } else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
        const unplaced = actionSpec.dealtCards.filter((c) => !placedSet.has(c));
        if (unplaced.length <= 1) return;
        e.preventDefault();
        const curIdx = selectedCard !== null ? unplaced.indexOf(selectedCard) : 0;
        const delta = e.key === 'ArrowRight' ? 1 : -1;
        const nextIdx = (curIdx + delta + unplaced.length) % unplaced.length;
        setSelectedCard(unplaced[nextIdx]);
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    rulesOpen,
    reviewRecord,
    foulPromptOpen,
    screen,
    match.phase,
    isHumanTurn,
    actionSpec,
    canConfirm,
    placedSet,
    selectedCard,
    draftPlacements,
    cancelDrag,
    handleNextHand,
    placeCardInRow,
    handleClearDraft,
    handleConfirmClick,
  ]);

  const DIFF_LABELS: Record<Difficulty, string> = {
    fast: 'Fast',
    club: 'Club',
    shark: 'Shark',
    alphaofc: 'AlphaOFC',
  };

  const botSeats = match.players.slice(1);
  const isHumanFLTurn = Boolean(isHumanTurn && actionSpec?.isFantasyland);
  const isCoachFresh = Boolean(
    isHumanTurn &&
      actionSpec &&
      coach.candidates.length > 0 &&
      coach.handNumber === match.handNumber &&
      coach.isFantasyland === actionSpec.isFantasyland &&
      (actionSpec.isFantasyland || coach.street === actionSpec.street),
  );

  const openCoachDetails = useCallback(() => {
    setPrefs((p) => ({ ...p, coachOpen: true }));
    if (
      isHumanTurn &&
      !isCoachFresh &&
      !coach.loading &&
      !coach.deepLoading
    ) {
      void handleAnalyzeTurn(false);
    }
  }, [isHumanTurn, isCoachFresh, coach.loading, coach.deepLoading, handleAnalyzeTurn]);

  const renderOppBoard = (botPs: (typeof botSeats)[number], i: number) => {
    const seatIdx = (i + 1) as PlayerId;
    const hideBot = botPs.inFL && match.phase !== 'SHOWDOWN';
    const pairVsHuman =
      match.phase === 'SHOWDOWN' && match.multiShowdown
        ? match.multiShowdown.pairResults[0][seatIdx]
        : null;
    return (
      <PlayerBoard
        key={seatIdx}
        title={match.numPlayers === 2 ? 'Bot' : `Bot ${seatIdx}`}
        isHuman={false}
        compactOpp={match.numPlayers === 3}
        matchScore={match.scores[seatIdx]}
        board={botPs.board}
        discards={botPs.discards}
        inFL={botPs.inFL}
        flCardCount={botPs.flCardCount}
        hideBoard={hideBot}
        hasButton={match.button === seatIdx}
        isActiveTurn={match.activePlayer === seatIdx}
        isThinking={botThinking && match.activePlayer === seatIdx}
        fourColor={prefs.fourColor}
        canInteract={false}
        hasSelectedCard={false}
        evalResult={match.evals[seatIdx]}
        showdownVsHuman={pairVsHuman}
        pairDeltaFromHumanPerspective={pairVsHuman ? pairVsHuman.totalP0 : null}
      />
    );
  };

  const currentStreet = actionSpec?.street ?? (match.players[0].street || 1);
  const streetSubline =
    match.phase === 'SHOWDOWN'
      ? 'Showdown'
      : isHumanFLTurn
        ? 'Fantasyland'
        : `Street ${currentStreet} of ${maxStreetsFor(match.gameMode)}`;

  return (
    <div className="h-[100dvh] w-full overflow-hidden flex flex-col bg-[#13161c] text-[#f4f4f6]">
      <TopBar
        screen={screen}
        onScreenChange={(next) => {
          botClient.cancelPending();
          setBotThinking(false);
          setScreen(next);
        }}
        scores={match.scores}
        handNumber={match.handNumber}
        button={match.button}
        inFLFlags={match.players.map((p) => p.inFL)}
        numPlayers={prefs.numPlayers}
        difficulty={prefs.difficulty}
        gameMode={prefs.gameMode}
        flMode={prefs.flMode}
        fourColor={prefs.fourColor}
        soundEnabled={prefs.soundEnabled}
        coachOpen={prefs.coachOpen}
        openSettingsTrigger={settingsTrigger}
        onNumPlayersChange={(numPlayers: NumPlayers) => {
          setPrefs((p) => ({ ...p, numPlayers }));
          handleNewMatch(numPlayers, prefs.gameMode, prefs.flMode);
        }}
        onDifficultyChange={(difficulty: Difficulty) =>
          setPrefs((p) => ({ ...p, difficulty }))
        }
        onGameModeChange={(gameMode: GameMode) => {
          setPrefs((p) => ({ ...p, gameMode }));
          handleNewMatch(prefs.numPlayers, gameMode, prefs.flMode);
        }}
        onFLModeChange={(flMode: FLMode) => {
          setPrefs((p) => ({ ...p, flMode }));
          handleNewMatch(prefs.numPlayers, prefs.gameMode, flMode);
        }}
        onToggleFourColor={() =>
          setPrefs((p) => ({ ...p, fourColor: !p.fourColor }))
        }
        onToggleSound={() =>
          setPrefs((p) => ({ ...p, soundEnabled: !p.soundEnabled }))
        }
        onToggleCoach={() => {
          const willOpen = !prefs.coachOpen;
          setPrefs((p) => ({ ...p, coachOpen: willOpen }));
          if (
            willOpen &&
            isHumanTurn &&
            !isCoachFresh &&
            !coach.loading &&
            !coach.deepLoading
          ) {
            void handleAnalyzeTurn(false);
          }
        }}
        onOpenRules={() => setRulesOpen(true)}
        onNewMatch={() => handleNewMatch()}
      />

      <div className="flex-1 min-h-0 overflow-hidden flex flex-col">
        {screen === 'solver' ? (
          <BoardSolver
            numPlayers={prefs.numPlayers}
            flMode={prefs.flMode}
            jokers={prefs.gameMode.endsWith('-jokers')}
            fourColor={prefs.fourColor}
            onNumPlayersChange={(numPlayers: NumPlayers) => {
              setPrefs((p) => ({ ...p, numPlayers }));
              handleNewMatch(numPlayers, prefs.gameMode, prefs.flMode);
            }}
            onFLModeChange={(flMode: FLMode) => {
              setPrefs((p) => ({ ...p, flMode }));
              handleNewMatch(prefs.numPlayers, prefs.gameMode, flMode);
            }}
          />
        ) : screen === 'trainer' ? (
          <SpotTrainer
            numPlayers={prefs.numPlayers}
            gameMode={prefs.gameMode}
            flMode={prefs.flMode}
            fourColor={prefs.fourColor}
          />
        ) : screen === 'arena' ? (
          <BotArena
            numPlayers={prefs.numPlayers}
            gameMode={prefs.gameMode}
            flMode={prefs.flMode}
            fourColor={prefs.fourColor}
          />
        ) : (
          <main className={`flex-1 min-h-0 mx-auto w-full max-w-7xl px-4 pt-1.5 pb-[calc(1.25rem+env(safe-area-inset-bottom))] lg:px-6 lg:py-3 flex gap-4 ${isHumanFLTurn ? 'flex-col overflow-y-auto overscroll-contain md:flex-row md:overflow-hidden' : 'overflow-hidden'}`}>
            {/* Main Matte Dark Table */}
            <section className={`flex flex-col ${isHumanFLTurn ? 'w-full flex-none min-h-full justify-start gap-2 overflow-visible md:w-auto md:flex-1 md:min-h-0 md:h-full md:justify-between md:gap-2.5 md:overflow-hidden' : 'flex-1 min-h-0 h-full justify-between gap-1.5 sm:gap-2.5 overflow-hidden'}`}>
              {/* Mobile FL Collapsed Opponent Strip */}
              {isHumanFLTurn && !peekOppInFL && (
                <div className="md:hidden shrink-0 h-10 px-3.5 rounded-2xl bg-[#1c2029] border border-white/[0.06] flex items-center justify-between text-xs">
                  <span className="text-zinc-300 font-semibold truncate">
                    {match.numPlayers === 2
                      ? `Bot${botSeats[0].inFL ? ` · FL ${botSeats[0].flCardCount}` : ''}`
                      : `2 Opponents${botSeats.some((b) => b.inFL) ? ' · FL' : ''}`}
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      haptics.tap();
                      setPeekOppInFL(true);
                    }}
                    className="h-7 rounded-lg bg-[#262c38] border border-white/[0.08] px-2.5 text-xs font-semibold text-white cursor-pointer"
                  >
                    Peek
                  </button>
                </div>
              )}

              {/* Opponents (both 3-Max bots side-by-side like screenshot) */}
              <div
                className={`shrink-0 ${
                  isHumanFLTurn && !peekOppInFL ? 'hidden md:block' : 'block'
                }`}
              >
                {isHumanFLTurn && peekOppInFL && (
                  <div className="md:hidden mb-1 flex justify-end">
                    <button
                      type="button"
                      onClick={() => {
                        haptics.tap();
                        setPeekOppInFL(false);
                      }}
                      className="h-7 rounded-lg bg-[#262c38] border border-white/[0.08] px-2.5 text-xs font-semibold text-white cursor-pointer"
                    >
                      Hide Opponents
                    </button>
                  </div>
                )}

                {match.numPlayers === 2 ? (
                  <div className="max-w-[340px] mx-auto w-full">
                    {renderOppBoard(botSeats[0], 0)}
                  </div>
                ) : (
                  <div className="grid grid-cols-2 gap-3 sm:gap-3.5">
                    {botSeats.map((botPs, i) => renderOppBoard(botPs, i))}
                  </div>
                )}
              </div>

              {/* Middle Table Info Bar */}
              <button
                type="button"
                onClick={() => {
                  haptics.tap();
                  setSettingsTrigger((t) => t + 1);
                }}
                className="shrink-0 w-full rounded-2xl bg-[#1c2029] border border-white/[0.06] px-4 py-2.5 flex items-center justify-between gap-2.5 text-left hover:bg-[#222733] transition cursor-pointer"
              >
                <div className="min-w-0 leading-tight">
                  <div className="flex items-center gap-1.5 text-sm font-bold text-white">
                    <span className="text-[#38bdf8] text-xs" aria-hidden="true">
                      ▲
                    </span>
                    <span>
                      {prefs.flMode === 'progressive' ? 'Progressive' : 'Standard'}
                    </span>
                  </div>
                  <div className="text-xs text-zinc-400 tabular-nums">
                    {streetSubline}
                  </div>
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  <div className="text-right leading-tight">
                    <span className="inline-block rounded-md bg-[#2a303d] px-2 py-0.5 text-xs font-semibold text-zinc-100">
                      {DIFF_LABELS[prefs.difficulty]}
                    </span>
                    <div className="mt-0.5 text-xs text-zinc-400">
                      {match.numPlayers}-Max ·{' '}
                      {prefs.gameMode.startsWith('pineapple') ? 'Pineapple' : 'Classic'}
                      {prefs.gameMode.endsWith('-jokers') ? ' + Jokers' : ''}
                    </div>
                  </div>
                  <ChevronRight className="h-4 w-4 text-zinc-500" />
                </div>
              </button>

              {/* Hero Borderless Board */}
              <div className={isHumanFLTurn ? 'shrink-0' : ''}>
              <PlayerBoard
                title="You"
                isHuman
                matchScore={match.scores[0]}
                board={humanDraftBoard}
                draftCards={placedSet}
                discards={match.players[0].discards}
                inFL={match.players[0].inFL}
                flCardCount={match.players[0].flCardCount}
                hasButton={match.button === 0}
                isActiveTurn={isHumanTurn}
                fourColor={prefs.fourColor}
                canInteract={isHumanTurn}
                hasSelectedCard={selectedCard !== null}
                draggingCard={drag?.card ?? null}
                hoverRow={drag?.hoverRow ?? null}
                evalResult={humanDraftEval ?? match.evals[0]}
                showdownVsHuman={
                  match.numPlayers === 2 && match.phase === 'SHOWDOWN'
                    ? match.showdown
                    : null
                }
                shouldIgnoreRowClick={shouldIgnoreRowClick}
                onLockedCardTouch={suppressRowTap}
                onPlaceInRow={(r) => {
                  if (selectedCard !== null) placeCardInRow(selectedCard, r);
                }}
                onStartCardPointer={(card, e) => startCardPointer(card, true, e)}
              />
              </div>

              {/* Unified Bottom Action Dock */}
              {match.phase === 'SHOWDOWN' &&
              match.multiShowdown &&
              match.evals.every((e) => e !== null) ? (
                <ShowdownBanner
                  numPlayers={match.numPlayers}
                  p0Score={match.multiShowdown.totals[0]}
                  evals={match.evals as NonNullable<(typeof match.evals)[0]>[]}
                  wasInFL={match.players.map((p) => p.inFL)}
                  multiShowdown={match.multiShowdown}
                  nextFLCards={match.lastHandNextFL}
                  onReviewHand={() => {
                    if (match.history[0]) setReviewRecord(match.history[0]);
                  }}
                  onNextHand={handleNextHand}
                />
              ) : isHumanTurn && actionSpec ? (
                <CardTray
                  isFantasyland={actionSpec.isFantasyland}
                  street={actionSpec.street}
                  maxStreets={maxStreetsFor(match.gameMode)}
                  dealtCards={actionSpec.dealtCards}
                  placedCards={placedSet}
                  selectedCard={selectedCard}
                  draggingCard={drag?.card ?? null}
                  hoverTray={drag?.hoverTray ?? false}
                  placeCount={actionSpec.placeCount}
                  placedCount={draftPlacements.length}
                  canConfirm={canConfirm}
                  isFouledDraft={isFouledDraft}
                  flSolverLoading={flSolverLoading}
                  fourColor={prefs.fourColor}
                  flSortMode={flSortMode}
                  coach={coach}
                  coachFresh={isCoachFresh}
                  activeCoachIdx={activeCoachIdx}
                  onQuickCoach={() => void handleAnalyzeTurn(false)}
                  onApplyCoachCandidate={(idx) => handleApplyCoachCandidate(idx, false)}
                  onOpenCoachDetails={openCoachDetails}
                  onStartCardPointer={(card, e) => startCardPointer(card, false, e)}
                  onSelectCard={(card) => setSelectedCard(card)}
                  onSortFL={(mode) => setFlSortMode(mode)}
                  onSolverAutoSetFL={handleSolverAutoSetFL}
                  onClearDraft={handleClearDraft}
                  onConfirm={handleConfirmClick}
                />
              ) : (
                <div className="shrink-0 rounded-2xl bg-[#1c2029] border border-white/[0.06] py-4 px-5 text-center text-sm text-zinc-400">
                  {match.phase === 'FANTASYLAND_BOT_LOCK'
                    ? `Bot ${match.activePlayer} setting Fantasyland…`
                    : `Bot ${match.activePlayer} thinking…`}
                </div>
              )}
            </section>

            <CoachDrawer
              open={prefs.coachOpen}
              onClose={() => setPrefs((p) => ({ ...p, coachOpen: false }))}
              coach={coach}
              canAnalyze={isHumanTurn}
              poolThreads={botClient.getPoolSize()}
              lastBotMeta={lastBotMeta}
              stats={stats}
              history={match.history}
              onAnalyze={handleAnalyzeTurn}
              onApplyCandidate={handleApplyCoachCandidate}
              onReviewRecord={(rec) => setReviewRecord(rec)}
              onImportRecord={(rec) => setReviewRecord(rec)}
              onResetStats={() => setStats(DEFAULT_STATS)}
            />
          </main>
        )}
      </div>

      {/* Floating Pointer Drag Ghost Card */}
      {drag && (
        <div
          className="fixed z-50 pointer-events-none"
          style={{ left: drag.x - 28, top: drag.y - 42 }}
        >
          <PlayingCard card={drag.card} size="tray" fourColor={prefs.fourColor} isGhost />
        </div>
      )}

      {/* Accidental Foul Confirmation Prompt */}
      {foulPromptOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 backdrop-blur-sm p-4"
          onClick={() => setFoulPromptOpen(false)}
        >
          <div
            className="w-full max-w-sm rounded-2xl border border-white/[0.12] bg-[#1c2029] p-5 text-[#f4f4f6] shadow-2xl space-y-4"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center gap-2.5 text-rose-400">
              <AlertTriangle className="h-5 w-5 shrink-0" />
              <h3 className="text-sm font-bold">Hand Is Fouled</h3>
            </div>
            <p className="text-xs sm:text-sm text-zinc-300 leading-relaxed">
              This placement breaks Bottom ≥ Middle ≥ Top, and a valid arrangement
              is available.
            </p>
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={commitHumanMoveNow}
                className="h-10 rounded-xl border border-rose-500/40 bg-rose-500/15 px-3.5 text-xs font-semibold text-rose-300 hover:bg-rose-500/25 transition cursor-pointer"
              >
                Set Fouled
              </button>
              <button
                type="button"
                onClick={() => setFoulPromptOpen(false)}
                className="h-10 rounded-xl bg-[#f5c430] px-4 text-xs font-extrabold text-[#13161c] hover:bg-[#fbcf48] transition cursor-pointer"
              >
                Go Back
              </button>
            </div>
          </div>
        </div>
      )}

      <ReviewModal
        record={reviewRecord}
        fourColor={prefs.fourColor}
        onClose={() => setReviewRecord(null)}
      />
      <RulesModal open={rulesOpen} onClose={() => setRulesOpen(false)} />
    </div>
  );
}
