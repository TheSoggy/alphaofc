import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { createDeck, createJokerDeck, createRng, shuffleInPlace, type Card } from '../engine/cards';
import {
  applyFantasylandMove,
  applyNormalMove,
  buildBotObservation,
  createMatchState,
  dealNewHand,
  getLegalActionSpec,
} from '../engine/game';
import { formatPlacementsShort } from '../engine/notation';
import { serializeMoveKey } from '../engine/puct';
import type {
  Board,
  BotDecision,
  BotObservation,
  FLMode,
  GameMode,
  NumPlayers,
  RowId,
} from '../engine/types';
import { useCardDrag } from '../hooks/useCardDrag';
import type { DraftPlacement } from '../types/ui';
import {
  applyDraftPlacement,
  removeDraftCard,
  sanitizeDraftPlacements,
} from '../utils/draftPlacement';
import { haptics } from '../utils/haptics';
import { soundFx } from '../utils/sound';
import { botClient } from '../worker/botClient';
import { CardTray } from './CardTray';
import { PlayerBoard } from './PlayerBoard';
import { PlayingCard } from './PlayingCard';

type DrillCategory = 's1' | 'mid' | 'river' | 'fl';

interface SpotTrainerProps {
  numPlayers: NumPlayers;
  gameMode: GameMode;
  flMode: FLMode;
  fourColor: boolean;
}

interface GeneratedSpot {
  category: DrillCategory;
  obs: BotObservation;
  solution?: BotDecision;
}

function generateDrillSpot(
  category: DrillCategory,
  numPlayers: NumPlayers,
  gameMode: GameMode,
  flMode: FLMode,
  seed: number,
): BotObservation {
  const rng = createRng(seed);
  const trainerGameMode = gameMode.endsWith('-jokers')
    ? 'pineapple-jokers'
    : 'pineapple';

  if (category === 'fl') {
    const deck = shuffleInPlace(
      gameMode.endsWith('-jokers') ? createJokerDeck() : createDeck(),
      rng,
    );
    const flCards = 14 + (seed % 3); // 14, 15, or 16
    const flDealt = deck.slice(0, flCards);
    return {
      numPlayers,
      gameMode: trainerGameMode,
      flMode,
      playerIndex: 0,
      myBoard: { top: [], mid: [], bot: [] },
      myDiscards: [],
      myInFL: true,
      opponents: Array.from({ length: numPlayers - 1 }, (_, i) => ({
        playerIndex: (i + 1) as 1 | 2,
        board: { top: [], mid: [], bot: [] },
        inFL: false,
        flCardCount: 0,
        street: 0,
      })),
      oppBoard: { top: [], mid: [], bot: [] },
      oppInFL: false,
      oppFlCardCount: 0,
      street: 1,
      dealtCards: flDealt,
      isLastToActOnStreet: true,
      button: (numPlayers - 1) as 1 | 2,
    };
  }

  let state = dealNewHand(
    createMatchState({
      numPlayers,
      gameMode: trainerGameMode,
      flMode,
      seed,
      button: (numPlayers - 1) as 1 | 2,
    }),
  );

  const targetStreet = category === 's1' ? 1 : category === 'mid' ? 3 : 5;

  while (state.phase === 'NORMAL_TURN') {
    const actor = state.activePlayer!;
    const st = state.players[actor].street;
    if (actor === 0 && st === targetStreet) {
      return buildBotObservation(state, 0);
    }
    const obs = buildBotObservation(state, actor);
    const spec = getLegalActionSpec(state)!;
    if (spec.isFantasyland) break;
    const dealt = spec.dealtCards;
    const pl: DraftPlacement[] = [];
    const board = state.players[actor].board;
    const open = [
      3 - board.top.length,
      5 - board.mid.length,
      5 - board.bot.length,
    ];
    for (let i = 0; i < spec.placeCount; i++) {
      const r: RowId = open[2] > 0 ? 2 : open[1] > 0 ? 1 : 0;
      open[r]--;
      pl.push({ card: dealt[i], row: r });
    }
    const discard = spec.discardCount === 1 ? dealt[spec.placeCount] : null;
    state = applyNormalMove(state, { placements: pl, discard });
    void obs;
  }

  const fresh = dealNewHand(
    createMatchState({ numPlayers, gameMode: trainerGameMode, flMode, seed: seed + 1 }),
  );
  if (fresh.phase === 'FANTASYLAND_HUMAN') {
    return buildBotObservation(fresh, 0);
  }
  return buildBotObservation(fresh, fresh.activePlayer ?? 0);
  void applyFantasylandMove;
}

export const SpotTrainer: React.FC<SpotTrainerProps> = ({
  numPlayers,
  gameMode,
  flMode,
  fourColor,
}) => {
  const [category, setCategory] = useState<DrillCategory>('s1');
  const [spot, setSpot] = useState<GeneratedSpot>(() => ({
    category: 's1',
    obs: generateDrillSpot('s1', numPlayers, gameMode, flMode, Date.now() & 0xfffffff),
  }));
  const [draftPlacements, setDraftPlacements] = useState<DraftPlacement[]>([]);
  const [selectedCard, setSelectedCard] = useState<Card | null>(
    () => spot.obs.dealtCards[0] ?? null,
  );
  const [flSortMode, setFlSortMode] = useState<'none' | 'rank' | 'suit'>('none');
  const [grading, setGrading] = useState(false);
  const [peekOppInFL, setPeekOppInFL] = useState(false);
  const [selectedLineIdx, setSelectedLineIdx] = useState(0);
  const [feedback, setFeedback] = useState<{
    playedEV: number;
    bestEV: number;
    evLoss: number;
    topLines: BotDecision['candidates'];
    flBestSummary?: string;
  } | null>(null);
  const [streak, setStreak] = useState(0);
  const [attempts, setAttempts] = useState(0);
  const cancelDragRef = useRef<() => void>(() => {});

  const loadNewSpot = useCallback(
    (cat: DrillCategory) => {
      cancelDragRef.current();
      botClient.cancelPending();
      const nextObs = generateDrillSpot(
        cat,
        numPlayers,
        gameMode,
        flMode,
        ((Date.now() ^ Math.floor(Math.random() * 1e6)) >>> 0),
      );
      setSpot({ category: cat, obs: nextObs });
      setDraftPlacements([]);
      setSelectedCard(nextObs.dealtCards[0] ?? null);
      setFlSortMode('none');
      setPeekOppInFL(false);
      setSelectedLineIdx(0);
      setFeedback(null);
      setGrading(false);
      soundFx.playDeal();
    },
    [numPlayers, gameMode, flMode],
  );

  useEffect(() => {
    loadNewSpot(category);
  }, [numPlayers, gameMode, flMode]); // eslint-disable-line react-hooks/exhaustive-deps

  const placeCount = spot.obs.myInFL ? 13 : spot.obs.street === 1 ? 5 : 2;
  const placedSet = useMemo(
    () => new Set(draftPlacements.map((p) => p.card)),
    [draftPlacements],
  );

  const draftBoard: Board = useMemo(() => {
    const top = spot.obs.myBoard.top.slice();
    const mid = spot.obs.myBoard.mid.slice();
    const bot = spot.obs.myBoard.bot.slice();
    const seen = new Set<Card>([...top, ...mid, ...bot]);
    for (const pl of draftPlacements) {
      if (seen.has(pl.card)) continue;
      seen.add(pl.card);
      if (pl.row === 0) top.push(pl.card);
      else if (pl.row === 1) mid.push(pl.card);
      else bot.push(pl.card);
    }
    return { top, mid, bot };
  }, [spot.obs.myBoard, draftPlacements]);

  const placeCard = useCallback(
    (card: Card, targetRow: RowId, swapCard?: Card) => {
      if (feedback || grading) return;
      setDraftPlacements((prev) => {
        const res = applyDraftPlacement(prev, {
          card,
          targetRow,
          swapTargetCard: swapCard,
          committedBoard: spot.obs.myBoard,
          dealtCards: spot.obs.dealtCards,
          placeCount,
        });
        if (!res.changed) return prev;
        soundFx.playCardSnap();
        return res.next;
      });
    },
    [feedback, grading, spot.obs.myBoard, spot.obs.dealtCards, placeCount],
  );

  const handleDropToTray = useCallback((card: Card) => {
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
        handleDropToTray(card);
      } else {
        setSelectedCard(card);
      }
    },
    [handleDropToTray],
  );

  const dragResetKey = `${spot.category}:${spot.obs.street}:${spot.obs.dealtCards.join(',')}`;

  const {
    drag,
    startCardPointer,
    cancelDrag,
    suppressRowTap,
    shouldIgnoreRowClick,
  } = useCardDrag({
    enabled: !feedback && !grading,
    resetKey: dragResetKey,
    onDropToRow: placeCard,
    onDropToTray: handleDropToTray,
    onTapCard: handleTapCard,
  });
  cancelDragRef.current = cancelDrag;

  useEffect(() => {
    if (draftPlacements.length >= placeCount) {
      setSelectedCard(null);
    } else if (selectedCard === null || placedSet.has(selectedCard)) {
      setSelectedCard(spot.obs.dealtCards.find((c) => !placedSet.has(c)) ?? null);
    }
  }, [draftPlacements.length, placeCount, selectedCard, placedSet, spot.obs.dealtCards]);

  const handleSubmitDrill = async () => {
    if (draftPlacements.length !== placeCount || grading) return;
    cancelDrag();
    setGrading(true);
    setSelectedLineIdx(0);
    soundFx.playSetHand();

    try {
      if (spot.obs.myInFL) {
        const res = await botClient.solveFantasyland(
          spot.obs.dealtCards,
          spot.obs.gameMode,
          flMode,
          false,
          numPlayers - 1,
        );
        const bestRoy = res.evalResult.totalRoyalty;
        setAttempts((a) => a + 1);
        setFeedback({
          playedEV: 0,
          bestEV: res.objectiveValue,
          evLoss: 0,
          topLines: [],
          flBestSummary: `${res.evalResult.topLabel} / ${res.evalResult.midLabel} / ${res.evalResult.botLabel} (+${bestRoy} roy${res.evalResult.staysFL ? ', STAY FL!' : ''})`,
        });
        setStreak((s) => s + 1);
      } else {
        const dec = await botClient.analyzePosition(spot.obs, 'alphaofc', 4242);
        const discard =
          spot.obs.street > 1
            ? spot.obs.dealtCards.find((c) => !placedSet.has(c)) ?? null
            : null;
        const playedKey = serializeMoveKey({
          placements: draftPlacements,
          discard,
        });
        const bestCand = dec.candidates[0];
        const playedCand = dec.candidates.find(
          (c) => serializeMoveKey(c.move) === playedKey,
        );
        const bestEV = bestCand?.ev ?? dec.ev;
        const playedEV = playedCand?.ev ?? bestEV - 1.5;
        const evLoss = Math.max(0, bestEV - playedEV);
        setAttempts((a) => a + 1);
        if (evLoss < 0.55) {
          setStreak((s) => s + 1);
          soundFx.playWin();
        } else {
          setStreak(0);
        }
        setFeedback({
          playedEV,
          bestEV,
          evLoss,
          topLines: dec.candidates.slice(0, 3),
        });
      }
    } finally {
      setGrading(false);
    }
  };

  const activeFeedbackLine =
    feedback && feedback.topLines.length > 0
      ? feedback.topLines[selectedLineIdx] ?? feedback.topLines[0]
      : null;

  return (
    <div className="flex-1 min-h-0 mx-auto w-full max-w-3xl safe-px pt-2 pb-[calc(1rem+env(safe-area-inset-bottom))] lg:py-3 flex flex-col justify-between gap-2 sm:gap-2.5 overflow-y-auto overscroll-contain">
      {/* Mobile FL Collapsed Opponent Strip */}
      {spot.obs.myInFL && !peekOppInFL && (
        <div className="md:hidden shrink-0 h-10 px-3.5 rounded-2xl bg-[#1c2029] border border-white/[0.06] flex items-center justify-between text-xs">
          <span className="text-zinc-300 font-semibold truncate">
            {numPlayers === 3 ? '2 Opponents' : 'Opponent'} · Fantasyland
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

      {/* Opponent Context (both side-by-side in 3P like Play) */}
      <div
        className={`shrink-0 ${
          spot.obs.myInFL && !peekOppInFL ? 'hidden md:block' : 'block'
        }`}
      >
        {spot.obs.myInFL && peekOppInFL && (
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

        {spot.obs.opponents.length === 1 ? (
          <div className="max-w-[340px] lg:max-w-[400px] mx-auto w-full">
            <PlayerBoard
              title="Opponent"
              isHuman={false}
              compactOpp={false}
              board={spot.obs.opponents[0].board}
              discards={[]}
              inFL={spot.obs.opponents[0].inFL}
              flCardCount={spot.obs.opponents[0].flCardCount}
              hasButton={spot.obs.button === spot.obs.opponents[0].playerIndex}
              isActiveTurn={false}
              fourColor={fourColor}
              canInteract={false}
              hasSelectedCard={false}
            />
          </div>
        ) : (
          <div className="grid grid-cols-2 gap-3 sm:gap-3.5">
            {spot.obs.opponents.map((opp, idx) => (
              <PlayerBoard
                key={opp.playerIndex}
                title={`Opponent ${idx + 1}`}
                isHuman={false}
                compactOpp
                board={opp.board}
                discards={[]}
                inFL={opp.inFL}
                flCardCount={opp.flCardCount}
                hasButton={spot.obs.button === opp.playerIndex}
                isActiveTurn={false}
                fourColor={fourColor}
                canInteract={false}
                hasSelectedCard={false}
              />
            ))}
          </div>
        )}
      </div>

      {/* Middle Drill Info & Street Bar */}
      <div className="shrink-0 rounded-2xl bg-[#1c2029] border border-white/[0.06] px-3 sm:px-4 py-2 flex flex-wrap items-center justify-between gap-x-2 gap-y-1.5">
        <div className="flex items-baseline gap-2 min-w-0">
          <span className="text-sm font-bold text-white">Trainer</span>
          <span className="text-xs font-semibold text-zinc-400 tabular-nums truncate">
            Streak <strong className="text-[#f5c430]">{streak}</strong> ({attempts})
          </span>
        </div>

        <div className="h-9 flex items-center gap-0.5 rounded-xl border border-white/[0.08] bg-[#13161c] p-0.5 text-xs shrink-0">
          {(
            [
              ['s1', 'S1'],
              ['mid', 'Mid'],
              ['river', 'River'],
              ['fl', 'FL'],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => {
                haptics.tap();
                setCategory(id);
                loadNewSpot(id);
              }}
              className={`h-full rounded-lg px-2.5 font-semibold transition cursor-pointer ${
                category === id
                  ? 'bg-[#f5c430] text-[#13161c]'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Human Borderless Interactive Board */}
      <PlayerBoard
        title="You"
        isHuman
        board={draftBoard}
        draftCards={placedSet}
        discards={spot.obs.myDiscards}
        inFL={spot.obs.myInFL}
        flCardCount={spot.obs.dealtCards.length}
        hasButton={spot.obs.button === 0}
        isActiveTurn={!feedback}
        fourColor={fourColor}
        canInteract={!feedback && !grading}
        hasSelectedCard={selectedCard !== null}
        draggingCard={drag?.card ?? null}
        hoverRow={drag?.hoverRow ?? null}
        shouldIgnoreRowClick={shouldIgnoreRowClick}
        onLockedCardTouch={suppressRowTap}
        onPlaceInRow={(r) => selectedCard !== null && placeCard(selectedCard, r)}
        onStartCardPointer={(card, e) => startCardPointer(card, true, e)}
      />

      {!feedback ? (
        <CardTray
          isFantasyland={spot.obs.myInFL}
          street={spot.obs.street}
          maxStreets={5}
          dealtCards={spot.obs.dealtCards}
          placedCards={placedSet}
          selectedCard={selectedCard}
          draggingCard={drag?.card ?? null}
          hoverTray={drag?.hoverTray ?? false}
          placeCount={placeCount}
          placedCount={draftPlacements.length}
          canConfirm={draftPlacements.length === placeCount && !grading}
          isFouledDraft={false}
          flSolverLoading={false}
          fourColor={fourColor}
          flSortMode={flSortMode}
          onStartCardPointer={(card, e) => startCardPointer(card, false, e)}
          onSelectCard={setSelectedCard}
          onSortFL={setFlSortMode}
          onSolverAutoSetFL={async () => {
            cancelDrag();
            const res = await botClient.solveFantasyland(
              spot.obs.dealtCards,
              spot.obs.gameMode,
              flMode,
              false,
              numPlayers - 1,
            );
            const next = sanitizeDraftPlacements(
              [
                ...res.move.top.map((card) => ({ card, row: 0 as RowId })),
                ...res.move.mid.map((card) => ({ card, row: 1 as RowId })),
                ...res.move.bot.map((card) => ({ card, row: 2 as RowId })),
              ],
              {
                committedBoard: spot.obs.myBoard,
                dealtCards: spot.obs.dealtCards,
                placeCount,
              },
            );
            if (next.length > 0) {
              setDraftPlacements(next);
            }
          }}
          onClearDraft={() => {
            cancelDrag();
            setDraftPlacements([]);
          }}
          onConfirm={handleSubmitDrill}
        />
      ) : (
        <div className="shrink-0 rounded-2xl border border-white/[0.08] bg-[#1c2029] px-3.5 sm:px-4 py-3 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-sm font-bold tabular-nums min-w-0">
              {feedback.flBestSummary ? (
                <span className="text-white">
                  Best:{' '}
                  <span className="text-emerald-400">{feedback.flBestSummary}</span>
                </span>
              ) : (
                <span className="text-white">
                  EV Loss{' '}
                  <span
                    className={
                      feedback.evLoss < 0.15
                        ? 'text-emerald-400'
                        : feedback.evLoss < 0.55
                          ? 'text-[#f5c430]'
                          : 'text-rose-400'
                    }
                  >
                    -{feedback.evLoss.toFixed(2)}
                  </span>
                  <span className="ml-2 text-xs font-normal text-zinc-400">
                    ({feedback.playedEV.toFixed(2)} vs {feedback.bestEV.toFixed(2)})
                  </span>
                </span>
              )}
            </div>

            <button
              type="button"
              onClick={() => {
                haptics.tap();
                loadNewSpot(category);
              }}
              className="shrink-0 h-10 rounded-xl bg-[#f5c430] px-4 text-sm font-extrabold text-[#13161c] hover:bg-[#fbcf48] transition cursor-pointer"
            >
              Next Spot
            </button>
          </div>

          {feedback.topLines.length > 0 && activeFeedbackLine && (
            <div className="space-y-1.5">
              <div className="grid grid-cols-3 gap-1.5">
                {feedback.topLines.map((c, i) => (
                  <button
                    key={i}
                    type="button"
                    onClick={() => {
                      haptics.tap();
                      setSelectedLineIdx(i);
                    }}
                    className={`h-9 rounded-xl border px-2 text-xs font-bold tabular-nums transition cursor-pointer ${
                      i === selectedLineIdx
                        ? 'border-[#f5c430]/70 bg-[#f5c430]/18 text-[#f5c430]'
                        : 'border-white/[0.08] bg-[#252a36] text-zinc-300'
                    }`}
                  >
                    #{i + 1} {c.ev >= 0 ? `+${c.ev.toFixed(2)}` : c.ev.toFixed(2)}
                  </button>
                ))}
              </div>
              <div className="font-mono text-xs sm:text-sm text-zinc-200 truncate px-0.5">
                {formatPlacementsShort(
                  activeFeedbackLine.move.placements,
                  activeFeedbackLine.move.discard,
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {drag && (
        <div
          className="fixed z-50 pointer-events-none"
          style={{ left: drag.x - 28, top: drag.y - 52 }}
        >
          <PlayingCard card={drag.card} size="tray" fourColor={fourColor} isGhost />
        </div>
      )}
    </div>
  );
};
