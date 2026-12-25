import React, { useMemo, useState } from 'react';
import {
  Check,
  Copy,
  Cpu,
  Dices,
  Eraser,
  Play,
  Plus,
  Sparkles,
  Terminal,
  X,
} from 'lucide-react';
import {
  RANK_CHARS,
  SUIT_SYMBOLS,
  JOKER_BLACK,
  JOKER_RED,
  cardToDisplay,
  type Card,
} from '../engine/cards';
import { formatPlacementsShort } from '../engine/notation';
import type {
  BotDecision,
  FLMode,
  NumPlayers,
  PlayerId,
  RowId,
} from '../engine/types';
import { ROW_CAPACITY } from '../engine/types';
import {
  applyRowCard,
  createEmptySolverState,
  createRandomSolverSpot,
  formatQuickBoardText,
  parseQuickBoardText,
  removeCardFromBoard,
  validateAndBuildSolverObservation,
  type SolverBoardState,
} from '../utils/boardSolver';
import { haptics } from '../utils/haptics';
import { BotCancelledError, botClient } from '../worker/botClient';
import { PlayingCard } from './PlayingCard';

interface BoardSolverProps {
  numPlayers: NumPlayers;
  flMode: FLMode;
  jokers: boolean;
  fourColor: boolean;
  onNumPlayersChange: (n: NumPlayers) => void;
  onFLModeChange: (f: FLMode) => void;
}

type TargetZone =
  | { kind: 'hero'; row: RowId }
  | { kind: 'dealt' }
  | { kind: 'discards' }
  | { kind: 'opp'; oppIdx: 0 | 1; row: RowId };

type ActiveSeat = 'hero' | 'opp0' | 'opp1';

function targetEquals(a: TargetZone, b: TargetZone): boolean {
  if (a.kind !== b.kind) return false;
  if (a.kind === 'hero' && b.kind === 'hero') return a.row === b.row;
  if (a.kind === 'opp' && b.kind === 'opp') {
    return a.oppIdx === b.oppIdx && a.row === b.row;
  }
  return true;
}

const RANK_DESC_INDICES = [12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]; // A..2
const SUIT_ORDER = [3, 2, 1, 0]; // spades, hearts, diamonds, clubs

function suitColorClass(suit: number, fourColor: boolean): string {
  if (fourColor) {
    if (suit === 0) return 'text-emerald-400';
    if (suit === 1) return 'text-sky-400';
    if (suit === 2) return 'text-rose-400';
    return 'text-zinc-100';
  }
  return suit === 1 || suit === 2 ? 'text-rose-400' : 'text-zinc-100';
}

export const BoardSolver: React.FC<BoardSolverProps> = ({
  numPlayers,
  flMode,
  jokers,
  fourColor,
  onNumPlayersChange,
  onFLModeChange,
}) => {
  const [solverState, setSolverState] = useState<SolverBoardState>(() =>
    createRandomSolverSpot(numPlayers, flMode, 20261207, jokers),
  );
  const [activeSeat, setActiveSeat] = useState<ActiveSeat>('hero');
  const [target, setTarget] = useState<TargetZone>({ kind: 'dealt' });
  const [pickerOpen, setPickerOpen] = useState(false);
  const [pickerSuit, setPickerSuit] = useState<number>(3);
  const [desktopRightTab, setDesktopRightTab] = useState<'picker' | 'results'>(
    'picker',
  );
  const [decision, setDecision] = useState<BotDecision | null>(null);
  const [selectedCandIdx, setSelectedCandIdx] = useState(0);
  const [solving, setSolving] = useState(false);
  const [solveError, setSolveError] = useState<string | null>(null);
  const [showQuickText, setShowQuickText] = useState(false);
  const [quickText, setQuickText] = useState('');
  const [quickTextErr, setQuickTextErr] = useState<string | null>(null);
  const [copiedText, setCopiedText] = useState(false);

  React.useEffect(() => {
    if (numPlayers === 2) {
      setActiveSeat((prev) => (prev === 'opp1' ? 'hero' : prev));
      setTarget((prev) =>
        prev.kind === 'opp' && prev.oppIdx === 1 ? { kind: 'dealt' } : prev,
      );
    }
    setSolverState((prev) => {
      if (prev.numPlayers === numPlayers && prev.flMode === flMode && prev.jokers === jokers) return prev;
      setDecision(null);
      setSolveError(null);
      if (prev.jokers !== jokers) {
        return createRandomSolverSpot(
          numPlayers,
          flMode,
          (Date.now() ^ Math.floor(Math.random() * 1e6)) >>> 0,
          jokers,
        );
      }
      return {
        ...prev,
        numPlayers,
        flMode,
        jokers,
        button: (prev.button % numPlayers) as PlayerId,
      };
    });
  }, [numPlayers, flMode, jokers]);

  const effectiveSeat: ActiveSeat =
    solverState.numPlayers === 2 && activeSeat === 'opp1' ? 'hero' : activeSeat;

  const validation = useMemo(
    () => validateAndBuildSolverObservation(solverState),
    [solverState],
  );

  const cardOwnerMap = useMemo(() => {
    const map = new Map<Card, string>();
    for (const c of solverState.heroBoard.top) map.set(c, 'HT');
    for (const c of solverState.heroBoard.mid) map.set(c, 'HM');
    for (const c of solverState.heroBoard.bot) map.set(c, 'HB');
    for (const c of solverState.dealtCards) map.set(c, 'D');
    for (const c of solverState.heroDiscards) map.set(c, 'X');
    for (let i = 0; i < solverState.numPlayers - 1; i++) {
      const opp = solverState.opponents[i];
      if (!opp.inFL) {
        const pfx = `O${i + 1}`;
        for (const c of opp.board.top) map.set(c, `${pfx}T`);
        for (const c of opp.board.mid) map.set(c, `${pfx}M`);
        for (const c of opp.board.bot) map.set(c, `${pfx}B`);
      }
    }
    return map;
  }, [solverState]);

  const updateState = (updater: (prev: SolverBoardState) => SolverBoardState) => {
    botClient.cancelPending();
    setSolving(false);
    setDecision(null);
    setSelectedCandIdx(0);
    setSolveError(null);
    setSolverState(updater);
  };

  const removeCardEverywhere = (
    prev: SolverBoardState,
    card: Card,
  ): SolverBoardState => ({
    ...prev,
    heroBoard: removeCardFromBoard(prev.heroBoard, card),
    heroDiscards: prev.heroDiscards.filter((c) => c !== card),
    dealtCards: prev.dealtCards.filter((c) => c !== card),
    opponents: [
      { ...prev.opponents[0], board: removeCardFromBoard(prev.opponents[0].board, card) },
      { ...prev.opponents[1], board: removeCardFromBoard(prev.opponents[1].board, card) },
    ],
  });

  const handlePickerCardClick = (card: Card) => {
    haptics.cardSnap();
    const owner = cardOwnerMap.get(card);
    if (owner) {
      updateState((prev) => removeCardEverywhere(prev, card));
      return;
    }

    let nextTarget: TargetZone | null = null;
    if (target.kind === 'hero') {
      const cap = ROW_CAPACITY[target.row];
      const curLen =
        target.row === 0
          ? solverState.heroBoard.top.length
          : target.row === 1
            ? solverState.heroBoard.mid.length
            : solverState.heroBoard.bot.length;
      if (curLen < cap && curLen + 1 >= cap) {
        if (target.row === 0) nextTarget = { kind: 'hero', row: 1 };
        else if (target.row === 1) nextTarget = { kind: 'hero', row: 2 };
        else nextTarget = { kind: 'dealt' };
      }
    } else if (target.kind === 'opp') {
      const opp = solverState.opponents[target.oppIdx];
      const cap = ROW_CAPACITY[target.row];
      const curLen =
        target.row === 0
          ? opp.board.top.length
          : target.row === 1
            ? opp.board.mid.length
            : opp.board.bot.length;
      if (curLen < cap && curLen + 1 >= cap) {
        if (target.row === 0) nextTarget = { kind: 'opp', oppIdx: target.oppIdx, row: 1 };
        else if (target.row === 1) nextTarget = { kind: 'opp', oppIdx: target.oppIdx, row: 2 };
      }
    }

    updateState((prev) => {
      if (target.kind === 'hero') {
        const cap = ROW_CAPACITY[target.row];
        const curLen =
          target.row === 0
            ? prev.heroBoard.top.length
            : target.row === 1
              ? prev.heroBoard.mid.length
              : prev.heroBoard.bot.length;
        if (curLen >= cap) return prev;
        const nextBoard = applyRowCard(prev.heroBoard, target.row, card);
        return { ...prev, heroInFL: false, heroBoard: nextBoard };
      }

      if (target.kind === 'dealt') {
        const maxDealt = prev.heroInFL
          ? 17
          : prev.heroBoard.top.length +
                prev.heroBoard.mid.length +
                prev.heroBoard.bot.length ===
              0
            ? 5
            : 3;
        if (prev.dealtCards.length >= maxDealt) return prev;
        return { ...prev, dealtCards: [...prev.dealtCards, card] };
      }

      if (target.kind === 'discards') {
        if (prev.heroDiscards.length >= 4) return prev;
        return { ...prev, heroDiscards: [...prev.heroDiscards, card] };
      }

      const oppIdx = target.oppIdx;
      const opp = prev.opponents[oppIdx];
      const cap = ROW_CAPACITY[target.row];
      const curLen =
        target.row === 0
          ? opp.board.top.length
          : target.row === 1
            ? opp.board.mid.length
            : opp.board.bot.length;
      if (curLen >= cap) return prev;
      const nextOppBoard = applyRowCard(opp.board, target.row, card);
      const nextOpps: [
        SolverBoardState['opponents'][0],
        SolverBoardState['opponents'][1],
      ] = [{ ...prev.opponents[0] }, { ...prev.opponents[1] }];
      nextOpps[oppIdx] = { ...opp, inFL: false, board: nextOppBoard };
      return { ...prev, opponents: nextOpps };
    });

    if (nextTarget) {
      setTarget(nextTarget);
    }
  };

  const openPickerFor = (zone: TargetZone) => {
    haptics.tap();
    setTarget(zone);
    setDesktopRightTab('picker');
    setPickerOpen(true);
  };

  const selectZoneDesktop = (zone: TargetZone) => {
    haptics.tap();
    setTarget(zone);
    setDesktopRightTab('picker');
  };

  const handleSolve = async (tier: 'fast' | 'shark' | 'alphaofc' | 'deep') => {
    if (!validation.ok) return;
    haptics.tap();
    botClient.cancelPending();
    setSolving(true);
    setSolveError(null);
    setSelectedCandIdx(0);
    try {
      const dec = await botClient.analyzePosition(
        validation.obs,
        tier,
        (Date.now() ^ 0x517cc1b7) >>> 0,
      );
      setDecision(dec);
      setActiveSeat('hero');
      setDesktopRightTab('results');
      setPickerOpen(false);
      haptics.confirm();
    } catch (err) {
      if (!(err instanceof BotCancelledError)) {
        setSolveError(err instanceof Error ? err.message : 'Solve failed');
        haptics.error();
      }
    } finally {
      setSolving(false);
    }
  };

  const activeCand = decision?.candidates[selectedCandIdx] ?? null;

  const previewByRow: [Card[], Card[], Card[]] = useMemo(() => {
    if (!decision) return [[], [], []];
    if (decision.fantasylandMove) {
      return [
        decision.fantasylandMove.top,
        decision.fantasylandMove.mid,
        decision.fantasylandMove.bot,
      ];
    }
    const cand = decision.candidates[selectedCandIdx];
    if (!cand) return [[], [], []];
    const r: [Card[], Card[], Card[]] = [[], [], []];
    for (const pl of cand.move.placements) {
      r[pl.row].push(pl.card);
    }
    return r;
  }, [decision, selectedCandIdx]);

  const previewDiscard: Card | null =
    decision && !decision.fantasylandMove
      ? (decision.candidates[selectedCandIdx]?.move.discard ?? null)
      : null;

  const handleApplyAndNextStreet = () => {
    if (!decision || decision.fantasylandMove) return;
    const cand = decision.candidates[selectedCandIdx];
    if (!cand) return;
    haptics.confirm();
    updateState((prev) => {
      let hb = prev.heroBoard;
      for (const pl of cand.move.placements) {
        hb = applyRowCard(hb, pl.row, pl.card);
      }
      const nextDiscards =
        cand.move.discard !== null
          ? [...prev.heroDiscards, cand.move.discard]
          : prev.heroDiscards.slice();
      return {
        ...prev,
        heroBoard: hb,
        heroDiscards: nextDiscards,
        dealtCards: [],
      };
    });
    setTarget({ kind: 'dealt' });
    setDesktopRightTab('picker');
  };

  const heroBoardCount =
    solverState.heroBoard.top.length +
    solverState.heroBoard.mid.length +
    solverState.heroBoard.bot.length;
  const maxDealt = solverState.heroInFL ? 17 : heroBoardCount === 0 ? 5 : 3;

  const oppCount = (idx: 0 | 1) => {
    const opp = solverState.opponents[idx];
    if (opp.inFL) return opp.flCardCount;
    return opp.board.top.length + opp.board.mid.length + opp.board.bot.length;
  };

  const targetSummaryText = useMemo(() => {
    if (target.kind === 'hero') {
      const name = target.row === 0 ? 'Top' : target.row === 1 ? 'Mid' : 'Bot';
      const arr =
        target.row === 0
          ? solverState.heroBoard.top
          : target.row === 1
            ? solverState.heroBoard.mid
            : solverState.heroBoard.bot;
      return `Hero ${name} · ${arr.length}/${ROW_CAPACITY[target.row]}`;
    }
    if (target.kind === 'dealt') {
      return `Dealt · ${solverState.dealtCards.length}/${maxDealt}`;
    }
    if (target.kind === 'discards') {
      return `Muck · ${solverState.heroDiscards.length}/4`;
    }
    const opp = solverState.opponents[target.oppIdx];
    const name = target.row === 0 ? 'Top' : target.row === 1 ? 'Mid' : 'Bot';
    const arr =
      target.row === 0
        ? opp.board.top
        : target.row === 1
          ? opp.board.mid
          : opp.board.bot;
    return `Opp ${target.oppIdx + 1} ${name} · ${arr.length}/${ROW_CAPACITY[target.row]}`;
  }, [target, solverState, maxDealt]);

  const pickerZones: Array<{ label: string; zone: TargetZone }> =
    target.kind === 'opp'
      ? [
          { label: 'Top', zone: { kind: 'opp', oppIdx: target.oppIdx, row: 0 } },
          { label: 'Mid', zone: { kind: 'opp', oppIdx: target.oppIdx, row: 1 } },
          { label: 'Bot', zone: { kind: 'opp', oppIdx: target.oppIdx, row: 2 } },
        ]
      : solverState.heroInFL
        ? [
            { label: 'Dealt', zone: { kind: 'dealt' } },
            { label: 'Muck', zone: { kind: 'discards' } },
          ]
        : [
            { label: 'Top', zone: { kind: 'hero', row: 0 } },
            { label: 'Mid', zone: { kind: 'hero', row: 1 } },
            { label: 'Bot', zone: { kind: 'hero', row: 2 } },
            { label: 'Dealt', zone: { kind: 'dealt' } },
            { label: 'Muck', zone: { kind: 'discards' } },
          ];

  const renderCardPickerGrid = () => (
    <div className="space-y-2.5">
      {/* Quick Zone Pills */}
      <div className="flex items-center gap-1.5">
        {pickerZones.map((pz) => {
          const active = targetEquals(target, pz.zone);
          return (
            <button
              key={pz.label}
              type="button"
              onClick={() => {
                haptics.tap();
                setTarget(pz.zone);
              }}
              className={`flex-1 h-9 rounded-lg border text-xs font-bold transition cursor-pointer ${
                active
                  ? 'border-[#f5c430]/75 bg-[#f5c430]/18 text-[#f5c430]'
                  : 'border-white/[0.08] bg-[#252a36] text-zinc-400 hover:text-zinc-200'
              }`}
            >
              {pz.label}
            </button>
          );
        })}
      </div>

      {/* 4 Big Suit Tabs */}
      <div className="grid grid-cols-4 gap-2">
        {SUIT_ORDER.map((suit) => {
          const active = pickerSuit === suit;
          return (
            <button
              key={suit}
              type="button"
              onClick={() => {
                haptics.tap();
                setPickerSuit(suit);
              }}
              className={`h-11 rounded-xl border text-xl font-bold transition cursor-pointer ${suitColorClass(
                suit,
                fourColor,
              )} ${
                active
                  ? 'border-[#f5c430]/80 bg-[#f5c430]/18 ring-1 ring-[#f5c430]/40'
                  : 'border-white/[0.08] bg-[#252a36] hover:bg-[#2d3342]'
              }`}
            >
              {SUIT_SYMBOLS[suit]}
            </button>
          );
        })}
      </div>

      {solverState.jokers && (
        <div className="grid grid-cols-2 gap-2">
          {([
            [JOKER_BLACK, 'Black Joker'],
            [JOKER_RED, 'Red Joker'],
          ] as const).map(([card, label]) => {
            const owner = cardOwnerMap.get(card);
            return (
              <button
                key={card}
                type="button"
                onClick={() => handlePickerCardClick(card)}
                aria-label={`${owner ? 'Remove' : 'Add'} ${label}`}
                className={`h-12 rounded-xl border flex items-center justify-center gap-2 text-xs font-bold transition cursor-pointer ${owner ? 'border-white/[0.05] bg-black/50 text-zinc-500' : 'border-white/[0.12] bg-[#252a36] text-white hover:border-[#f5c430]/70 hover:bg-[#2e3545] active:scale-95'}`}
              >
                <span className={card === JOKER_BLACK ? 'text-zinc-100' : 'text-rose-400'}>J ★</span>
                <span>{label}</span>
                {owner && <span className="text-[#f5c430]">{owner}</span>}
              </button>
            );
          })}
        </div>
      )}

      {/* 5-Column Giant Rank Buttons for Selected Suit */}
      <div className="grid grid-cols-5 gap-2">
        {RANK_DESC_INDICES.map((ri) => {
          const card = (ri << 2) | pickerSuit;
          const owner = cardOwnerMap.get(card);
          const rChar = RANK_CHARS[ri] === 'T' ? '10' : RANK_CHARS[ri];
          return (
            <button
              key={card}
              type="button"
              onClick={() => handlePickerCardClick(card)}
              className={`relative h-12 rounded-xl border flex flex-col items-center justify-center transition cursor-pointer select-none ${
                owner
                  ? 'border-white/[0.05] bg-black/50 opacity-45 hover:opacity-75'
                  : 'border-white/[0.12] bg-[#252a36] hover:border-[#f5c430]/70 hover:bg-[#2e3545] active:scale-95'
              }`}
            >
              <span
                className={`text-lg font-extrabold leading-none ${suitColorClass(
                  pickerSuit,
                  fourColor,
                )}`}
              >
                {rChar}
              </span>
              <span
                className={`text-xs leading-none mt-0.5 ${suitColorClass(
                  pickerSuit,
                  fourColor,
                )}`}
              >
                {SUIT_SYMBOLS[pickerSuit]}
              </span>
              {owner && (
                <span className="absolute -top-1.5 -right-1 rounded bg-[#13161c] px-1 text-[11px] font-bold text-[#f5c430] border border-white/[0.12] leading-tight">
                  {owner}
                </span>
              )}
            </button>
          );
        })}
      </div>
    </div>
  );

  const renderOppBoardRows = (
    oppIdx: 0 | 1,
    cardSize: 'opp' | 'hero',
    onRowTap: (row: RowId) => void,
  ) => {
    const opp = solverState.opponents[oppIdx];
    const rows: Array<{ id: RowId; label: string; cap: number; cards: Card[] }> = [
      { id: 0, label: 'Top', cap: 3, cards: opp.board.top },
      { id: 1, label: 'Mid', cap: 5, cards: opp.board.mid },
      { id: 2, label: 'Bot', cap: 5, cards: opp.board.bot },
    ];
    const slotCls = cardSize === 'hero' ? 'card-hero' : 'card-opp';
    return (
      <div className="space-y-1">
        {rows.map((r) => {
          const z: TargetZone = { kind: 'opp', oppIdx, row: r.id };
          const active = targetEquals(target, z);
          return (
            <div
              key={r.id}
              onClick={() => onRowTap(r.id)}
              className={`flex items-center gap-2 rounded-xl px-1.5 py-0.5 cursor-pointer transition ${
                active
                  ? 'bg-[#f5c430]/12 ring-1 ring-[#f5c430]/70'
                  : 'hover:bg-white/[0.03]'
              }`}
            >
              <span className="w-7 text-xs font-semibold text-zinc-500 shrink-0 text-right">
                {r.label}
              </span>
              <div
                className={`flex-1 grid grid-cols-5 ${
                  cardSize === 'hero' ? 'gap-1.5 max-w-[340px]' : 'gap-1 max-w-[230px]'
                }`}
              >
                {Array.from({ length: r.cap }).map((_, idx) => {
                  const colStartCls = r.cap === 3 && idx === 0 ? 'col-start-2' : '';
                  const c = r.cards[idx];
                  if (c === undefined) {
                    return (
                      <div
                        key={`oe-${idx}`}
                        className={`${colStartCls} ${slotCls} border border-dashed border-white/[0.15] bg-black/20`}
                      />
                    );
                  }
                  return (
                    <div
                      key={`opp-${oppIdx}-${r.id}-${c}`}
                      className={`${colStartCls} flex justify-center`}
                    >
                      <PlayingCard
                        card={c}
                        size={cardSize}
                        fourColor={fourColor}
                        noAnimate
                        onClick={(e) => {
                          e.stopPropagation();
                          haptics.cardSnap();
                          updateState((prev) => removeCardEverywhere(prev, c));
                        }}
                        title="Tap to remove card"
                      />
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
    );
  };

  const renderHeroBoardRows = (onRowTap: (row: RowId) => void) => {
    const heroRows: Array<{ id: RowId; label: string; cap: number; cards: Card[] }> = [
      { id: 0, label: 'Top', cap: 3, cards: solverState.heroBoard.top },
      { id: 1, label: 'Mid', cap: 5, cards: solverState.heroBoard.mid },
      { id: 2, label: 'Bot', cap: 5, cards: solverState.heroBoard.bot },
    ];
    return (
      <div className="space-y-1">
        {heroRows.map((r) => {
          const z: TargetZone = { kind: 'hero', row: r.id };
          const active = targetEquals(target, z);
          const preview = previewByRow[r.id];
          return (
            <div
              key={r.id}
              onClick={() => onRowTap(r.id)}
              className={`flex items-center gap-2 rounded-xl px-1.5 py-0.5 cursor-pointer transition ${
                active
                  ? 'bg-[#f5c430]/12 ring-1 ring-[#f5c430]/70'
                  : 'hover:bg-white/[0.03]'
              }`}
            >
              <span className="w-7 text-xs font-semibold text-zinc-500 shrink-0 text-right">
                {r.label}
              </span>
              <div className="flex-1 grid grid-cols-5 gap-1.5 max-w-[340px] lg:max-w-[400px]">
                {Array.from({ length: r.cap }).map((_, idx) => {
                  const colStartCls = r.cap === 3 && idx === 0 ? 'col-start-2' : '';
                  const committedCard = r.cards[idx];
                  if (committedCard !== undefined) {
                    return (
                      <div
                        key={`hb-${r.id}-${committedCard}`}
                        className={`${colStartCls} flex justify-center`}
                      >
                        <PlayingCard
                          card={committedCard}
                          size="hero"
                          fourColor={fourColor}
                          noAnimate
                          onClick={(e) => {
                            e.stopPropagation();
                            haptics.cardSnap();
                            updateState((prev) =>
                              removeCardEverywhere(prev, committedCard),
                            );
                          }}
                          title="Tap to remove"
                        />
                      </div>
                    );
                  }
                  const pIdx = idx - r.cards.length;
                  const prevCard = preview[pIdx];
                  if (prevCard !== undefined) {
                    return (
                      <div
                        key={`pv-${r.id}-${prevCard}`}
                        className={`${colStartCls} flex justify-center`}
                      >
                        <PlayingCard
                          card={prevCard}
                          size="hero"
                          fourColor={fourColor}
                          isDraft
                          noAnimate
                        />
                      </div>
                    );
                  }
                  return (
                    <div
                      key={`he-${r.id}-${idx}`}
                      className={`${colStartCls} card-hero border border-dashed border-white/[0.15] bg-[#181c24]/60`}
                    />
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
    );
  };

  const renderDesktopOppPanel = (oppIdx: 0 | 1) => {
    const opp = solverState.opponents[oppIdx];
    const seat = (oppIdx + 1) as PlayerId;
    const isBtn = solverState.button === seat;
    return (
      <div
        key={oppIdx}
        className="rounded-2xl border border-white/[0.07] bg-[#1c2029] p-2.5 space-y-1.5"
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-bold text-white">
            <span>{solverState.numPlayers === 3 ? `Opp ${oppIdx + 1}` : 'Opponent'}</span>
            {isBtn && (
              <span className="inline-flex h-4 w-4 items-center justify-center rounded-full bg-white text-[10px] font-black text-[#13161c]">
                D
              </span>
            )}
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => {
                haptics.tap();
                updateState((prev) => {
                  const nextOpps: [
                    SolverBoardState['opponents'][0],
                    SolverBoardState['opponents'][1],
                  ] = [{ ...prev.opponents[0] }, { ...prev.opponents[1] }];
                  nextOpps[oppIdx] = {
                    ...opp,
                    inFL: !opp.inFL,
                    board: !opp.inFL ? { top: [], mid: [], bot: [] } : opp.board,
                  };
                  return { ...prev, opponents: nextOpps };
                });
              }}
              className={`h-8 rounded-lg border px-2.5 text-xs font-semibold transition cursor-pointer ${
                opp.inFL
                  ? 'border-[#f5c430]/60 bg-[#f5c430]/18 text-[#f5c430]'
                  : 'border-white/[0.08] bg-[#252a36] text-zinc-400 hover:text-zinc-200'
              }`}
            >
              FL
            </button>
            {opp.inFL && (
              <select
                value={opp.flCardCount}
                onChange={(e) => {
                  const cnt = Number(e.target.value);
                  updateState((prev) => {
                    const nextOpps: [
                      SolverBoardState['opponents'][0],
                      SolverBoardState['opponents'][1],
                    ] = [{ ...prev.opponents[0] }, { ...prev.opponents[1] }];
                    nextOpps[oppIdx] = { ...opp, flCardCount: cnt };
                    return { ...prev, opponents: nextOpps };
                  });
                }}
                className="h-8 rounded-lg border border-white/[0.1] bg-[#252a36] px-2 text-xs text-white outline-none"
              >
                {[13, 14, 15, 16, 17].map((n) => (
                  <option key={n} value={n}>
                    {n} cards
                  </option>
                ))}
              </select>
            )}
          </div>
        </div>

        {opp.inFL ? (
          <div className="rounded-xl border border-[#f5c430]/40 bg-[#f5c430]/[0.08] px-3 py-4 text-xs font-semibold text-[#f5c430] text-center">
            Opponent in Fantasyland ({opp.flCardCount} hidden cards)
          </div>
        ) : (
          renderOppBoardRows(oppIdx, 'opp', (row) =>
            selectZoneDesktop({ kind: 'opp', oppIdx, row }),
          )
        )}
      </div>
    );
  };

  const btnLabel =
    solverState.button === 0 ? 'Btn: You' : solverState.button === 1 ? 'Btn: O1' : 'Btn: O2';
  const bestEv = decision?.candidates[0]?.ev ?? decision?.ev ?? 0;

  return (
    <main className="flex-1 min-h-0 mx-auto w-full max-w-7xl safe-px pt-2 pb-[calc(1rem+env(safe-area-inset-bottom))] lg:py-3 flex flex-col gap-2.5 overflow-hidden">
      <div className="flex-1 min-h-0 flex flex-col lg:flex-row gap-3.5 overflow-hidden">
        {/* Left / Mobile Full View */}
        <section className="flex-1 min-h-0 h-full flex flex-col justify-between gap-1.5 sm:gap-2 overflow-hidden">
          {/* Top Control Strip */}
          <div className="shrink-0 flex flex-wrap items-center justify-between gap-1.5">
            <div className="flex items-center gap-1.5 min-w-0">
              <div className="h-9 flex items-center rounded-xl border border-white/[0.08] bg-[#1c2029] p-0.5 text-xs shrink-0">
                {([2, 3] as const).map((n) => (
                  <button
                    key={n}
                    type="button"
                    onClick={() => {
                      haptics.tap();
                      if (n === 2 && activeSeat === 'opp1') setActiveSeat('hero');
                      onNumPlayersChange(n);
                      updateState((prev) => ({
                        ...prev,
                        numPlayers: n,
                        button: (prev.button % n) as PlayerId,
                      }));
                    }}
                    className={`h-full rounded-lg px-2.5 font-bold cursor-pointer transition ${
                      solverState.numPlayers === n
                        ? 'bg-[#f5c430] text-[#13161c]'
                        : 'text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    {n}P
                  </button>
                ))}
              </div>

              <div className="hidden md:flex h-9 items-center rounded-xl border border-white/[0.08] bg-[#1c2029] p-0.5 text-xs shrink-0">
                {(
                  [
                    ['progressive', 'Prog'],
                    ['standard', 'Std'],
                  ] as const
                ).map(([m, label]) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => {
                      haptics.tap();
                      onFLModeChange(m);
                      updateState((prev) => ({ ...prev, flMode: m }));
                    }}
                    className={`h-full rounded-lg px-2.5 font-semibold cursor-pointer transition ${
                      solverState.flMode === m
                        ? 'bg-white/[0.12] text-white'
                        : 'text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>

              <button
                type="button"
                onClick={() => {
                  haptics.tap();
                  updateState((prev) => ({
                    ...prev,
                    button: ((prev.button + 1) % prev.numPlayers) as PlayerId,
                  }));
                }}
                className="h-9 rounded-xl border border-white/[0.08] bg-[#1c2029] px-2.5 text-xs font-semibold text-white cursor-pointer shrink-0 tabular-nums"
              >
                {btnLabel}
              </button>

              <button
                type="button"
                onClick={() => {
                  haptics.tap();
                  setActiveSeat('hero');
                  updateState((prev) => ({
                    ...prev,
                    heroInFL: !prev.heroInFL,
                    heroBoard: !prev.heroInFL
                      ? { top: [], mid: [], bot: [] }
                      : prev.heroBoard,
                    heroDiscards: !prev.heroInFL ? [] : prev.heroDiscards,
                  }));
                  setTarget({ kind: 'dealt' });
                }}
                className={`h-9 inline-flex items-center gap-1 rounded-xl border px-2.5 text-xs font-bold cursor-pointer shrink-0 transition ${
                  solverState.heroInFL
                    ? 'border-[#f5c430] bg-[#f5c430]/18 text-[#f5c430]'
                    : 'border-white/[0.08] bg-[#1c2029] text-zinc-300 hover:bg-[#252a36]'
                }`}
              >
                <Sparkles className="h-3.5 w-3.5" />
                FL
              </button>
            </div>

            <div className="flex items-center gap-1.5 shrink-0">
              <button
                type="button"
                onClick={() => {
                  haptics.tap();
                  const nextSpot = createRandomSolverSpot(
                    solverState.numPlayers,
                    solverState.flMode,
                    (Date.now() ^ Math.floor(Math.random() * 1e6)) >>> 0,
                    solverState.jokers,
                  );
                  updateState(() => nextSpot);
                  setTarget({ kind: 'dealt' });
                  setDesktopRightTab('picker');
                }}
                className="h-9 inline-flex items-center gap-1.5 rounded-xl border border-white/[0.08] bg-[#1c2029] px-2.5 text-xs font-semibold text-zinc-200 hover:bg-[#252a36] cursor-pointer"
                title="Random Spot"
                aria-label="Random Spot"
              >
                <Dices className="h-4 w-4" />
                <span className="hidden sm:inline">Random</span>
              </button>

              <button
                type="button"
                onClick={() => {
                  haptics.tap();
                  updateState(() =>
                    createEmptySolverState(solverState.numPlayers, solverState.flMode, solverState.jokers),
                  );
                  setTarget({ kind: 'dealt' });
                  setDesktopRightTab('picker');
                }}
                className="h-9 inline-flex items-center gap-1.5 rounded-xl border border-white/[0.08] bg-[#1c2029] px-2.5 text-xs font-semibold text-zinc-300 hover:bg-[#252a36] cursor-pointer"
                title="Clear Board"
                aria-label="Clear Board"
              >
                <Eraser className="h-4 w-4" />
                <span className="hidden sm:inline">Clear</span>
              </button>

              <button
                type="button"
                onClick={() => {
                  haptics.tap();
                  setQuickText(formatQuickBoardText(solverState));
                  setQuickTextErr(null);
                  setCopiedText(false);
                  setShowQuickText(true);
                }}
                className="h-9 inline-flex items-center gap-1.5 rounded-xl border border-white/[0.08] bg-[#1c2029] px-2.5 text-xs font-semibold text-zinc-300 hover:bg-[#252a36] cursor-pointer"
                title="Import or export board notation"
                aria-label="Quick Board Text"
              >
                <Terminal className="h-4 w-4" />
                <span className="hidden sm:inline">Text</span>
              </button>
            </div>
          </div>

          {/* MOBILE VIEW */}
          <div className="lg:hidden flex-1 min-h-0 flex flex-col justify-between gap-1.5 overflow-hidden">
            {/* Seat Switcher */}
            <div
              className={`shrink-0 grid gap-1.5 ${
                solverState.numPlayers === 3 ? 'grid-cols-3' : 'grid-cols-2'
              }`}
            >
              {(
                [
                  { id: 'hero' as const, label: 'Hero', cnt: solverState.heroInFL ? solverState.dealtCards.length : heroBoardCount, seat: 0 as PlayerId, inFL: solverState.heroInFL },
                  { id: 'opp0' as const, label: solverState.numPlayers === 3 ? 'Opp 1' : 'Opponent', cnt: oppCount(0), seat: 1 as PlayerId, inFL: solverState.opponents[0].inFL },
                  ...(solverState.numPlayers === 3
                    ? [{ id: 'opp1' as const, label: 'Opp 2', cnt: oppCount(1), seat: 2 as PlayerId, inFL: solverState.opponents[1].inFL }]
                    : []),
                ]
              ).map((tab) => {
                const active = effectiveSeat === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => {
                      haptics.tap();
                      setActiveSeat(tab.id);
                    }}
                    className={`h-9 rounded-xl border px-2 text-xs font-bold flex items-center justify-center gap-1.5 transition cursor-pointer tabular-nums ${
                      active
                        ? 'border-[#f5c430]/75 bg-[#f5c430]/18 text-white'
                        : 'border-white/[0.07] bg-[#1c2029] text-zinc-400'
                    }`}
                  >
                    <span>
                      {tab.label} ({tab.cnt})
                    </span>
                    {solverState.button === tab.seat && (
                      <span className="inline-flex h-4 w-4 items-center justify-center rounded-full bg-white text-[10px] font-black text-[#13161c]">
                        D
                      </span>
                    )}
                    {tab.inFL && <span className="text-[#f5c430]">FL</span>}
                  </button>
                );
              })}
            </div>

            {/* Active Seat Board */}
            {effectiveSeat === 'hero' ? (
              <div className="flex-1 min-h-0 flex flex-col justify-start sm:justify-center gap-2 overflow-y-auto overscroll-contain py-0.5">
                {!solverState.heroInFL ? (
                  renderHeroBoardRows((row) =>
                    openPickerFor({ kind: 'hero', row }),
                  )
                ) : decision?.fantasylandMove ? (
                  <div className="rounded-2xl border border-[#f5c430]/45 bg-[#1c2029] p-3 space-y-1.5">
                    {([0, 1, 2] as const).map((rId) => (
                      <div key={rId} className="flex items-center gap-1.5">
                        <span className="w-4 text-xs font-bold text-zinc-400">
                          {rId === 0 ? 'T' : rId === 1 ? 'M' : 'B'}
                        </span>
                        <div className="flex gap-1">
                          {previewByRow[rId].map((c) => (
                            <PlayingCard
                              key={`mfl-${rId}-${c}`}
                              card={c}
                              size="sm"
                              fourColor={fourColor}
                              isDraft
                              noAnimate
                            />
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div
                    onClick={() => openPickerFor({ kind: 'dealt' })}
                    className="rounded-2xl border border-dashed border-[#f5c430]/45 bg-[#1c2029] px-4 py-6 text-center text-sm font-semibold text-[#f5c430] cursor-pointer"
                  >
                    Tap to add 13–17 Fantasyland cards
                  </div>
                )}

                {/* Dealt + Muck Strip */}
                {!(solverState.heroInFL && decision?.fantasylandMove) && (
                  <div className="rounded-2xl border border-white/[0.07] bg-[#1c2029] px-3 py-2 space-y-1.5">
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="font-bold text-zinc-300 tabular-nums">
                        Dealt ({solverState.dealtCards.length}/{maxDealt})
                      </span>
                      <button
                        type="button"
                        onClick={() => openPickerFor({ kind: 'discards' })}
                        className="h-8 inline-flex items-center gap-1.5 rounded-lg border border-white/[0.1] bg-[#252a36] px-2.5 text-xs font-semibold text-zinc-200 cursor-pointer"
                      >
                        <span>
                          Muck:{' '}
                          {solverState.heroDiscards.length > 0
                            ? solverState.heroDiscards.map(cardToDisplay).join(' ')
                            : 'None'}
                        </span>
                        <Plus className="h-3.5 w-3.5 text-[#f5c430]" />
                      </button>
                    </div>

                    <div
                      onClick={() => openPickerFor({ kind: 'dealt' })}
                      className="flex flex-wrap items-center gap-1.5 min-h-[54px] cursor-pointer"
                    >
                      {solverState.dealtCards.map((c) => (
                        <PlayingCard
                          key={`mdc-${c}`}
                          card={c}
                          size="sm"
                          fourColor={fourColor}
                          isAutoMuck={previewDiscard === c}
                          noAnimate
                          onClick={(e) => {
                            e.stopPropagation();
                            haptics.cardSnap();
                            updateState((prev) => removeCardEverywhere(prev, c));
                          }}
                        />
                      ))}
                      {solverState.dealtCards.length < maxDealt && (
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            openPickerFor({ kind: 'dealt' });
                          }}
                          aria-label="Add Dealt Card"
                          className="card-size-sm border border-dashed border-[#f5c430]/55 bg-[#252a36] inline-flex items-center justify-center text-[#f5c430] cursor-pointer"
                        >
                          <Plus className="h-5 w-5" />
                        </button>
                      )}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              (() => {
                const oppIdx: 0 | 1 = effectiveSeat === 'opp1' ? 1 : 0;
                const opp = solverState.opponents[oppIdx];
                return (
                  <div className="flex-1 min-h-0 flex flex-col justify-start sm:justify-center gap-2.5 overflow-y-auto overscroll-contain py-0.5">
                    <div className="rounded-2xl border border-white/[0.07] bg-[#1c2029] p-3 space-y-2.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-bold text-white">
                          {solverState.numPlayers === 3
                            ? `Opponent ${oppIdx + 1}`
                            : 'Opponent'}
                        </span>
                        <button
                          type="button"
                          onClick={() => {
                            haptics.tap();
                            updateState((prev) => {
                              const nextOpps: [
                                SolverBoardState['opponents'][0],
                                SolverBoardState['opponents'][1],
                              ] = [{ ...prev.opponents[0] }, { ...prev.opponents[1] }];
                              nextOpps[oppIdx] = {
                                ...opp,
                                inFL: !opp.inFL,
                                board: !opp.inFL
                                  ? { top: [], mid: [], bot: [] }
                                  : opp.board,
                              };
                              return { ...prev, opponents: nextOpps };
                            });
                          }}
                          className={`h-9 rounded-lg border px-3 text-xs font-bold transition cursor-pointer ${
                            opp.inFL
                              ? 'border-[#f5c430]/70 bg-[#f5c430]/18 text-[#f5c430]'
                              : 'border-white/[0.08] bg-[#252a36] text-zinc-200'
                          }`}
                        >
                          {opp.inFL ? 'Opponent In FL' : 'Set Opponent FL'}
                        </button>
                      </div>

                      {opp.inFL ? (
                        <div className="space-y-2.5 py-2">
                          <div className="text-xs text-zinc-400 text-center">
                            Hidden Fantasyland card count:
                          </div>
                          <div className="grid grid-cols-5 gap-1.5">
                            {[13, 14, 15, 16, 17].map((cnt) => (
                              <button
                                key={cnt}
                                type="button"
                                onClick={() => {
                                  haptics.tap();
                                  updateState((prev) => {
                                    const nextOpps: [
                                      SolverBoardState['opponents'][0],
                                      SolverBoardState['opponents'][1],
                                    ] = [
                                      { ...prev.opponents[0] },
                                      { ...prev.opponents[1] },
                                    ];
                                    nextOpps[oppIdx] = { ...opp, flCardCount: cnt };
                                    return { ...prev, opponents: nextOpps };
                                  });
                                }}
                                className={`h-10 rounded-xl border text-xs font-bold tabular-nums cursor-pointer ${
                                  opp.flCardCount === cnt
                                    ? 'border-[#f5c430] bg-[#f5c430]/20 text-[#f5c430]'
                                    : 'border-white/[0.08] bg-[#252a36] text-zinc-300'
                                }`}
                              >
                                {cnt}
                              </button>
                            ))}
                          </div>
                        </div>
                      ) : (
                        renderOppBoardRows(oppIdx, 'hero', (row) =>
                          openPickerFor({ kind: 'opp', oppIdx, row }),
                        )
                      )}
                    </div>
                  </div>
                );
              })()
            )}

            {/* Mobile Bottom Solve / Results Dock */}
            <div className="shrink-0 rounded-2xl border border-white/[0.07] bg-[#1c2029] px-3.5 py-3 space-y-2">
              {decision ? (
                decision.fantasylandMove ? (
                  <div className="space-y-2">
                    <div className="flex items-center justify-between text-xs tabular-nums">
                      <span className="font-bold text-[#f5c430]">
                        Optimal FL · EV{' '}
                        <span className="text-emerald-400">
                          {decision.ev >= 0 ? `+${decision.ev.toFixed(2)}` : decision.ev.toFixed(2)}
                        </span>
                      </span>
                      <span className="text-zinc-400">
                        Stay {(decision.flRate * 100).toFixed(0)}% · Roy +{decision.avgRoyalties.toFixed(0)}
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => openPickerFor({ kind: 'dealt' })}
                      className="w-full h-10 rounded-xl border border-white/[0.1] bg-[#252a36] text-xs font-bold text-white cursor-pointer"
                    >
                      Edit FL Cards
                    </button>
                  </div>
                ) : (
                  activeCand && (
                    <div className="space-y-2">
                      <div className="grid grid-cols-3 gap-1.5">
                        {decision.candidates.slice(0, 3).map((c, idx) => (
                          <button
                            key={idx}
                            type="button"
                            onClick={() => {
                              haptics.tap();
                              setSelectedCandIdx(idx);
                            }}
                            className={`h-9 rounded-xl border px-2 text-xs font-bold tabular-nums cursor-pointer ${
                              idx === selectedCandIdx
                                ? 'border-[#f5c430]/75 bg-[#f5c430]/18 text-[#f5c430]'
                                : 'border-white/[0.08] bg-[#252a36] text-zinc-300'
                            }`}
                          >
                            #{idx + 1} {c.ev >= 0 ? `+${c.ev.toFixed(1)}` : c.ev.toFixed(1)}
                          </button>
                        ))}
                      </div>

                      <div className="flex items-center justify-between gap-2 text-xs">
                        <span className="font-mono text-white truncate">
                          {formatPlacementsShort(
                            activeCand.move.placements,
                            activeCand.move.discard,
                          )}
                        </span>
                        <span className="shrink-0 text-zinc-400 tabular-nums">
                          Foul {(activeCand.foulRate * 100).toFixed(0)}% · FL{' '}
                          {(activeCand.flRate * 100).toFixed(0)}%
                        </span>
                      </div>

                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={handleApplyAndNextStreet}
                          className="flex-1 h-10 inline-flex items-center justify-center gap-1.5 rounded-xl bg-emerald-500 text-sm font-extrabold text-[#13161c] hover:bg-emerald-400 cursor-pointer"
                        >
                          <Check className="h-4 w-4 stroke-[2.5]" />
                          Apply &amp; Next Street
                        </button>
                        <button
                          type="button"
                          onClick={() => openPickerFor({ kind: 'dealt' })}
                          className="h-10 rounded-xl border border-white/[0.1] bg-[#252a36] px-4 text-xs font-bold text-white cursor-pointer"
                        >
                          Edit
                        </button>
                      </div>
                    </div>
                  )
                )
              ) : (
                <>
                  {solveError ? (
                    <div className="text-xs text-rose-400">{solveError}</div>
                  ) : (
                    <div
                      className={`text-xs font-medium tabular-nums truncate ${
                        validation.ok ? 'text-emerald-400' : 'text-zinc-400'
                      }`}
                    >
                      {validation.ok ? `Ready · ${validation.streetLabel}` : validation.error}
                    </div>
                  )}
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      disabled={!validation.ok || solving}
                      onClick={() => void handleSolve('alphaofc')}
                      className="flex-1 h-11 inline-flex items-center justify-center gap-1.5 rounded-xl bg-[#f5c430] text-sm font-extrabold text-[#13161c] hover:bg-[#fbcf48] disabled:opacity-40 transition cursor-pointer"
                    >
                      <Play className="h-4 w-4" />
                      {solving ? 'Solving…' : 'Solve Best Move'}
                    </button>
                    <button
                      type="button"
                      disabled={!validation.ok || solving}
                      onClick={() => void handleSolve('deep')}
                      className="h-11 rounded-xl border border-white/[0.1] bg-[#252a36] px-4 text-sm font-semibold text-white hover:bg-[#2d3342] disabled:opacity-40 cursor-pointer"
                    >
                      Deep 8s
                    </button>
                  </div>
                </>
              )}
            </div>
          </div>

          {/* DESKTOP VIEW: Opponents + Hero + Dealt/Muck */}
          <div className="hidden lg:flex flex-1 min-h-0 flex-col justify-between gap-2 overflow-y-auto overscroll-contain pr-0.5">
            <div
              className={`shrink-0 grid gap-2.5 ${
                solverState.numPlayers === 3 ? 'grid-cols-2' : 'grid-cols-1 max-w-md'
              }`}
            >
              {renderDesktopOppPanel(0)}
              {solverState.numPlayers === 3 && renderDesktopOppPanel(1)}
            </div>

            <div className="shrink-0 rounded-2xl border border-white/[0.07] bg-[#1c2029]/60 p-2.5 space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-xs font-bold text-white">
                  <span>Hero {solverState.heroInFL ? '(Fantasyland)' : ''}</span>
                  {solverState.button === 0 && (
                    <span className="inline-flex h-4 w-4 items-center justify-center rounded-full bg-white text-[10px] font-black text-[#13161c]">
                      D
                    </span>
                  )}
                </div>
                {activeCand ? (
                  <button
                    type="button"
                    onClick={handleApplyAndNextStreet}
                    className="h-8 inline-flex items-center gap-1 rounded-lg bg-emerald-500 px-3 text-xs font-extrabold text-[#13161c] hover:bg-emerald-400 cursor-pointer"
                  >
                    <Check className="h-3.5 w-3.5 stroke-[2.5]" />
                    Apply #{selectedCandIdx + 1}
                  </button>
                ) : (
                  <span
                    className={`text-xs font-semibold tabular-nums ${
                      validation.ok ? 'text-emerald-400' : 'text-amber-300'
                    }`}
                  >
                    {validation.ok ? validation.streetLabel : validation.error}
                  </span>
                )}
              </div>

              {!solverState.heroInFL ? (
                renderHeroBoardRows((row) =>
                  selectZoneDesktop({ kind: 'hero', row }),
                )
              ) : decision?.fantasylandMove ? (
                <div className="rounded-xl border border-[#f5c430]/45 bg-[#f5c430]/[0.07] p-2.5 space-y-1.5">
                  {([0, 1, 2] as const).map((rId) => (
                    <div key={rId} className="flex items-center gap-2">
                      <span className="w-4 text-xs font-bold text-zinc-400">
                        {rId === 0 ? 'T' : rId === 1 ? 'M' : 'B'}
                      </span>
                      <div className="flex gap-1.5">
                        {previewByRow[rId].map((c) => (
                          <PlayingCard
                            key={`fl-${rId}-${c}`}
                            card={c}
                            size="sm"
                            fourColor={fourColor}
                            isDraft
                            noAnimate
                          />
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="rounded-xl border border-dashed border-[#f5c430]/40 bg-[#f5c430]/[0.05] px-3 py-4 text-center text-xs font-medium text-[#f5c430]">
                  Place 13–17 cards into Dealt below to solve Fantasyland
                </div>
              )}
            </div>

            <div className="shrink-0 grid grid-cols-2 gap-2.5">
              <div
                onClick={() => selectZoneDesktop({ kind: 'dealt' })}
                className={`rounded-2xl border px-3 py-2 cursor-pointer transition ${
                  targetEquals(target, { kind: 'dealt' })
                    ? 'border-[#f5c430]/75 bg-[#f5c430]/[0.08]'
                    : 'border-white/[0.07] bg-[#1c2029]'
                }`}
              >
                <div className="text-xs font-bold text-zinc-300 tabular-nums mb-1.5">
                  Dealt ({solverState.dealtCards.length}/{maxDealt})
                </div>
                <div className="flex flex-wrap gap-1.5 min-h-[64px] items-center">
                  {solverState.dealtCards.map((c) => (
                    <PlayingCard
                      key={`dc-${c}`}
                      card={c}
                      size="sm"
                      fourColor={fourColor}
                      isAutoMuck={previewDiscard === c}
                      noAnimate
                      onClick={(e) => {
                        e.stopPropagation();
                        haptics.cardSnap();
                        updateState((prev) => removeCardEverywhere(prev, c));
                      }}
                    />
                  ))}
                  {solverState.dealtCards.length === 0 && (
                    <span className="text-xs text-zinc-500">Pick dealt cards →</span>
                  )}
                </div>
              </div>

              <div
                onClick={() => selectZoneDesktop({ kind: 'discards' })}
                className={`rounded-2xl border px-3 py-2 cursor-pointer transition ${
                  targetEquals(target, { kind: 'discards' })
                    ? 'border-[#f5c430]/75 bg-[#f5c430]/[0.08]'
                    : 'border-white/[0.07] bg-[#1c2029]'
                }`}
              >
                <div className="text-xs font-bold text-zinc-300 tabular-nums mb-1.5">
                  Muck ({solverState.heroDiscards.length})
                </div>
                <div className="flex flex-wrap gap-1.5 min-h-[64px] items-center">
                  {solverState.heroDiscards.map((c) => (
                    <PlayingCard
                      key={`xc-${c}`}
                      card={c}
                      size="sm"
                      fourColor={fourColor}
                      noAnimate
                      onClick={(e) => {
                        e.stopPropagation();
                        haptics.cardSnap();
                        updateState((prev) => removeCardEverywhere(prev, c));
                      }}
                    />
                  ))}
                  {solverState.heroDiscards.length === 0 && (
                    <span className="text-xs text-zinc-500">Optional hero mucks</span>
                  )}
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* DESKTOP RIGHT PANEL: Pick Cards | Results */}
        <aside className="hidden lg:flex w-[400px] xl:w-[430px] h-full shrink-0 rounded-2xl border border-white/[0.07] bg-[#1c2029] p-3.5 flex-col gap-3 overflow-hidden">
          <div className="shrink-0 flex items-center justify-between gap-2">
            <div className="flex h-9 rounded-xl bg-[#13161c] p-0.5 text-xs">
              <button
                type="button"
                onClick={() => {
                  haptics.tap();
                  setDesktopRightTab('picker');
                }}
                className={`rounded-lg px-3 font-bold transition cursor-pointer ${
                  desktopRightTab === 'picker'
                    ? 'bg-[#f5c430] text-[#13161c]'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                Pick Cards
              </button>
              <button
                type="button"
                onClick={() => {
                  haptics.tap();
                  setDesktopRightTab('results');
                }}
                className={`rounded-lg px-3 font-bold transition cursor-pointer ${
                  desktopRightTab === 'results'
                    ? 'bg-[#f5c430] text-[#13161c]'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                Results
              </button>
            </div>

            <span className="text-xs text-[#f5c430] font-semibold tabular-nums truncate">
              {desktopRightTab === 'picker'
                ? targetSummaryText
                : decision
                  ? `${decision.rolloutsRun} sims · ${Math.round(decision.elapsedMs)}ms`
                  : validation.ok
                    ? validation.streetLabel
                    : 'Setup'}
            </span>
          </div>

          <div className="shrink-0 flex items-center gap-2">
            <button
              type="button"
              disabled={!validation.ok || solving}
              onClick={() => void handleSolve('alphaofc')}
              className="flex-1 h-10 inline-flex items-center justify-center gap-1.5 rounded-xl bg-[#f5c430] px-3 text-xs sm:text-sm font-extrabold text-[#13161c] hover:bg-[#fbcf48] disabled:opacity-40 transition cursor-pointer"
            >
              <Play className="h-4 w-4" />
              {solving ? 'Solving…' : 'Best Move'}
            </button>
            <button
              type="button"
              disabled={!validation.ok || solving}
              onClick={() => void handleSolve('deep')}
              className="h-10 rounded-xl border border-white/[0.1] bg-[#252a36] px-3 text-xs font-semibold text-white hover:bg-[#2d3342] disabled:opacity-40 cursor-pointer"
              title="Run 8-second deep parallel search"
            >
              Deep 8s
            </button>
            <button
              type="button"
              disabled={!validation.ok || solving}
              onClick={() => void handleSolve('fast')}
              className="h-10 rounded-xl border border-white/[0.1] bg-[#252a36] px-3 text-xs font-semibold text-zinc-200 hover:bg-[#2d3342] disabled:opacity-40 cursor-pointer"
              title="Instant 0-sim raw NN ranking"
            >
              NN
            </button>
          </div>

          {desktopRightTab === 'picker' ? (
            <div className="flex-1 min-h-0 flex flex-col justify-between gap-2 overflow-y-auto overscroll-contain">
              {renderCardPickerGrid()}
              <div className="shrink-0 flex items-center justify-between text-xs text-zinc-400 border-t border-white/[0.07] pt-2 tabular-nums">
                <span>Tap card to place or remove</span>
                <span>{(solverState.jokers ? 54 : 52) - cardOwnerMap.size} remaining</span>
              </div>
            </div>
          ) : (
            <div className="flex-1 min-h-0 flex flex-col justify-between gap-2 overflow-y-auto overscroll-contain">
              {!validation.ok && (
                <div className="rounded-xl border border-amber-500/35 bg-amber-500/10 p-3 text-xs text-amber-200">
                  {validation.error}
                </div>
              )}

              {solveError && (
                <div className="rounded-xl border border-rose-500/35 bg-rose-500/12 p-3 text-xs text-rose-300">
                  {solveError}
                </div>
              )}

              {decision ? (
                <div className="flex-1 min-h-0 flex flex-col justify-between gap-2 overflow-hidden">
                  <div className="space-y-2">
                    <div className="flex items-center justify-between text-xs text-zinc-400 tabular-nums border-b border-white/[0.07] pb-2">
                      <span className="inline-flex items-center gap-1.5">
                        <Cpu className="h-4 w-4 text-[#f5c430]" />
                        {decision.usedNeuralNet ? 'Neural Net Active' : 'Solver'}
                      </span>
                      <span>
                        {decision.rolloutsRun} sims · {Math.round(decision.elapsedMs)}ms
                      </span>
                    </div>

                    {decision.fantasylandMove ? (
                      <div className="rounded-xl border border-[#f5c430]/50 bg-[#f5c430]/[0.08] p-3 text-xs space-y-2">
                        <div className="flex items-center justify-between">
                          <span className="font-bold text-[#f5c430]">
                            Fantasyland Best
                          </span>
                          <span className="font-bold text-emerald-400 tabular-nums">
                            EV {decision.ev >= 0 ? `+${decision.ev.toFixed(2)}` : decision.ev.toFixed(2)}
                          </span>
                        </div>
                        <div className="font-mono text-xs text-zinc-100 leading-relaxed">
                          T:{decision.fantasylandMove.top.map(cardToDisplay).join(' ')} · M:
                          {decision.fantasylandMove.mid.map(cardToDisplay).join(' ')} · B:
                          {decision.fantasylandMove.bot.map(cardToDisplay).join(' ')}
                        </div>
                        {decision.fantasylandMove.discards.length > 0 && (
                          <div className="text-xs text-zinc-300">
                            Discard: {decision.fantasylandMove.discards.map(cardToDisplay).join(' ')}
                          </div>
                        )}
                        <div className="flex gap-3 text-xs text-zinc-400 tabular-nums">
                          <span>Stay FL {(decision.flRate * 100).toFixed(0)}%</span>
                          <span>Roy +{decision.avgRoyalties.toFixed(0)}</span>
                        </div>
                      </div>
                    ) : (
                      <div className="space-y-2">
                        {decision.candidates.slice(0, 3).map((cand, idx) => {
                          const selected = idx === selectedCandIdx;
                          const evLoss = bestEv - cand.ev;
                          return (
                            <button
                              key={idx}
                              type="button"
                              onClick={() => {
                                haptics.tap();
                                setSelectedCandIdx(idx);
                              }}
                              className={`w-full text-left rounded-xl border p-2.5 text-xs space-y-1 transition cursor-pointer ${
                                selected
                                  ? 'border-[#f5c430]/75 bg-[#f5c430]/[0.1]'
                                  : 'border-white/[0.08] bg-[#252a36] hover:bg-[#2c3240]'
                              }`}
                            >
                              <div className="flex items-center justify-between gap-2 tabular-nums">
                                <span className="font-bold text-white">
                                  #{idx + 1}{' '}
                                  <span
                                    className={
                                      cand.ev >= 0 ? 'text-emerald-400' : 'text-rose-400'
                                    }
                                  >
                                    EV {cand.ev >= 0 ? `+${cand.ev.toFixed(2)}` : cand.ev.toFixed(2)}
                                  </span>
                                </span>
                                <span className="text-zinc-400">
                                  {idx === 0 ? 'BEST' : `-${evLoss.toFixed(2)}`}
                                </span>
                              </div>

                              <div className="font-mono text-xs text-zinc-100 leading-snug truncate">
                                {formatPlacementsShort(cand.move.placements, cand.move.discard)}
                              </div>

                              <div className="flex flex-wrap gap-2.5 text-xs text-zinc-400 tabular-nums">
                                {cand.prior !== undefined && (
                                  <span className="text-[#f5c430]">
                                    Prior {(cand.prior * 100).toFixed(0)}%
                                  </span>
                                )}
                                <span>Foul {(cand.foulRate * 100).toFixed(0)}%</span>
                                <span>FL {(cand.flRate * 100).toFixed(0)}%</span>
                                <span>V:{cand.visits}</span>
                              </div>
                            </button>
                          );
                        })}
                      </div>
                    )}
                  </div>

                  {!decision.fantasylandMove && activeCand && (
                    <button
                      type="button"
                      onClick={handleApplyAndNextStreet}
                      className="shrink-0 w-full h-10 inline-flex items-center justify-center gap-1.5 rounded-xl bg-emerald-500 text-sm font-extrabold text-[#13161c] hover:bg-emerald-400 cursor-pointer"
                    >
                      <Check className="h-4 w-4 stroke-[2.5]" />
                      Apply #{selectedCandIdx + 1} &amp; Next Street
                    </button>
                  )}
                </div>
              ) : (
                validation.ok && (
                  <div className="rounded-xl border border-white/[0.07] bg-[#13161c] p-4 text-center text-xs text-zinc-400">
                    Position ready for <strong className="text-white">{validation.streetLabel}</strong>.
                  </div>
                )
              )}
            </div>
          )}
        </aside>
      </div>

      {/* MOBILE CARD PICKER BOTTOM SHEET */}
      {pickerOpen && (
        <div
          className="lg:hidden fixed inset-0 z-50 flex flex-col justify-end bg-black/65 backdrop-blur-xs"
          onClick={() => setPickerOpen(false)}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-h-[88dvh] overflow-y-auto overscroll-contain rounded-t-2xl border-t border-white/[0.12] bg-[#1c2029] safe-px pt-2.5 pb-[calc(1rem+env(safe-area-inset-bottom))] shadow-2xl space-y-2.5 animate-sheet-up"
          >
            <div className="mx-auto h-1 w-10 rounded-full bg-white/20" />
            <div className="flex items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="text-sm font-bold text-white truncate">
                  {targetSummaryText}
                </div>
                <div className="text-xs text-zinc-400 tabular-nums">
                  {(solverState.jokers ? 54 : 52) - cardOwnerMap.size} cards available
                </div>
              </div>
              <button
                type="button"
                onClick={() => {
                  haptics.tap();
                  setPickerOpen(false);
                }}
                className="h-9 rounded-xl bg-[#f5c430] px-4 text-xs font-extrabold text-[#13161c] cursor-pointer"
              >
                Done
              </button>
            </div>
            {renderCardPickerGrid()}
          </div>
        </div>
      )}

      {/* Quick Text Import / Export Modal */}
      {showQuickText && (
        <div
          className="fixed inset-0 z-50 flex items-end sm:items-center justify-center bg-black/75 backdrop-blur-xs sm:p-4"
          onClick={() => setShowQuickText(false)}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full sm:max-w-lg max-h-[88dvh] overflow-y-auto overscroll-contain rounded-t-2xl sm:rounded-2xl border-t sm:border border-white/[0.12] bg-[#1c2029] p-4 pb-[calc(1rem+env(safe-area-inset-bottom))] space-y-3 shadow-2xl animate-sheet-up"
          >
            <div className="sm:hidden mx-auto h-1 w-10 rounded-full bg-white/20" />
            <div className="flex items-center justify-between">
              <span className="text-sm font-bold text-white">
                Quick Board Notation
              </span>
              <button
                type="button"
                onClick={() => setShowQuickText(false)}
                className="rounded-lg p-1.5 text-zinc-400 hover:bg-white/[0.08] hover:text-white cursor-pointer"
                aria-label="Close Quick Text"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <input
              type="text"
              value={quickText}
              onChange={(e) => setQuickText(e.target.value)}
              placeholder="T:Qs M:JcJd B:AsKs D:Qh7s3s X:2h | O1 T:Ac M:9h9d B:Ts9s"
              className="h-10 w-full rounded-xl border border-white/[0.12] bg-[#13161c] px-3 font-mono text-xs sm:text-sm text-white outline-none focus:border-[#f5c430]/70"
            />
            {quickTextErr && <div className="text-xs text-rose-400">{quickTextErr}</div>}
            <div className="flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={() => {
                  void navigator.clipboard?.writeText(quickText);
                  setCopiedText(true);
                  haptics.tap();
                }}
                className="h-10 inline-flex items-center gap-1.5 rounded-xl border border-white/[0.12] bg-[#252a36] px-3.5 text-xs font-semibold text-white hover:bg-[#2d3342] cursor-pointer"
              >
                <Copy className="h-4 w-4" />
                {copiedText ? 'Copied' : 'Copy'}
              </button>
              <button
                type="button"
                onClick={() => {
                  try {
                    const parsed = parseQuickBoardText(quickText, solverState);
                    onNumPlayersChange(parsed.numPlayers);
                    updateState(() => parsed);
                    setQuickTextErr(null);
                    setShowQuickText(false);
                    haptics.confirm();
                  } catch (err) {
                    setQuickTextErr(
                      err instanceof Error ? err.message : 'Invalid board text',
                    );
                    haptics.error();
                  }
                }}
                className="h-10 rounded-xl bg-[#f5c430] px-5 text-xs sm:text-sm font-extrabold text-[#13161c] hover:bg-[#fbcf48] cursor-pointer"
              >
                Load Board
              </button>
            </div>
          </div>
        </div>
      )}
    </main>
  );
};
