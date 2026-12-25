import React, { useEffect, useRef, useState } from 'react';
import { Eye } from 'lucide-react';
import type { Card } from '../engine/cards';
import { isJoker, RANK_CHARS, SUIT_SYMBOLS, rankIdx, suitOf } from '../engine/cards';
import {
  CAT_FLUSH,
  CAT_FULL_HOUSE,
  CAT_HIGH_CARD,
  CAT_ONE_PAIR,
  CAT_QUADS,
  CAT_STRAIGHT,
  CAT_STRAIGHT_FLUSH,
  CAT_TRIPS,
  CAT_TWO_PAIR,
  botRoyalty,
  eval3,
  eval5,
  midRoyalty,
  qualifiesFantasylandTop,
  scoreCategory,
  topRoyalty,
} from '../engine/evaluator';
import type {
  Board,
  BoardEval,
  RowId,
  ShowdownResult,
} from '../engine/types';
import { ROW_CAPACITY } from '../engine/types';
import {
  shouldAcceptEmptySlotTap,
  type EmptySlotTap,
} from '../hooks/useCardDrag';
import { getBoardSlotKey } from '../utils/draftPlacement';
import { haptics } from '../utils/haptics';
import { PlayingCard } from './PlayingCard';

interface PlayerBoardProps {
  title: string;
  isHuman: boolean;
  compactOpp?: boolean;
  hideHeader?: boolean;
  matchScore?: number;
  statusText?: string;
  board: Board;
  draftCards?: Set<Card>;
  discards: Card[];
  inFL: boolean;
  flCardCount: number;
  hideBoard?: boolean;
  hasButton: boolean;
  isActiveTurn: boolean;
  isThinking?: boolean;
  fourColor: boolean;
  canInteract: boolean;
  hasSelectedCard: boolean;
  draggingCard?: Card | null;
  hoverRow?: RowId | null;
  evalResult?: BoardEval | null;
  showdownVsHuman?: ShowdownResult | null;
  pairDeltaFromHumanPerspective?: number | null;
  onPlaceInRow?: (row: RowId) => void;
  onUnplaceDraftCard?: (card: Card) => void;
  onStartCardPointer?: (card: Card, e: React.PointerEvent<HTMLButtonElement>) => void;
  shouldIgnoreRowClick?: () => boolean;
  onLockedCardTouch?: () => void;
}

interface RowMeta {
  score: number | null;
  label: string | null;
  royalty: number;
  flBadge: boolean;
}

function formatShortHandLabel(score: number): string {
  const cat = scoreCategory(score);
  const v0 = (score >>> 16) & 0xf;
  const rankCh = RANK_CHARS[Math.max(0, Math.min(12, v0 - 2))] ?? '';
  const rankDisp = rankCh === 'T' ? '10' : rankCh;

  switch (cat) {
    case CAT_HIGH_CARD:
      return `${rankDisp} high`;
    case CAT_ONE_PAIR:
      return `Pair ${rankDisp}`;
    case CAT_TWO_PAIR:
      return '2 Pair';
    case CAT_TRIPS:
      return `Trips ${rankDisp}`;
    case CAT_STRAIGHT:
      return 'Straight';
    case CAT_FLUSH:
      return 'Flush';
    case CAT_FULL_HOUSE:
      return 'Full H';
    case CAT_QUADS:
      return `Quads ${rankDisp}`;
    case CAT_STRAIGHT_FLUSH:
      return v0 === 14 ? 'Royal' : 'SF';
    default:
      return '';
  }
}

function getRowMeta(cards: readonly Card[], row: RowId, evaluatedScore?: number): RowMeta {
  const cap = ROW_CAPACITY[row];
  if (cards.length !== cap) {
    return { score: null, label: null, royalty: 0, flBadge: false };
  }
  if (row === 0) {
    const sc = evaluatedScore ?? eval3(cards[0], cards[1], cards[2]);
    const roy = topRoyalty(sc);
    return {
      score: sc,
      label: formatShortHandLabel(sc),
      royalty: roy,
      flBadge: qualifiesFantasylandTop(sc),
    };
  }
  const sc = evaluatedScore ?? eval5(cards[0], cards[1], cards[2], cards[3], cards[4]);
  const roy = row === 1 ? midRoyalty(sc) : botRoyalty(sc);
  return {
    score: sc,
    label: formatShortHandLabel(sc),
    royalty: roy,
    flBadge: row === 2 && scoreCategory(sc) >= 7,
  };
}

function getMuckColorClass(suit: number, fourColor: boolean): string {
  if (fourColor) {
    if (suit === 0) return 'text-emerald-400';
    if (suit === 1) return 'text-sky-400';
    if (suit === 2) return 'text-rose-400';
    return 'text-zinc-200';
  }
  return suit === 1 || suit === 2 ? 'text-rose-400' : 'text-zinc-200';
}

export const PlayerBoard: React.FC<PlayerBoardProps> = ({
  title,
  isHuman,
  compactOpp = false,
  hideHeader = false,
  matchScore,
  statusText,
  board,
  draftCards,
  discards,
  inFL,
  flCardCount,
  hideBoard = false,
  hasButton,
  isActiveTurn,
  isThinking = false,
  fourColor,
  canInteract,
  hasSelectedCard,
  draggingCard = null,
  hoverRow = null,
  evalResult,
  showdownVsHuman,
  pairDeltaFromHumanPerspective,
  onPlaceInRow,
  onUnplaceDraftCard,
  onStartCardPointer,
  shouldIgnoreRowClick,
  onLockedCardTouch,
}) => {
  const [lockedShakeCard, setLockedShakeCard] = useState<Card | null>(null);
  const [showMucks, setShowMucks] = useState(false);
  const shakeTimerRef = useRef<number | null>(null);
  const emptySlotTapRef = useRef<EmptySlotTap | null>(null);

  useEffect(() => {
    if (discards.length === 0) setShowMucks(false);
  }, [discards.length]);

  useEffect(() => {
    if (draggingCard !== null || !canInteract) {
      emptySlotTapRef.current = null;
    }
  }, [draggingCard, canInteract]);

  useEffect(() => {
    return () => {
      if (shakeTimerRef.current !== null) {
        window.clearTimeout(shakeTimerRef.current);
      }
    };
  }, []);

  const triggerLockedShake = (card: Card) => {
    if (shakeTimerRef.current !== null) {
      window.clearTimeout(shakeTimerRef.current);
    }
    setLockedShakeCard(card);
    shakeTimerRef.current = window.setTimeout(() => {
      setLockedShakeCard(null);
      shakeTimerRef.current = null;
    }, 200);
  };

  const rows: Array<{ id: RowId; name: string; cap: number; cards: Card[] }> = [
    { id: 0, name: 'Top', cap: 3, cards: board.top },
    { id: 1, name: 'Mid', cap: 5, cards: board.mid },
    { id: 2, name: 'Bot', cap: 5, cards: board.bot },
  ];

  const metas = hideBoard
    ? [
        { score: null, label: null, royalty: 0, flBadge: false },
        { score: null, label: null, royalty: 0, flBadge: false },
        { score: null, label: null, royalty: 0, flBadge: false },
      ]
    : [
        getRowMeta(board.top, 0, evalResult?.topScore ?? undefined),
        getRowMeta(board.mid, 1, evalResult?.midScore ?? undefined),
        getRowMeta(board.bot, 2, evalResult?.botScore ?? undefined),
      ];

  const liveFouled =
    !hideBoard &&
    ((metas[0].score !== null &&
      metas[1].score !== null &&
      metas[1].score < metas[0].score) ||
      (metas[1].score !== null &&
        metas[2].score !== null &&
        metas[2].score < metas[1].score) ||
      (metas[0].score !== null &&
        metas[2].score !== null &&
        metas[2].score < metas[0].score));

  const isFouled = evalResult ? evalResult.fouled : liveFouled;
  const totalRoyalty = evalResult
    ? evalResult.totalRoyalty
    : liveFouled
      ? 0
      : metas[0].royalty + metas[1].royalty + metas[2].royalty;

  const staysFL =
    !hideBoard &&
    !isFouled &&
    inFL &&
    ((metas[0].score !== null && scoreCategory(metas[0].score) === CAT_TRIPS) ||
      metas[2].flBadge);

  const fmtSigned = (n: number) => (n > 0 ? `+${n}` : `${n}`);
  const scoreTone = (n: number) =>
    n > 0 ? 'text-emerald-400' : n < 0 ? 'text-rose-400' : 'text-zinc-300';

  if (!isHuman) {
    const oppCardSize = compactOpp ? 'opp' : 'opp-single';
    const oppSlotCls = compactOpp ? 'card-opp' : 'card-opp-single';
    const totalCards = board.top.length + board.mid.length + board.bot.length;
    const footerStatus = statusText ?? (totalCards === 13 ? 'Set' : 'Waiting');

    return (
      <div
        className={`rounded-2xl bg-[#1c2029] px-2.5 py-2.5 sm:px-3.5 sm:py-3 transition ${
          isActiveTurn
            ? 'border-2 border-[#f5c430]'
            : isFouled
              ? 'border-2 border-rose-500/75'
              : 'border border-white/[0.07]'
        }`}
      >
        {!hideHeader && (
          <div className="mb-1.5 sm:mb-2 flex items-center justify-between gap-1.5">
            <div className="flex items-center gap-1.5 min-w-0">
              <span
                className={`h-5 w-5 rounded-full shrink-0 inline-flex items-center justify-center text-[11px] font-black ${
                  isActiveTurn
                    ? 'bg-[#f5c430] text-[#13161c]'
                    : 'bg-[#282e3b] text-white'
                }`}
                aria-hidden="true"
              >
                {isActiveTurn ? (title.trim()[0]?.toUpperCase() ?? 'B') : '♠'}
              </span>
              <span className="text-xs font-semibold text-white truncate">
                {title}
              </span>
            </div>

            <div className="flex items-center gap-1 shrink-0 tabular-nums">
              {matchScore !== undefined && (
                <span className={`text-xs font-bold ${scoreTone(matchScore)}`}>
                  {fmtSigned(matchScore)}
                </span>
              )}
              {hasButton && (
                <span className="inline-flex h-4 w-4 items-center justify-center rounded-full bg-white text-[10px] font-black text-[#13161c]">
                  D
                </span>
              )}
            </div>
          </div>
        )}

        {/* Zero row labels: 5-col grid with centered 3-card Top row */}
        <div className="space-y-[3px] sm:space-y-1">
          {rows.map((r) => (
            <div key={r.id} className="grid grid-cols-5 gap-[3px] sm:gap-1">
              {Array.from({ length: r.cap }).map((_, slotIdx) => {
                const colStartCls = r.cap === 3 && slotIdx === 0 ? 'col-start-2' : '';
                const card = r.cards[slotIdx];
                const slotKey = getBoardSlotKey(r.id, slotIdx, card, hideBoard);

                if (hideBoard) {
                  return (
                    <div key={slotKey} className={colStartCls}>
                      <PlayingCard
                        faceDown
                        flBack={inFL}
                        size={oppCardSize}
                        fourColor={fourColor}
                      />
                    </div>
                  );
                }

                if (card === undefined) {
                  return (
                    <div
                      key={slotKey}
                      className={`${colStartCls} ${oppSlotCls} border border-dashed border-white/[0.12] bg-black/15`}
                    />
                  );
                }

                return (
                  <div key={slotKey} className={colStartCls}>
                    <PlayingCard
                      card={card}
                      size={oppCardSize}
                      fourColor={fourColor}
                      noAnimate
                    />
                  </div>
                );
              })}
            </div>
          ))}
        </div>

        {/* Opponent Footer Status */}
        <div className="mt-2 flex items-center justify-center min-h-[20px]">
          {isThinking ? (
            <span className="rounded-md bg-[#f5c430] px-2.5 py-0.5 text-[11px] font-extrabold uppercase tracking-wide text-[#13161c]">
              THINKING
            </span>
          ) : inFL && hideBoard ? (
            <span className="rounded-md bg-[#f5c430] px-2.5 py-0.5 text-[11px] font-extrabold uppercase tracking-wide text-[#13161c]">
              FANTASYLAND {flCardCount}
            </span>
          ) : isFouled ? (
            <span className="rounded-md bg-rose-600 px-2.5 py-0.5 text-[11px] font-extrabold uppercase tracking-wide text-white">
              FOUL
            </span>
          ) : pairDeltaFromHumanPerspective !== undefined &&
            pairDeltaFromHumanPerspective !== null ? (
            <span
              className={`rounded-md px-2 py-0.5 text-xs font-bold tabular-nums ${
                pairDeltaFromHumanPerspective > 0
                  ? 'bg-emerald-500/18 text-emerald-400'
                  : pairDeltaFromHumanPerspective < 0
                    ? 'bg-rose-500/18 text-rose-400'
                    : 'bg-white/[0.08] text-zinc-300'
              }`}
            >
              {pairDeltaFromHumanPerspective === 0
                ? 'Push'
                : fmtSigned(pairDeltaFromHumanPerspective)}
            </span>
          ) : (
            <span className="text-xs text-zinc-400">{footerStatus}</span>
          )}
        </div>
      </div>
    );
  }

  // HERO MODE: borderless directly on #13161c canvas
  const heroStatus =
    statusText ??
    (isFouled ? 'FOULED' : isActiveTurn ? 'YOUR TURN' : 'WAITING');

  return (
    <div className="relative w-full py-0.5">
      {!hideHeader && (
        <div className="mb-1.5 flex flex-wrap items-center justify-between gap-x-2 gap-y-1 px-1">
          <div className="flex items-center gap-1.5 sm:gap-2 min-w-0">
            <span
              className="h-6 w-6 rounded-full bg-[#1f242e] text-white text-xs inline-flex items-center justify-center shrink-0"
              aria-hidden="true"
            >
              ♠
            </span>
            <span className="text-sm font-bold text-white truncate">{title}</span>
            {matchScore !== undefined && (
              <span className={`text-sm font-bold tabular-nums ${scoreTone(matchScore)}`}>
                {fmtSigned(matchScore)}
              </span>
            )}
            {hasButton && (
              <span className="inline-flex h-4 w-4 shrink-0 items-center justify-center rounded-full bg-white text-[10px] font-black text-[#13161c]">
                D
              </span>
            )}
            {inFL && (
              <span className="rounded bg-[#f5c430] px-1.5 py-0.5 text-[11px] font-extrabold text-[#13161c] tabular-nums shrink-0">
                FL {flCardCount}
              </span>
            )}
            {staysFL && (
              <span className="rounded bg-[#f5c430]/20 border border-[#f5c430]/50 px-1.5 py-0.5 text-[11px] font-bold text-[#f5c430] shrink-0">
                Stay FL
              </span>
            )}
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <span
              className={`text-xs font-semibold tracking-wider uppercase ${
                isFouled ? 'text-rose-400' : 'text-zinc-400'
              }`}
            >
              {heroStatus}
            </span>

            <button
              type="button"
              onClick={() => {
                if (discards.length === 0) return;
                haptics.tap();
                setShowMucks((v) => !v);
              }}
              aria-label={`View mucked cards (${discards.length})`}
              className={`h-8 rounded-full border px-2.5 inline-flex items-center gap-1.5 text-xs font-semibold tabular-nums transition ${
                discards.length > 0
                  ? 'border-white/[0.1] bg-[#1f242e] text-zinc-100 hover:border-[#f5c430]/50 cursor-pointer'
                  : 'border-white/[0.06] bg-[#1f242e]/60 text-zinc-500 cursor-default'
              }`}
            >
              <Eye className="h-3.5 w-3.5" />
              <span>{discards.length}</span>
            </button>
          </div>
        </div>
      )}

      {/* Floating Mucked Cards Popover */}
      {showMucks && discards.length > 0 && (
        <div className="absolute right-1 top-9 z-20 max-w-[calc(100%-0.5rem)] rounded-xl border border-white/[0.12] bg-[#1c2029] px-3 py-1.5 shadow-xl flex flex-wrap items-center gap-2 text-xs">
          <span className="text-zinc-400">Mucked:</span>
          <div className="flex items-center gap-1.5 font-bold">
            {discards.map((c) => {
              if (isJoker(c)) return <span key={`m-${c}`} className="text-fuchsia-300">🃏</span>;
              const r = RANK_CHARS[rankIdx(c)];
              const disp = (r === 'T' ? '10' : r) + SUIT_SYMBOLS[suitOf(c)];
              return (
                <span key={`m-${c}`} className={getMuckColorClass(suitOf(c), fourColor)}>
                  {disp}
                </span>
              );
            })}
          </div>
        </div>
      )}

      {/* Three Borderless Hero Rows with Left Eval Rail + Centered Top Grid */}
      <div className="space-y-1 sm:space-y-1.5">
        {rows.map((r, idx) => {
          const meta = metas[idx];
          const hasSpace = r.cards.length < r.cap;
          const isDropHovered = canInteract && hoverRow === r.id && hasSpace;
          const clickableRow = canInteract && hasSpace && hasSelectedCard;
          const rowRes = showdownVsHuman ? showdownVsHuman.rowResults[idx] : null;
          const showTopFoul = isFouled && r.id === 0;
          const showRowTotalRoy = totalRoyalty > 0 && r.id === 2 && meta.royalty === 0;

          return (
            <div
              key={r.id}
              data-drop-row={String(r.id)}
              onPointerDownCapture={(e) => {
                if (
                  (e.target as HTMLElement).closest(
                    '[data-playing-card], [data-drop-card], button',
                  )
                ) {
                  emptySlotTapRef.current = null;
                }
              }}
              className={`flex items-center justify-center gap-2 sm:gap-3 rounded-xl px-1 py-0.5 ${
                canInteract ? 'select-none' : ''
              } transition ${
                isDropHovered ? 'bg-[#f5c430]/10 ring-1 ring-[#f5c430]/60' : ''
              }`}
            >
              {/* Left Eval & Royalty Rail */}
              <div className="w-[48px] min-[380px]:w-[54px] sm:w-[76px] shrink-0 flex flex-col items-end justify-center gap-1 text-right">
                <span
                  className={`text-xs font-medium leading-tight truncate max-w-full ${
                    isFouled ? 'text-rose-300' : meta.label ? 'text-zinc-200' : 'text-zinc-500'
                  }`}
                >
                  {meta.label ?? r.name}
                </span>

                {showTopFoul ? (
                  <span className="rounded bg-rose-600 px-1.5 py-0.5 text-[11px] font-extrabold uppercase text-white leading-none">
                    FOUL
                  </span>
                ) : (
                  <div className="flex flex-wrap items-center justify-end gap-1 tabular-nums">
                    {!isFouled && meta.royalty > 0 && (
                      <span className="rounded bg-[#f5c430] px-1.5 py-0.5 text-xs font-extrabold text-[#13161c] leading-none">
                        +{meta.royalty}
                      </span>
                    )}
                    {!inFL && !isFouled && meta.flBadge && r.id === 0 && (
                      <span className="rounded bg-[#f5c430] px-1.5 py-0.5 text-[11px] font-extrabold text-[#13161c] leading-none">
                        FL
                      </span>
                    )}
                    {showRowTotalRoy && (
                      <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-xs font-bold text-emerald-400 leading-none">
                        +{totalRoyalty}
                      </span>
                    )}
                    {rowRes !== null && (
                      <span
                        className={`rounded px-1.5 py-0.5 text-xs font-bold leading-none ${
                          rowRes > 0
                            ? 'bg-emerald-500/20 text-emerald-400'
                            : rowRes < 0
                              ? 'bg-rose-500/20 text-rose-400'
                              : 'bg-white/[0.08] text-zinc-300'
                        }`}
                      >
                        {rowRes > 0 ? '+1' : rowRes < 0 ? '-1' : '0'}
                      </span>
                    )}
                  </div>
                )}
              </div>

              {/* 5-Column Fluid Card Grid (Top row centered at col-start-2) */}
              <div className="flex-1 grid grid-cols-5 gap-1 sm:gap-1.5 max-w-[335px] sm:max-w-[370px] lg:max-w-[420px] xl:max-w-[460px]">
                {Array.from({ length: r.cap }).map((_, slotIdx) => {
                  const colStartCls = r.cap === 3 && slotIdx === 0 ? 'col-start-2' : '';
                  const card = r.cards[slotIdx];
                  const slotKey = getBoardSlotKey(r.id, slotIdx, card, hideBoard);

                  if (card === undefined) {
                    return (
                      <div
                        key={slotKey}
                        data-empty-slot={String(r.id)}
                        onPointerDown={(e) => {
                          if (
                            !clickableRow ||
                            !e.isPrimary ||
                            e.button > 0 ||
                            draggingCard !== null ||
                            shouldIgnoreRowClick?.()
                          ) {
                            return;
                          }
                          emptySlotTapRef.current = {
                            row: r.id,
                            pointerId: e.pointerId,
                            x: e.clientX,
                            y: e.clientY,
                          };
                        }}
                        onPointerUp={(e) => {
                          const tap = emptySlotTapRef.current;
                          emptySlotTapRef.current = null;
                          if (!clickableRow || !onPlaceInRow) return;
                          if (
                            shouldAcceptEmptySlotTap({
                              tap,
                              row: r.id,
                              pointerId: e.pointerId,
                              endX: e.clientX,
                              endY: e.clientY,
                              dragging: draggingCard !== null,
                              suppressed: Boolean(shouldIgnoreRowClick?.()),
                            })
                          ) {
                            onPlaceInRow(r.id);
                          }
                        }}
                        onPointerCancel={() => {
                          emptySlotTapRef.current = null;
                        }}
                        className={`${colStartCls} card-hero border border-dashed transition ${
                          isDropHovered
                            ? 'border-[#f5c430] bg-[#f5c430]/12'
                            : clickableRow
                              ? `cursor-pointer hover:border-[#f5c430]/80 hover:bg-[#f5c430]/10 ${
                                  slotIdx === r.cards.length
                                    ? 'border-[#f5c430]/60 bg-[#f5c430]/[0.07]'
                                    : 'border-white/[0.15] bg-[#181c24]/60'
                                }`
                              : 'border-white/[0.15] bg-[#181c24]/60'
                        }`}
                      />
                    );
                  }

                  const isDraft = Boolean(draftCards?.has(card));
                  const isLocked = !isDraft;
                  return (
                    <div key={slotKey} className={`${colStartCls} flex justify-center`}>
                      <PlayingCard
                        card={card}
                        size="hero"
                        fourColor={fourColor}
                        isDraft={isDraft}
                        isLocked={isLocked}
                        noAnimate
                        lockedShake={lockedShakeCard === card}
                        isBeingDragged={draggingCard === card}
                        draggable={canInteract && isDraft}
                        dropCardId={canInteract && isDraft ? card : undefined}
                        onPointerDown={
                          canInteract && isDraft && onStartCardPointer
                            ? (e) => onStartCardPointer(card, e)
                            : isLocked
                              ? (e) => {
                                  e.stopPropagation();
                                  e.preventDefault();
                                  emptySlotTapRef.current = null;
                                  if (canInteract) {
                                    onLockedCardTouch?.();
                                    triggerLockedShake(card);
                                  }
                                }
                              : undefined
                        }
                        onClick={
                          canInteract && isDraft
                            ? (e) => {
                                e.stopPropagation();
                                if (onUnplaceDraftCard && !onStartCardPointer) {
                                  onUnplaceDraftCard(card);
                                }
                              }
                            : isLocked
                              ? (e) => {
                                  e.stopPropagation();
                                }
                              : undefined
                        }
                        title={
                          isDraft
                            ? 'Drag to move, swap, or pull back to tray'
                            : 'Locked from a previous street'
                        }
                      />
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
