import React from 'react';
import { Check, RotateCcw, Sparkles } from 'lucide-react';
import type { Card } from '../engine/cards';
import type { CoachState } from '../types/ui';
import { haptics } from '../utils/haptics';
import { PlayingCard } from './PlayingCard';

interface CardTrayProps {
  isFantasyland: boolean;
  street: number;
  maxStreets: number;
  dealtCards: Card[];
  placedCards: Set<Card>;
  selectedCard: Card | null;
  draggingCard?: Card | null;
  hoverTray?: boolean;
  placeCount: number;
  placedCount: number;
  canConfirm: boolean;
  isFouledDraft: boolean;
  flSolverLoading: boolean;
  fourColor: boolean;
  flSortMode: 'none' | 'rank' | 'suit';
  coach?: CoachState;
  coachFresh?: boolean;
  activeCoachIdx?: number | null;
  onQuickCoach?: () => void;
  onApplyCoachCandidate?: (idx: number) => void;
  onOpenCoachDetails?: () => void;
  onStartCardPointer?: (card: Card, e: React.PointerEvent<HTMLButtonElement>) => void;
  onSelectCard: (card: Card) => void;
  onSortFL: (mode: 'rank' | 'suit') => void;
  onSolverAutoSetFL: () => void;
  onClearDraft: () => void;
  onConfirm: () => void;
}

export const CardTray: React.FC<CardTrayProps> = ({
  isFantasyland,
  street,
  maxStreets,
  dealtCards,
  placedCards,
  selectedCard,
  draggingCard = null,
  hoverTray = false,
  placeCount,
  placedCount,
  canConfirm,
  isFouledDraft,
  flSolverLoading,
  fourColor,
  flSortMode,
  coach,
  coachFresh = false,
  activeCoachIdx = null,
  onQuickCoach,
  onApplyCoachCandidate,
  onOpenCoachDetails,
  onStartCardPointer,
  onSelectCard,
  onSortFL,
  onSolverAutoSetFL,
  onClearDraft,
  onConfirm,
}) => {
  const isPineappleDiscardStreet =
    !isFantasyland && dealtCards.length === 3 && placeCount === 2;
  const allRequiredPlaced = placedCount === placeCount;
  const isS1 = !isFantasyland && street === 1 && dealtCards.length >= 5;
  const isCoachLoading = Boolean(coach?.loading || coach?.deepLoading);
  const showCoachPills = Boolean(
    onQuickCoach &&
      coachFresh &&
      coach &&
      coach.candidates.length > 0 &&
      !isCoachLoading,
  );

  const remainingFLCards = isFantasyland
    ? dealtCards.filter((c) => !placedCards.has(c))
    : [];
  if (isFantasyland && flSortMode === 'rank') {
    remainingFLCards.sort((a, b) => (b >> 2) - (a >> 2) || (b & 3) - (a & 3));
  } else if (isFantasyland && flSortMode === 'suit') {
    remainingFLCards.sort((a, b) => (b & 3) - (a & 3) || (b >> 2) - (a >> 2));
  }

  const renderCard = (card: Card, size: 'sm' | 'tray' | 'tray-s1') => {
    const isMuckPreview = isPineappleDiscardStreet && allRequiredPlaced;
    const isSelected = !isMuckPreview && selectedCard === card;
    return (
      <PlayingCard
        key={`tray-${card}`}
        card={card}
        size={size}
        fourColor={fourColor}
        selected={isSelected && draggingCard !== card}
        isAutoMuck={isMuckPreview}
        isBeingDragged={draggingCard === card}
        draggable={!isMuckPreview}
        onPointerDown={
          !isMuckPreview && onStartCardPointer
            ? (e) => onStartCardPointer(card, e)
            : isMuckPreview
              ? (e) => {
                  e.stopPropagation();
                }
              : undefined
        }
        onClick={
          !isMuckPreview
            ? (e) => {
                e.stopPropagation();
                if (!onStartCardPointer) onSelectCard(card);
              }
            : (e) => {
                e.stopPropagation();
              }
        }
        title={
          isMuckPreview
            ? 'Will be mucked face-down when set'
            : 'Drag onto board row or tap to select'
        }
      />
    );
  };

  if (isFantasyland) {
    const splitAt = Math.ceil(remainingFLCards.length / 2);
    const flRows =
      remainingFLCards.length <= 7
        ? [remainingFLCards]
        : [remainingFLCards.slice(0, splitAt), remainingFLCards.slice(splitAt)];

    return (
      <div
        data-drop-tray="true"
        className={`shrink-0 rounded-2xl px-2 py-1.5 transition ${
          hoverTray ? 'ring-1 ring-[#f5c430]/60 bg-[#f5c430]/[0.06]' : ''
        }`}
      >
        <div className="mb-1.5 flex flex-wrap items-center justify-between gap-1.5">
          <span className="text-xs font-bold text-[#f5c430] tabular-nums shrink-0">
            FL · {placedCount}/13
          </span>

          <div className="flex flex-wrap items-center justify-end gap-1 min-[380px]:gap-1.5">
            <button
              type="button"
              onClick={() => {
                haptics.tap();
                onSortFL('rank');
              }}
              className={`h-9 rounded-xl border px-2 min-[380px]:px-2.5 text-xs font-semibold transition cursor-pointer ${
                flSortMode === 'rank'
                  ? 'border-[#f5c430]/60 bg-[#f5c430]/18 text-[#f5c430]'
                  : 'border-white/[0.08] bg-[#1f242e] text-zinc-200 hover:bg-[#272d3a]'
              }`}
            >
              Rank
            </button>
            <button
              type="button"
              onClick={() => {
                haptics.tap();
                onSortFL('suit');
              }}
              className={`h-9 rounded-xl border px-2 min-[380px]:px-2.5 text-xs font-semibold transition cursor-pointer ${
                flSortMode === 'suit'
                  ? 'border-[#f5c430]/60 bg-[#f5c430]/18 text-[#f5c430]'
                  : 'border-white/[0.08] bg-[#1f242e] text-zinc-200 hover:bg-[#272d3a]'
              }`}
            >
              Suit
            </button>
            <button
              type="button"
              onClick={() => {
                haptics.tap();
                onSolverAutoSetFL();
              }}
              disabled={flSolverLoading}
              className="h-9 rounded-xl border border-[#f5c430]/45 bg-[#1f242e] px-2 min-[380px]:px-2.5 text-xs font-bold text-[#f5c430] hover:bg-[#272d3a] disabled:opacity-50 transition cursor-pointer"
              title="Auto-set using exact Fantasyland solver"
            >
              {flSolverLoading ? '…' : 'Auto'}
            </button>
            <button
              type="button"
              onClick={() => {
                haptics.tap();
                onClearDraft();
              }}
              disabled={placedCount === 0}
              aria-label="Undo placed cards"
              className="h-9 w-9 rounded-full border border-white/[0.08] bg-[#1f242e] inline-flex items-center justify-center text-zinc-200 disabled:opacity-30 transition cursor-pointer"
            >
              <RotateCcw className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={onConfirm}
              disabled={!canConfirm}
              className={`h-9 rounded-xl px-3 min-[380px]:px-4 text-xs font-extrabold transition cursor-pointer ${
                canConfirm
                  ? isFouledDraft
                    ? 'bg-rose-600 text-white hover:bg-rose-500'
                    : 'bg-[#f5c430] text-[#13161c] hover:bg-[#fbcf48]'
                  : 'bg-[#1f242e] text-zinc-500 cursor-not-allowed'
              }`}
            >
              Set FL
            </button>
          </div>
        </div>

        <div className="flex flex-col items-center justify-center gap-1.5 min-h-[104px] select-none">
          {remainingFLCards.length === 0 ? (
            <div className="text-sm font-medium text-zinc-400 py-3 text-center">
              All 13 cards placed — tap Set FL
            </div>
          ) : (
            flRows.map((rowCards, idx) => (
              <div
                key={idx}
                className={`flex items-center justify-center ${
                  rowCards.length >= 9
                    ? '-space-x-2 min-[380px]:-space-x-1.5 sm:space-x-0 sm:gap-1.5'
                    : rowCards.length === 8
                      ? '-space-x-1.5 min-[380px]:-space-x-1 sm:space-x-0 sm:gap-1.5'
                      : 'gap-1 sm:gap-1.5'
                }`}
              >
                {rowCards.map((c) => renderCard(c, 'sm'))}
              </div>
            ))
          )}
        </div>
      </div>
    );
  }

  return (
    <div
      data-drop-tray="true"
      className={`shrink-0 w-full rounded-2xl transition ${
        hoverTray ? 'ring-1 ring-[#f5c430]/60 bg-[#f5c430]/[0.06]' : ''
      }`}
    >
      {/* Thumb-Zone Coach Bar + Circular Undo */}
      <div className="mb-2 flex items-center justify-between gap-2 px-0.5">
        {onQuickCoach ? (
          showCoachPills && coach ? (
            <div className="flex items-center gap-2 min-w-0 flex-1">
              {coach.candidates.slice(0, 3).map((cand, idx) => {
                const isActive = activeCoachIdx === idx;
                return (
                  <button
                    key={idx}
                    type="button"
                    title="Expected points per hand (EV)"
                    onClick={() => {
                      haptics.tap();
                      onApplyCoachCandidate?.(idx);
                    }}
                    className={`h-9 flex-1 max-w-[96px] rounded-xl px-2.5 text-xs font-bold tabular-nums truncate transition cursor-pointer ${
                      isActive
                        ? 'bg-[#f5c430] text-[#13161c]'
                        : 'bg-[#1f242e] border border-white/[0.08] text-zinc-200 hover:border-[#f5c430]/50'
                    }`}
                  >
                    #{idx + 1} {cand.ev >= 0 ? '+' : ''}
                    {cand.ev.toFixed(1)}
                  </button>
                );
              })}
            </div>
          ) : (
            <button
              type="button"
              disabled={isCoachLoading}
              onClick={() => {
                haptics.tap();
                onQuickCoach();
              }}
              className="h-9 rounded-full bg-[#1f242e] border border-[#f5c430]/55 px-3.5 inline-flex items-center gap-1.5 text-xs font-bold text-[#f5c430] hover:bg-[#262c38] active:scale-95 disabled:opacity-60 transition cursor-pointer"
            >
              <Sparkles className="h-3.5 w-3.5" />
              <span>{isCoachLoading ? 'Analyzing…' : 'Coach'}</span>
            </button>
          )
        ) : (
          <span className="text-xs font-medium text-zinc-500 tabular-nums">
            S{street}/{maxStreets}
          </span>
        )}

        <div className="flex items-center gap-1.5 shrink-0">
          {showCoachPills && onOpenCoachDetails && (
            <button
              type="button"
              onClick={() => {
                haptics.tap();
                onOpenCoachDetails();
              }}
              aria-label="Open Coach Details"
              className="h-9 w-9 rounded-full bg-[#1f242e] border border-[#f5c430]/40 inline-flex items-center justify-center text-[#f5c430] hover:bg-[#262c38] active:scale-95 transition cursor-pointer"
            >
              <Sparkles className="h-4 w-4" />
            </button>
          )}

          <button
            type="button"
            onClick={() => {
              haptics.tap();
              onClearDraft();
            }}
            disabled={placedCount === 0}
            aria-label="Undo placed cards"
            className="h-9 w-9 rounded-full bg-[#1f242e] border border-white/[0.08] inline-flex items-center justify-center text-zinc-300 hover:text-white disabled:opacity-30 active:scale-95 transition cursor-pointer"
          >
            <RotateCcw className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Fixed Index Dealt Slots + Square Yellow Set Button */}
      <div className="flex items-center justify-center gap-1 min-[380px]:gap-1.5 sm:gap-2 select-none">
        {dealtCards.map((card) => {
          const isPlaced = placedCards.has(card);
          if (isPlaced) {
            return (
              <div
                key={`slot-${card}`}
                className={`${
                  isS1 ? 'card-tray-s1' : 'card-tray'
                } border border-dashed border-white/[0.16] bg-transparent shrink-0`}
              />
            );
          }
          return renderCard(card, isS1 ? 'tray-s1' : 'tray');
        })}

        <button
          type="button"
          onClick={onConfirm}
          disabled={!canConfirm}
          className={`${
            isS1
              ? 'w-[54px] h-[49px] min-[360px]:w-[60px] min-[360px]:h-[56px] min-[380px]:w-[68px] min-[380px]:h-[64px] sm:w-[88px] sm:h-[76px]'
              : 'w-[72px] h-[60px] min-[380px]:w-[86px] min-[380px]:h-[74px] sm:w-[96px] sm:h-[82px]'
          } rounded-2xl font-extrabold flex flex-col items-center justify-center gap-0.5 transition shrink-0 ${
            canConfirm
              ? isFouledDraft
                ? 'bg-rose-600 text-white hover:bg-rose-500 active:scale-[0.97] cursor-pointer'
                : 'bg-[#f5c430] text-[#13161c] hover:bg-[#fbcf48] active:scale-[0.97] cursor-pointer shadow-lg'
              : 'bg-[#1f242e] border border-white/[0.07] text-zinc-500 cursor-not-allowed'
          }`}
        >
          <Check className="h-5 w-5 stroke-[2.5]" />
          <span className="text-xs sm:text-sm leading-tight">
            {isFouledDraft ? 'Fouled' : 'Set'}
          </span>
        </button>
      </div>
    </div>
  );
};
