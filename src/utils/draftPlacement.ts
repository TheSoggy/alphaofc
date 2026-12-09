import type { Card } from '../engine/cards';
import type { Board, RowId } from '../engine/types';
import { ROW_CAPACITY } from '../engine/types';
import type { DraftPlacement } from '../types/ui';

export interface ApplyDraftPlacementOptions {
  card: Card;
  targetRow: RowId;
  swapTargetCard?: Card;
  committedBoard: Board;
  dealtCards: readonly Card[];
  placeCount: number;
}

export interface DraftPlacementResult {
  next: DraftPlacement[];
  changed: boolean;
}

function committedRowCount(board: Board, row: RowId): number {
  if (row === 0) return board.top.length;
  if (row === 1) return board.mid.length;
  return board.bot.length;
}

/**
 * Pure draft-placement reducer shared between Play and Spot Trainer screens.
 * Validates dealt/committed cards, prevents duplicates, enforces row capacities,
 * and treats same-row drops as idempotent no-ops.
 */
export function applyDraftPlacement(
  prev: DraftPlacement[],
  opts: ApplyDraftPlacementOptions,
): DraftPlacementResult {
  const { card, targetRow, swapTargetCard, committedBoard, dealtCards, placeCount } = opts;

  const dealtSet = new Set(dealtCards);
  if (!dealtSet.has(card)) {
    return { next: prev, changed: false };
  }

  const committedSet = new Set<Card>([
    ...committedBoard.top,
    ...committedBoard.mid,
    ...committedBoard.bot,
  ]);
  if (committedSet.has(card)) {
    return { next: prev, changed: false };
  }

  if (
    swapTargetCard !== undefined &&
    swapTargetCard !== card &&
    dealtSet.has(swapTargetCard) &&
    !committedSet.has(swapTargetCard)
  ) {
    const idxA = prev.findIndex((p) => p.card === card);
    const idxB = prev.findIndex((p) => p.card === swapTargetCard);
    if (idxA >= 0 && idxB >= 0) {
      const copy = prev.slice();
      const rowA = copy[idxA].row;
      const rowB = copy[idxB].row;
      copy[idxA] = { card: swapTargetCard, row: rowA };
      copy[idxB] = { card, row: rowB };
      return { next: copy, changed: true };
    }
    if (idxA < 0 && idxB >= 0) {
      const copy = prev.slice();
      copy[idxB] = { card, row: copy[idxB].row };
      return { next: copy, changed: true };
    }
  }

  const existingIdx = prev.findIndex((p) => p.card === card);
  if (existingIdx >= 0 && prev[existingIdx].row === targetRow) {
    return { next: prev, changed: false };
  }

  const committedCount = committedRowCount(committedBoard, targetRow);
  const draftInTarget = prev.filter(
    (p) => p.row === targetRow && p.card !== card,
  ).length;
  if (committedCount + draftInTarget >= ROW_CAPACITY[targetRow]) {
    return { next: prev, changed: false };
  }

  if (existingIdx >= 0) {
    const copy = prev.slice();
    copy[existingIdx] = { card, row: targetRow };
    return { next: copy, changed: true };
  }

  if (prev.length >= placeCount) {
    return { next: prev, changed: false };
  }

  return { next: [...prev, { card, row: targetRow }], changed: true };
}

/**
 * Returns a globally disjoint React key for each slot in a board row so numeric
 * card IDs (0..51, notably 0..4 = 2c..3c) never collide with slot indices (0..4).
 */
export function getBoardSlotKey(
  rowId: RowId,
  slotIdx: number,
  card: Card | undefined,
  hideBoard: boolean,
): string {
  if (card === undefined) return `empty-${rowId}-${slotIdx}`;
  if (hideBoard) return `hidden-${rowId}-${slotIdx}`;
  return `card-${card}`;
}

/**
 * Validates and deduplicates an external placement list (e.g., Coach suggestion
 * or FL solver output) through applyDraftPlacement so stale/invalid entries are stripped.
 */
export function sanitizeDraftPlacements(
  placements: readonly DraftPlacement[],
  opts: {
    committedBoard: Board;
    dealtCards: readonly Card[];
    placeCount: number;
  },
): DraftPlacement[] {
  let acc: DraftPlacement[] = [];
  for (const pl of placements) {
    const res = applyDraftPlacement(acc, {
      card: pl.card,
      targetRow: pl.row,
      committedBoard: opts.committedBoard,
      dealtCards: opts.dealtCards,
      placeCount: opts.placeCount,
    });
    acc = res.next;
  }
  return acc;
}

/**
 * Remove a card from draftPlacements cleanly, returning changed: false if absent.
 */
export function removeDraftCard(
  prev: DraftPlacement[],
  card: Card,
): DraftPlacementResult {
  if (!prev.some((p) => p.card === card)) {
    return { next: prev, changed: false };
  }
  return { next: prev.filter((p) => p.card !== card), changed: true };
}
