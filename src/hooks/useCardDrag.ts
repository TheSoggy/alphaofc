import type React from 'react';
import { useCallback, useEffect, useRef, useState } from 'react';
import type { Card } from '../engine/cards';
import type { RowId } from '../engine/types';

export interface DragState {
  card: Card;
  x: number;
  y: number;
  fromBoard: boolean;
  hoverRow: RowId | null;
  hoverTray: boolean;
}

export interface DropTargetHit {
  row: RowId | null;
  swapCard: Card | undefined;
  tray: boolean;
}

export interface EmptySlotTap {
  row: RowId;
  pointerId: number;
  x: number;
  y: number;
}

export type PointerReleaseAction =
  | { kind: 'tap'; card: Card; fromBoard: boolean }
  | { kind: 'dropToRow'; card: Card; row: RowId; swapCard?: Card }
  | { kind: 'dropToTray'; card: Card }
  | { kind: 'cancel' };

interface UseCardDragOptions {
  enabled: boolean;
  resetKey?: string;
  onDropToRow: (card: Card, row: RowId, swapTargetCard?: Card) => void;
  onDropToTray: (card: Card) => void;
  onTapCard: (card: Card, fromBoard: boolean) => void;
}

interface PendingDrag {
  card: Card;
  fromBoard: boolean;
  startX: number;
  startY: number;
  active: boolean;
  pointerId: number;
  captureEl: HTMLElement | null;
  onLostCapture: () => void;
}

/**
 * Validates that a tap-to-place gesture started and finished cleanly inside the
 * same empty row slot with the same primary pointer and <= 10px movement.
 */
export function shouldAcceptEmptySlotTap(params: {
  tap: EmptySlotTap | null;
  row: RowId;
  pointerId: number;
  endX: number;
  endY: number;
  dragging: boolean;
  suppressed: boolean;
}): boolean {
  const { tap, row, pointerId, endX, endY, dragging, suppressed } = params;
  if (!tap || dragging || suppressed) return false;
  if (tap.row !== row || tap.pointerId !== pointerId) return false;
  return Math.hypot(endX - tap.x, endY - tap.y) <= 10;
}

/**
 * Resolves the topmost drop row, swap target card (excluding the dragged card
 * itself), and tray flag from hit-tested DOM elements.
 */
export function pickDropTarget(
  elements: Iterable<{ dataset?: Record<string, string | undefined> }>,
  draggedCard?: Card,
): DropTargetHit {
  let row: RowId | null = null;
  let swapCard: Card | undefined;
  let tray = false;

  for (const el of elements) {
    const dataset = el.dataset;
    if (!dataset) continue;
    if (swapCard === undefined && dataset.dropCard !== undefined) {
      const cid = Number(dataset.dropCard);
      if (!Number.isNaN(cid) && cid !== draggedCard) {
        swapCard = cid;
      }
    }
    if (row === null && dataset.dropRow !== undefined) {
      const r = Number(dataset.dropRow);
      if (r === 0 || r === 1 || r === 2) {
        row = r;
      }
    }
    if (!tray && dataset.dropTray !== undefined) {
      tray = true;
    }
  }

  return { row, swapCard, tray };
}

/**
 * Determines the final drag/tap action on pointer release using total travel
 * distance as well as intermediate move state so fast flicks are not treated
 * as taps and board cards dragged off-row return to the tray.
 */
export function resolvePointerRelease(params: {
  card: Card;
  fromBoard: boolean;
  active: boolean;
  startX: number;
  startY: number;
  endX: number;
  endY: number;
  hit: DropTargetHit;
}): PointerReleaseAction {
  const { card, fromBoard, active, startX, startY, endX, endY, hit } = params;
  const dx = endX - startX;
  const dy = endY - startY;
  const didDrag = active || dx * dx + dy * dy >= 36;
  if (!didDrag) {
    return { kind: 'tap', card, fromBoard };
  }
  if (hit.row !== null) {
    return { kind: 'dropToRow', card, row: hit.row, swapCard: hit.swapCard };
  }
  if (fromBoard) {
    return { kind: 'dropToTray', card };
  }
  return { kind: 'cancel' };
}

/**
 * Unified Pointer-Event drag-and-drop controller that works smoothly across
 * desktop mice and Android WebView touchscreens without dropping fast drags.
 */
export function useCardDrag({
  enabled,
  resetKey,
  onDropToRow,
  onDropToTray,
  onTapCard,
}: UseCardDragOptions) {
  const [drag, setDrag] = useState<DragState | null>(null);
  const pendingRef = useRef<PendingDrag | null>(null);
  const suppressRowClickUntilRef = useRef(0);
  const callbacksRef = useRef({ onDropToRow, onDropToTray, onTapCard });

  useEffect(() => {
    callbacksRef.current = { onDropToRow, onDropToTray, onTapCard };
  }, [onDropToRow, onDropToTray, onTapCard]);

  const clearPending = useCallback((suppressRowClick = false) => {
    const p = pendingRef.current;
    pendingRef.current = null;
    if (p) {
      if (suppressRowClick && (p.fromBoard || p.active)) {
        suppressRowClickUntilRef.current = performance.now() + 300;
      }
      p.captureEl?.removeEventListener('lostpointercapture', p.onLostCapture);
      if (p.captureEl && p.captureEl.hasPointerCapture?.(p.pointerId)) {
        try {
          p.captureEl.releasePointerCapture(p.pointerId);
        } catch {
          // Capture may already be released or element detached.
        }
      }
    }
    setDrag(null);
  }, []);

  const hitTest = useCallback((x: number, y: number, draggedCard?: Card) => {
    const els = document.elementsFromPoint(x, y) as HTMLElement[];
    return pickDropTarget(els, draggedCard);
  }, []);

  useEffect(() => {
    const onMove = (e: PointerEvent) => {
      const p = pendingRef.current;
      if (!p || e.pointerId !== p.pointerId) return;

      if (e.pointerType === 'mouse' && e.buttons === 0) {
        clearPending(true);
        return;
      }

      const dx = e.clientX - p.startX;
      const dy = e.clientY - p.startY;
      if (!p.active) {
        if (dx * dx + dy * dy < 36) return; // 6px tap threshold
        p.active = true;
      }

      const { row, tray } = hitTest(e.clientX, e.clientY, p.card);
      setDrag({
        card: p.card,
        x: e.clientX,
        y: e.clientY,
        fromBoard: p.fromBoard,
        hoverRow: row,
        hoverTray: tray || (p.fromBoard && row === null),
      });
    };

    const onUp = (e: PointerEvent) => {
      const p = pendingRef.current;
      if (!p || e.pointerId !== p.pointerId) return;
      pendingRef.current = null;

      p.captureEl?.removeEventListener('lostpointercapture', p.onLostCapture);
      if (p.captureEl && p.captureEl.hasPointerCapture?.(p.pointerId)) {
        try {
          p.captureEl.releasePointerCapture(p.pointerId);
        } catch {
          // Capture may already be released on pointerup.
        }
      }

      const hit = hitTest(e.clientX, e.clientY, p.card);
      const action = resolvePointerRelease({
        card: p.card,
        fromBoard: p.fromBoard,
        active: p.active,
        startX: p.startX,
        startY: p.startY,
        endX: e.clientX,
        endY: e.clientY,
        hit,
      });

      if (p.fromBoard || p.active || action.kind !== 'tap') {
        suppressRowClickUntilRef.current = performance.now() + 300;
      }

      setDrag(null);
      if (action.kind === 'tap') {
        callbacksRef.current.onTapCard(action.card, action.fromBoard);
      } else if (action.kind === 'dropToRow') {
        callbacksRef.current.onDropToRow(action.card, action.row, action.swapCard);
      } else if (action.kind === 'dropToTray') {
        callbacksRef.current.onDropToTray(action.card);
      }
    };

    const onCancel = (e: PointerEvent) => {
      const p = pendingRef.current;
      if (!p || e.pointerId !== p.pointerId) return;
      clearPending(true);
    };

    const onBlur = () => {
      if (pendingRef.current) {
        clearPending(true);
      }
    };

    const onVisibilityChange = () => {
      if (document.hidden && pendingRef.current) {
        clearPending(true);
      }
    };

    const onTouchCancel = (e: TouchEvent) => {
      if (e.touches.length === 0 && pendingRef.current) {
        clearPending(true);
      }
    };

    const onTouchEnd = (e: TouchEvent) => {
      const p = pendingRef.current;
      if (!p || e.touches.length > 0) return;
      window.setTimeout(() => {
        if (pendingRef.current === p) {
          clearPending(true);
        }
      }, 32);
    };

    window.addEventListener('pointermove', onMove, { capture: true, passive: true });
    window.addEventListener('pointerup', onUp, { capture: true });
    window.addEventListener('pointercancel', onCancel, { capture: true });
    window.addEventListener('blur', onBlur);
    window.addEventListener('touchend', onTouchEnd, { passive: true });
    window.addEventListener('touchcancel', onTouchCancel, { passive: true });
    document.addEventListener('visibilitychange', onVisibilityChange);
    return () => {
      window.removeEventListener('pointermove', onMove, { capture: true });
      window.removeEventListener('pointerup', onUp, { capture: true });
      window.removeEventListener('pointercancel', onCancel, { capture: true });
      window.removeEventListener('blur', onBlur);
      window.removeEventListener('touchend', onTouchEnd);
      window.removeEventListener('touchcancel', onTouchCancel);
      document.removeEventListener('visibilitychange', onVisibilityChange);
    };
  }, [clearPending, hitTest]);

  useEffect(() => {
    clearPending(false);
  }, [enabled, resetKey, clearPending]);

  useEffect(() => {
    return () => clearPending(false);
  }, [clearPending]);

  const startCardPointer = useCallback(
    (card: Card, fromBoard: boolean, e: React.PointerEvent<HTMLElement>) => {
      e.stopPropagation();
      if (!enabled || !e.isPrimary || e.button > 0) return;

      if (pendingRef.current) {
        if (pendingRef.current.pointerId === e.pointerId) return;
        clearPending(true);
      }

      e.preventDefault();

      const captureEl = e.currentTarget;
      const pointerId = e.pointerId;
      let pending!: PendingDrag;

      const onLostCapture = () => {
        if (!captureEl.isConnected) {
          if (pendingRef.current === pending) {
            clearPending(true);
          }
          return;
        }
        window.setTimeout(() => {
          if (pendingRef.current === pending) {
            clearPending(true);
          }
        }, 0);
      };

      pending = {
        card,
        fromBoard,
        startX: e.clientX,
        startY: e.clientY,
        active: false,
        pointerId,
        captureEl,
        onLostCapture,
      };

      pendingRef.current = pending;
      captureEl.addEventListener('lostpointercapture', onLostCapture);
      try {
        captureEl.setPointerCapture?.(pointerId);
      } catch {
        // Fallback to window listeners if element pointer capture is unavailable.
      }
    },
    [enabled, clearPending],
  );

  const cancelDrag = useCallback(() => {
    clearPending(false);
  }, [clearPending]);

  const suppressRowTap = useCallback(() => {
    suppressRowClickUntilRef.current = performance.now() + 300;
  }, []);

  const shouldIgnoreRowClick = useCallback(
    () => performance.now() < suppressRowClickUntilRef.current,
    [],
  );

  return {
    drag,
    startCardPointer,
    cancelDrag,
    suppressRowTap,
    shouldIgnoreRowClick,
  };
}
