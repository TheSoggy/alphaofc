import { describe, expect, it } from 'vitest';
import {
  pickDropTarget,
  resolvePointerRelease,
  shouldAcceptEmptySlotTap,
} from '../../hooks/useCardDrag';
import type { DraftPlacement } from '../../types/ui';
import {
  applyDraftPlacement,
  getBoardSlotKey,
  removeDraftCard,
  sanitizeDraftPlacements,
} from '../../utils/draftPlacement';
import { parseCards } from '../cards';
import type { Board } from '../types';

const emptyBoard = (): Board => ({ top: [], mid: [], bot: [] });

describe('applyDraftPlacement & removeDraftCard', () => {
  it('treats repeated rapid drops of the same card onto the same row as no-ops without duplicates or extra slot fills', () => {
    const dealtCards = parseCards('As Ks Qs');
    const [c0] = dealtCards;
    const committedBoard = emptyBoard();

    let draft: DraftPlacement[] = [];
    const first = applyDraftPlacement(draft, {
      card: c0,
      targetRow: 2,
      committedBoard,
      dealtCards,
      placeCount: 2,
    });
    expect(first.changed).toBe(true);
    expect(first.next).toEqual([{ card: c0, row: 2 }]);
    draft = first.next;

    for (let i = 0; i < 10; i++) {
      const repeat = applyDraftPlacement(draft, {
        card: c0,
        targetRow: 2,
        committedBoard,
        dealtCards,
        placeCount: 2,
      });
      expect(repeat.changed).toBe(false);
      expect(repeat.next).toBe(draft);
      expect(repeat.next).toHaveLength(1);
    }
  });

  it('keeps a single entry when rapidly moving the same card across rows', () => {
    const dealtCards = parseCards('Ah Kh Qh Jh Th');
    const [c0] = dealtCards;
    const committedBoard = emptyBoard();

    let draft: DraftPlacement[] = [];
    for (const targetRow of [2, 1, 0, 2, 1] as const) {
      const res = applyDraftPlacement(draft, {
        card: c0,
        targetRow,
        committedBoard,
        dealtCards,
        placeCount: 5,
      });
      expect(res.changed).toBe(true);
      expect(res.next).toEqual([{ card: c0, row: targetRow }]);
      draft = res.next;
    }
  });

  it('rejects undealt cards and stale cards already committed on the board', () => {
    const [committed0, committed1, staleCard, dealt0, dealt1, dealt2] =
      parseCards('As Ad Kc Qh Jh Th');
    const committedBoard: Board = {
      top: [committed0],
      mid: [committed1],
      bot: [],
    };
    const dealtCards = [dealt0, dealt1, dealt2];

    const onCommitted = applyDraftPlacement([], {
      card: committed0,
      targetRow: 2,
      committedBoard,
      dealtCards,
      placeCount: 2,
    });
    expect(onCommitted.changed).toBe(false);
    expect(onCommitted.next).toEqual([]);

    const onUndealt = applyDraftPlacement([], {
      card: staleCard,
      targetRow: 2,
      committedBoard,
      dealtCards,
      placeCount: 2,
    });
    expect(onUndealt.changed).toBe(false);
    expect(onUndealt.next).toEqual([]);
  });

  it('enforces 3/5/5 row capacities and street placeCount limits (2, 5, 13)', () => {
    const cards = parseCards('2c 3c 4c 5c 6c 7c 8c 9c Tc Jc Qc Kc Ac 2d 3d 4d 5d');
    const fullTopBoard: Board = {
      top: [cards[0], cards[1], cards[2]],
      mid: [cards[3], cards[4], cards[5], cards[6]],
      bot: [cards[7], cards[8], cards[9], cards[10], cards[11]],
    };
    const streetDealt = [cards[12], cards[13], cards[14]];

    // Top is full (3/3), Bot is full (5/5), Mid has 1 open (4/5).
    expect(
      applyDraftPlacement([], {
        card: streetDealt[0],
        targetRow: 0,
        committedBoard: fullTopBoard,
        dealtCards: streetDealt,
        placeCount: 2,
      }).changed,
    ).toBe(false);

    expect(
      applyDraftPlacement([], {
        card: streetDealt[0],
        targetRow: 2,
        committedBoard: fullTopBoard,
        dealtCards: streetDealt,
        placeCount: 2,
      }).changed,
    ).toBe(false);

    const midPlace = applyDraftPlacement([], {
      card: streetDealt[0],
      targetRow: 1,
      committedBoard: fullTopBoard,
      dealtCards: streetDealt,
      placeCount: 2,
    });
    expect(midPlace.changed).toBe(true);
    expect(
      applyDraftPlacement(midPlace.next, {
        card: streetDealt[1],
        targetRow: 1,
        committedBoard: fullTopBoard,
        dealtCards: streetDealt,
        placeCount: 2,
      }).changed,
    ).toBe(false);

    // Street placeCount = 2 rejects 3rd distinct card even with open slots.
    const empty = emptyBoard();
    let sDraft: DraftPlacement[] = applyDraftPlacement([], {
      card: streetDealt[0],
      targetRow: 2,
      committedBoard: empty,
      dealtCards: streetDealt,
      placeCount: 2,
    }).next;
    sDraft = applyDraftPlacement(sDraft, {
      card: streetDealt[1],
      targetRow: 2,
      committedBoard: empty,
      dealtCards: streetDealt,
      placeCount: 2,
    }).next;
    const thirdCard = applyDraftPlacement(sDraft, {
      card: streetDealt[2],
      targetRow: 1,
      committedBoard: empty,
      dealtCards: streetDealt,
      placeCount: 2,
    });
    expect(thirdCard.changed).toBe(false);
    expect(thirdCard.next).toHaveLength(2);

    // Street 1 placeCount = 5 and Fantasyland placeCount = 13.
    const flDealt = cards.slice(0, 14);
    let flDraft: DraftPlacement[] = [];
    for (let i = 0; i < 3; i++) {
      flDraft = applyDraftPlacement(flDraft, {
        card: flDealt[i],
        targetRow: 0,
        committedBoard: empty,
        dealtCards: flDealt,
        placeCount: 13,
      }).next;
    }
    for (let i = 3; i < 8; i++) {
      flDraft = applyDraftPlacement(flDraft, {
        card: flDealt[i],
        targetRow: 1,
        committedBoard: empty,
        dealtCards: flDealt,
        placeCount: 13,
      }).next;
    }
    for (let i = 8; i < 13; i++) {
      flDraft = applyDraftPlacement(flDraft, {
        card: flDealt[i],
        targetRow: 2,
        committedBoard: empty,
        dealtCards: flDealt,
        placeCount: 13,
      }).next;
    }
    expect(flDraft).toHaveLength(13);
    expect(
      applyDraftPlacement(flDraft, {
        card: flDealt[13],
        targetRow: 2,
        committedBoard: empty,
        dealtCards: flDealt,
        placeCount: 13,
      }).changed,
    ).toBe(false);
  });

  it('handles cross-row swaps, same-row reorders, tray-to-draft replacement, and invalid swaps safely', () => {
    const [committed, a, b, c] = parseCards('2s As Ks Qs');
    const committedBoard: Board = { top: [committed], mid: [], bot: [] };
    const dealtCards = [a, b, c];

    const initial: DraftPlacement[] = [
      { card: a, row: 0 },
      { card: b, row: 2 },
    ];

    // Cross-row swap between two draft cards preserves count & swaps rows.
    const swapped = applyDraftPlacement(initial, {
      card: a,
      targetRow: 2,
      swapTargetCard: b,
      committedBoard,
      dealtCards,
      placeCount: 2,
    });
    expect(swapped.changed).toBe(true);
    expect(swapped.next).toEqual([
      { card: b, row: 0 },
      { card: a, row: 2 },
    ]);

    // Same-row reorder swaps positions within row 2 without duplicates.
    const sameRowInitial: DraftPlacement[] = [
      { card: a, row: 2 },
      { card: b, row: 2 },
    ];
    const reordered = applyDraftPlacement(sameRowInitial, {
      card: a,
      targetRow: 2,
      swapTargetCard: b,
      committedBoard,
      dealtCards,
      placeCount: 2,
    });
    expect(reordered.changed).toBe(true);
    expect(reordered.next).toEqual([
      { card: b, row: 2 },
      { card: a, row: 2 },
    ]);

    // Tray card dropped onto draft card replaces it at the same length.
    const replaced = applyDraftPlacement(initial, {
      card: c,
      targetRow: 0,
      swapTargetCard: a,
      committedBoard,
      dealtCards,
      placeCount: 2,
    });
    expect(replaced.changed).toBe(true);
    expect(replaced.next).toEqual([
      { card: c, row: 0 },
      { card: b, row: 2 },
    ]);
    expect(replaced.next).toHaveLength(2);

    // Self-swap onto same row is an idempotent no-op.
    const selfSwap = applyDraftPlacement(initial, {
      card: a,
      targetRow: 0,
      swapTargetCard: a,
      committedBoard,
      dealtCards,
      placeCount: 2,
    });
    expect(selfSwap.changed).toBe(false);

    // Swapping onto a committed card falls back to normal row drop (rejected if target row is same/full).
    const swapCommitted = applyDraftPlacement(initial, {
      card: a,
      targetRow: 0,
      swapTargetCard: committed,
      committedBoard,
      dealtCards,
      placeCount: 2,
    });
    expect(swapCommitted.changed).toBe(false);
    expect(swapCommitted.next).toEqual(initial);
  });

  it('removeDraftCard removes cleanly, no-ops when absent, and allows re-placing', () => {
    const dealtCards = parseCards('As Ks Qs');
    const [a] = dealtCards;
    const committedBoard = emptyBoard();

    const placed = applyDraftPlacement([], {
      card: a,
      targetRow: 1,
      committedBoard,
      dealtCards,
      placeCount: 2,
    }).next;

    const removed = removeDraftCard(placed, a);
    expect(removed.changed).toBe(true);
    expect(removed.next).toEqual([]);

    const absent = removeDraftCard(removed.next, a);
    expect(absent.changed).toBe(false);
    expect(absent.next).toBe(removed.next);

    const replaced = applyDraftPlacement(absent.next, {
      card: a,
      targetRow: 0,
      committedBoard,
      dealtCards,
      placeCount: 2,
    });
    expect(replaced.changed).toBe(true);
    expect(replaced.next).toEqual([{ card: a, row: 0 }]);
  });
});

describe('pickDropTarget', () => {
  it('skips draggedCard to avoid self-shadowing and resolves row, swapCard, and tray', () => {
    const hitSelfOverOther = pickDropTarget(
      [
        { dataset: { dropCard: '51' } },
        { dataset: { dropCard: '47' } },
        { dataset: { dropRow: '2' } },
      ],
      51,
    );
    expect(hitSelfOverOther).toEqual({
      row: 2,
      swapCard: 47,
      tray: false,
    });

    const hitTray = pickDropTarget(
      [{ dataset: { dropCard: '51' } }, { dataset: { dropTray: 'true' } }],
      51,
    );
    expect(hitTray).toEqual({
      row: null,
      swapCard: undefined,
      tray: true,
    });

    const invalidDataset = pickDropTarget([
      { dataset: { dropCard: 'not-a-number', dropRow: '9' } },
    ]);
    expect(invalidDataset).toEqual({
      row: null,
      swapCard: undefined,
      tray: false,
    });
  });
});

describe('resolvePointerRelease', () => {
  it('returns board draft cards dragged off-row to the tray even without hitting the tray box', () => {
    expect(
      resolvePointerRelease({
        card: 42,
        fromBoard: true,
        active: true,
        startX: 120,
        startY: 200,
        endX: 120,
        endY: 320,
        hit: { row: null, swapCard: undefined, tray: false },
      }),
    ).toEqual({ kind: 'dropToTray', card: 42 });
  });

  it('treats fast flicks with distance >= 6px as drags even if active was not set in pointermove', () => {
    expect(
      resolvePointerRelease({
        card: 18,
        fromBoard: false,
        active: false,
        startX: 100,
        startY: 400,
        endX: 102,
        endY: 320,
        hit: { row: 1, swapCard: 25, tray: false },
      }),
    ).toEqual({ kind: 'dropToRow', card: 18, row: 1, swapCard: 25 });

    expect(
      resolvePointerRelease({
        card: 18,
        fromBoard: true,
        active: false,
        startX: 100,
        startY: 200,
        endX: 100,
        endY: 250,
        hit: { row: null, swapCard: undefined, tray: false },
      }),
    ).toEqual({ kind: 'dropToTray', card: 18 });
  });

  it('treats tiny movements (<6px) without active drag as taps', () => {
    expect(
      resolvePointerRelease({
        card: 12,
        fromBoard: true,
        active: false,
        startX: 100,
        startY: 200,
        endX: 103,
        endY: 202,
        hit: { row: 1, swapCard: undefined, tray: false },
      }),
    ).toEqual({ kind: 'tap', card: 12, fromBoard: true });
  });

  it('cancels when a tray card is dropped outside all rows', () => {
    expect(
      resolvePointerRelease({
        card: 9,
        fromBoard: false,
        active: true,
        startX: 100,
        startY: 450,
        endX: 40,
        endY: 440,
        hit: { row: null, swapCard: undefined, tray: false },
      }),
    ).toEqual({ kind: 'cancel' });
  });
});

describe('shouldAcceptEmptySlotTap', () => {
  it('accepts a clean tap within 10px on the same empty slot and pointerId', () => {
    expect(
      shouldAcceptEmptySlotTap({
        tap: { row: 1, pointerId: 7, x: 200, y: 150 },
        row: 1,
        pointerId: 7,
        endX: 206,
        endY: 156,
        dragging: false,
        suppressed: false,
      }),
    ).toBe(true);
  });

  it('rejects releases over empty slots when pointerdown did not originate in that slot (e.g., locked/draft card drag)', () => {
    expect(
      shouldAcceptEmptySlotTap({
        tap: null,
        row: 1,
        pointerId: 7,
        endX: 200,
        endY: 150,
        dragging: false,
        suppressed: false,
      }),
    ).toBe(false);
  });

  it('rejects mismatched row or pointerId', () => {
    expect(
      shouldAcceptEmptySlotTap({
        tap: { row: 0, pointerId: 7, x: 200, y: 150 },
        row: 1,
        pointerId: 7,
        endX: 200,
        endY: 150,
        dragging: false,
        suppressed: false,
      }),
    ).toBe(false);

    expect(
      shouldAcceptEmptySlotTap({
        tap: { row: 1, pointerId: 7, x: 200, y: 150 },
        row: 1,
        pointerId: 8,
        endX: 200,
        endY: 150,
        dragging: false,
        suppressed: false,
      }),
    ).toBe(false);
  });

  it('rejects finger travel > 10px, active dragging, or suppressed post-drag window', () => {
    expect(
      shouldAcceptEmptySlotTap({
        tap: { row: 2, pointerId: 1, x: 100, y: 100 },
        row: 2,
        pointerId: 1,
        endX: 112,
        endY: 100,
        dragging: false,
        suppressed: false,
      }),
    ).toBe(false);

    expect(
      shouldAcceptEmptySlotTap({
        tap: { row: 2, pointerId: 1, x: 100, y: 100 },
        row: 2,
        pointerId: 1,
        endX: 100,
        endY: 100,
        dragging: true,
        suppressed: false,
      }),
    ).toBe(false);

    expect(
      shouldAcceptEmptySlotTap({
        tap: { row: 2, pointerId: 1, x: 100, y: 100 },
        row: 2,
        pointerId: 1,
        endX: 100,
        endY: 100,
        dragging: false,
        suppressed: true,
      }),
    ).toBe(false);
  });
});

describe('getBoardSlotKey & sanitizeDraftPlacements', () => {
  it('produces globally disjoint keys for all cards 0..51 alongside empty/hidden slots', () => {
    for (const [rowId, cap] of [
      [0, 3],
      [1, 5],
      [2, 5],
    ] as const) {
      for (let card = 0; card < 52; card++) {
        for (let pos = 0; pos < cap; pos++) {
          const keys = new Set<string>();
          for (let s = 0; s < cap; s++) {
            const c = s === pos ? card : undefined;
            keys.add(getBoardSlotKey(rowId, s, c, false));
          }
          expect(keys.size).toBe(cap);

          const hiddenKeys = new Set<string>();
          for (let s = 0; s < cap; s++) {
            const c = s <= pos ? card + s : undefined;
            hiddenKeys.add(getBoardSlotKey(rowId, s, c, true));
          }
          expect(hiddenKeys.size).toBe(cap);
        }
      }
    }
  });

  it('sanitizes Coach candidate toggles including cards 0..4 and strips invalid entries', () => {
    // Include card IDs 0..4 (2c, 2d, 2h, 2s, 3c) plus higher card IDs
    const [c2c, c2d, c2h, c2s, c3c, cAs] = parseCards('2c 2d 2h 2s 3c As');
    const committedBoard: Board = {
      top: [c2c],
      mid: [],
      bot: [cAs],
    };
    const dealtCards = [c2d, c2h, c2s];

    const line1: DraftPlacement[] = [
      { card: c2d, row: 1 },
      { card: c2h, row: 2 },
    ];
    const line2: DraftPlacement[] = [
      { card: c2h, row: 1 },
      { card: c2s, row: 0 },
    ];

    expect(
      sanitizeDraftPlacements(line1, { committedBoard, dealtCards, placeCount: 2 }),
    ).toEqual(line1);
    expect(
      sanitizeDraftPlacements(line2, { committedBoard, dealtCards, placeCount: 2 }),
    ).toEqual(line2);

    const polluted: DraftPlacement[] = [
      { card: c2c, row: 0 }, // already committed
      { card: c3c, row: 1 }, // not dealt
      { card: c2d, row: 1 }, // valid #1
      { card: c2d, row: 2 }, // duplicate card
      { card: c2h, row: 2 }, // valid #2
      { card: c2s, row: 0 }, // exceeds placeCount=2
    ];
    expect(
      sanitizeDraftPlacements(polluted, { committedBoard, dealtCards, placeCount: 2 }),
    ).toEqual([
      { card: c2d, row: 2 },
      { card: c2h, row: 2 },
    ]);
  });
});



