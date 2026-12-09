import { describe, expect, it } from 'vitest';
import { createDeck, createRng, makeCard, parseCards, shuffleInPlace } from '../cards';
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
  evaluateBoard,
  midRoyalty,
  scoreCategory,
  scoreShowdown,
  topRoyalty,
} from '../evaluator';

/** Simple independent reference 5-card evaluator using rank histograms. */
function referenceEval5(c0: number, c1: number, c2: number, c3: number, c4: number): number {
  const cards = [c0, c1, c2, c3, c4];
  const ranks = cards.map((c) => (c >> 2) + 2).sort((a, b) => b - a);
  const isFlush = cards.every((c) => (c & 3) === (cards[0] & 3));

  const counts = new Map<number, number>();
  for (const r of ranks) counts.set(r, (counts.get(r) ?? 0) + 1);
  const groups = [...counts.entries()].sort((a, b) => b[1] - a[1] || b[0] - a[0]);

  let straightHigh = 0;
  if (groups.length === 5) {
    if (ranks[0] - ranks[4] === 4) {
      straightHigh = ranks[0];
    } else if (
      ranks[0] === 14 &&
      ranks[1] === 5 &&
      ranks[2] === 4 &&
      ranks[3] === 3 &&
      ranks[4] === 2
    ) {
      straightHigh = 5;
    }
  }

  let cat = CAT_HIGH_CARD;
  let kickers: number[] = [];

  if (isFlush && straightHigh > 0) {
    cat = CAT_STRAIGHT_FLUSH;
    kickers = [straightHigh];
  } else if (groups[0][1] === 4) {
    cat = CAT_QUADS;
    kickers = [groups[0][0], groups[1][0]];
  } else if (groups[0][1] === 3 && groups[1][1] === 2) {
    cat = CAT_FULL_HOUSE;
    kickers = [groups[0][0], groups[1][0]];
  } else if (isFlush) {
    cat = CAT_FLUSH;
    kickers = ranks;
  } else if (straightHigh > 0) {
    cat = CAT_STRAIGHT;
    kickers = [straightHigh];
  } else if (groups[0][1] === 3) {
    cat = CAT_TRIPS;
    kickers = [groups[0][0], groups[1][0], groups[2][0]];
  } else if (groups[0][1] === 2 && groups[1][1] === 2) {
    cat = CAT_TWO_PAIR;
    kickers = [groups[0][0], groups[1][0], groups[2][0]];
  } else if (groups[0][1] === 2) {
    cat = CAT_ONE_PAIR;
    kickers = [groups[0][0], groups[1][0], groups[2][0], groups[3][0]];
  } else {
    cat = CAT_HIGH_CARD;
    kickers = ranks;
  }

  let out = cat << 20;
  for (let i = 0; i < kickers.length; i++) {
    out |= kickers[i] << (16 - i * 4);
  }
  return out;
}

function permutations<T>(arr: T[]): T[][] {
  if (arr.length <= 1) return [arr.slice()];
  const res: T[][] = [];
  for (let i = 0; i < arr.length; i++) {
    const rest = arr.slice(0, i).concat(arr.slice(i + 1));
    for (const p of permutations(rest)) {
      res.push([arr[i], ...p]);
    }
  }
  return res;
}

describe('evaluator', () => {
  it('handles all 120 permutations of every duplicate pattern identically', () => {
    const testHands = [
      parseCards('As Ah Ad Ac Ks'), // Quad A + K (XXXXY)
      parseCards('2s 2h 2d 2c As'), // Quad 2 + A (YXXXX)
      parseCards('Ks Kh Kd Qs Qh'), // Full house K over Q
      parseCards('4s 4h Js Jd Jc'), // Full house J over 4
      parseCards('As Ah Ad 9c 3s'), // Trips high
      parseCards('Kd 7s 7h 7c 2d'), // Trips mid
      parseCards('As Qd 5c 5h 5s'), // Trips low
      parseCards('As Ah Kd Kc 4s'), // Two pair high-mid
      parseCards('As Ad 9s 4c 4h'), // Two pair high-low
      parseCards('Kd 8s 8h 3c 3s'), // Two pair mid-low
      parseCards('As Ah Kd Jc 4s'), // One pair pos 0-1
      parseCards('As 9h 9d 5c 2s'), // One pair pos 1-2
      parseCards('As Kd 7c 7h 2s'), // One pair pos 2-3
      parseCards('As Kd Qs 3c 3h'), // One pair pos 3-4
    ];

    for (const h of testHands) {
      const expected = referenceEval5(h[0], h[1], h[2], h[3], h[4]);
      for (const p of permutations(h)) {
        expect(eval5(p[0], p[1], p[2], p[3], p[4])).toBe(expected);
      }
    }
  });

  it('matches reference evaluator on 20,000 random 5-card hands', () => {
    const rng = createRng(987654);
    const deck = createDeck();
    for (let i = 0; i < 20000; i++) {
      shuffleInPlace(deck, rng);
      const actual = eval5(deck[0], deck[1], deck[2], deck[3], deck[4]);
      const ref = referenceEval5(deck[0], deck[1], deck[2], deck[3], deck[4]);
      expect(actual).toBe(ref);
    }
  });

  it('orders wheel, straight, flush, straight flush, and royal flush accurately', () => {
    const wheel = eval5(...(parseCards('As 2d 3c 4h 5s') as [number, number, number, number, number]));
    const sixHigh = eval5(...(parseCards('2s 3d 4c 5h 6s') as [number, number, number, number, number]));
    const broadway = eval5(...(parseCards('As Kd Qc Jh Ts') as [number, number, number, number, number]));
    const wheelSF = eval5(...(parseCards('As 2s 3s 4s 5s') as [number, number, number, number, number]));
    const kingSF = eval5(...(parseCards('Ks Qs Js Ts 9s') as [number, number, number, number, number]));
    const royal = eval5(...(parseCards('As Ks Qs Js Ts') as [number, number, number, number, number]));
    const aceHigh = eval5(...(parseCards('As Kd Qc Jh 9s') as [number, number, number, number, number]));

    expect(scoreCategory(wheel)).toBe(CAT_STRAIGHT);
    expect(scoreCategory(wheelSF)).toBe(CAT_STRAIGHT_FLUSH);
    expect(wheel).toBeGreaterThan(aceHigh);
    expect(sixHigh).toBeGreaterThan(wheel);
    expect(broadway).toBeGreaterThan(sixHigh);
    expect(kingSF).toBeGreaterThan(wheelSF);
    expect(royal).toBeGreaterThan(kingSF);
    expect(midRoyalty(royal)).toBe(50);
    expect(midRoyalty(kingSF)).toBe(30);
    expect(botRoyalty(royal)).toBe(25);
    expect(botRoyalty(kingSF)).toBe(15);
  });

  it('evaluates 3-card Top hands without straights or flushes and checks OFC foul boundaries', () => {
    // AKQ suited on Top is ONLY Ace-High, not straight or flush!
    const topAKQs = eval3(...(parseCards('As Ks Qs') as [number, number, number]));
    expect(scoreCategory(topAKQs)).toBe(CAT_HIGH_CARD);
    expect(topRoyalty(topAKQs)).toBe(0);

    // Royalties on Top
    expect(topRoyalty(eval3(makeCard(5, 0), makeCard(5, 1), makeCard(14, 2)))).toBe(0);
    expect(topRoyalty(eval3(makeCard(6, 0), makeCard(6, 1), makeCard(2, 2)))).toBe(1);
    expect(topRoyalty(eval3(makeCard(12, 0), makeCard(12, 1), makeCard(3, 2)))).toBe(7);
    expect(topRoyalty(eval3(makeCard(14, 0), makeCard(14, 1), makeCard(13, 2)))).toBe(9);
    expect(topRoyalty(eval3(makeCard(2, 0), makeCard(2, 1), makeCard(2, 2)))).toBe(10);
    expect(topRoyalty(eval3(makeCard(14, 0), makeCard(14, 1), makeCard(14, 2)))).toBe(22);

    // Top AA-K vs Mid AA-4-3-2 -> FOUL (kicker K > 4)
    const fouledBoard = evaluateBoard(
      parseCards('As Ah Kd'),
      parseCards('Ad Ac 4s 3h 2c'),
      parseCards('Ks Kh Kd 9s 9c'),
    );
    expect(fouledBoard.fouled).toBe(true);
    expect(fouledBoard.totalRoyalty).toBe(0);
    expect(fouledBoard.qualifiesFL).toBe(false);

    // Top AA-K vs Mid AA-K-4-2 -> VALID!
    const validBoard = evaluateBoard(
      parseCards('As Ah Kd'),
      parseCards('Ad Ac Ks 4h 2c'),
      parseCards('Qs Qh Qd 9s 9c'),
    );
    expect(validBoard.fouled).toBe(false);
    expect(validBoard.qualifiesFL).toBe(true);
    expect(validBoard.flEntryCards).toBe(16); // Progressive AA -> 16 cards

    // Equal hands between rows is NOT a foul
    const tiedRows = evaluateBoard(
      parseCards('As Kd Qc'),
      parseCards('Ah Ks Qd 5c 2s'),
      parseCards('2h 2d 9c 7s 4h'),
    );
    expect(tiedRows.fouled).toBe(false);
  });

  it('scores showdowns, scoops, fouls, and FL stay rules properly', () => {
    const strong = evaluateBoard(
      parseCards('Qs Qd 2c'),
      parseCards('Ks Kd Jh Jc 4s'),
      parseCards('As Ah Ad Ac 3s'),
      'pineapple',
      'progressive',
    );
    expect(strong.fouled).toBe(false);
    expect(strong.topRoyalty).toBe(7);
    expect(strong.midRoyalty).toBe(0);
    expect(strong.botRoyalty).toBe(10);
    expect(strong.staysFL).toBe(true); // Quads on Bottom stays FL!
    expect(strong.flEntryCards).toBe(14); // QQ progressive -> 14

    const weak = evaluateBoard(
      parseCards('Js 9d 4c'),
      parseCards('8s 8d 5c 3h 2s'),
      parseCards('Ts Td 9c 7h 6s'),
      'pineapple',
      'progressive',
    );
    const sd = scoreShowdown(strong, weak);
    expect(sd.rowResults).toEqual([1, 1, 1]);
    expect(sd.scoopBonus).toBe(3);
    expect(sd.royaltyDiff).toBe(17);
    expect(sd.totalP0).toBe(23);

    const fouled = evaluateBoard(
      parseCards('As Ah Kd'),
      parseCards('2s 3d 4c 7h 9s'),
      parseCards('Ks Kd Qh Qc 5s'),
    );
    expect(fouled.fouled).toBe(true);
    const sdFoul = scoreShowdown(strong, fouled);
    expect(sdFoul.foulBonus).toBe(6);
    expect(sdFoul.totalP0).toBe(6 + strong.totalRoyalty);

    const doubleFoul = scoreShowdown(fouled, fouled);
    expect(doubleFoul.totalP0).toBe(0);
  });
});
