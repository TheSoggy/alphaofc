/**
 * Canonical integer card representation (0..51) and deterministic RNG helpers.
 *
 * Card encoding:
 *   rankIdx = card >> 2        (0 = '2' .. 12 = 'A')
 *   rank    = (card >> 2) + 2  (2..14)
 *   suit    = card & 3         (0 = clubs, 1 = diamonds, 2 = hearts, 3 = spades)
 */

export type Card = number;
export const JOKER_BLACK = 52;
export const JOKER_RED = 53;
export const isJoker = (card: Card): boolean => card === JOKER_BLACK || card === JOKER_RED;

export const RANK_CHARS = '23456789TJQKA';
export const SUIT_CHARS = 'cdhs';
export const SUIT_SYMBOLS = ['♣', '♦', '♥', '♠'] as const;
export const SUIT_NAMES = ['clubs', 'diamonds', 'hearts', 'spades'] as const;

export function rankIdx(card: Card): number {
  return card >> 2;
}

export function rankOf(card: Card): number {
  return (card >> 2) + 2;
}

export function suitOf(card: Card): number {
  return card & 3;
}

export function makeCard(rank2to14: number, suit0to3: number): Card {
  return ((rank2to14 - 2) << 2) | suit0to3;
}

export function rankLabel(rank2to14: number): string {
  return RANK_CHARS[rank2to14 - 2] ?? '?';
}

export function rankWord(rank2to14: number, plural = false): string {
  const words: Record<number, [string, string]> = {
    2: ['Two', 'Twos'],
    3: ['Three', 'Threes'],
    4: ['Four', 'Fours'],
    5: ['Five', 'Fives'],
    6: ['Six', 'Sixes'],
    7: ['Seven', 'Sevens'],
    8: ['Eight', 'Eights'],
    9: ['Nine', 'Nines'],
    10: ['Ten', 'Tens'],
    11: ['Jack', 'Jacks'],
    12: ['Queen', 'Queens'],
    13: ['King', 'Kings'],
    14: ['Ace', 'Aces'],
  };
  const pair = words[rank2to14];
  return pair ? (plural ? pair[1] : pair[0]) : String(rank2to14);
}

export function cardToString(card: Card): string {
  if (isJoker(card)) return card === JOKER_BLACK ? 'Xb' : 'Xr';
  return RANK_CHARS[card >> 2] + SUIT_CHARS[card & 3];
}

export function cardToDisplay(card: Card): string {
  if (isJoker(card)) return card === JOKER_BLACK ? '🃏' : '🃏';
  return RANK_CHARS[card >> 2] + SUIT_SYMBOLS[card & 3];
}

export function parseCard(str: string): Card {
  const s = str.trim();
  if (/^(Xb|XB|joker|JOKER)$/i.test(s)) return JOKER_BLACK;
  if (/^Xr$/i.test(s)) return JOKER_RED;
  if (s.length !== 2) {
    throw new Error(`Invalid card string: "${str}"`);
  }
  const r = RANK_CHARS.indexOf(s[0].toUpperCase());
  const suitLower = s[1].toLowerCase();
  let suit = SUIT_CHARS.indexOf(suitLower);
  if (suit < 0) {
    suit = SUIT_SYMBOLS.indexOf(s[1] as (typeof SUIT_SYMBOLS)[number]);
  }
  if (r < 0 || suit < 0) {
    throw new Error(`Invalid card string: "${str}"`);
  }
  return (r << 2) | suit;
}

export function parseCards(str: string): Card[] {
  const tokens = str.trim().split(/[\s,]+/).filter(Boolean);
  return tokens.map(parseCard);
}

export function createDeck(): Card[] {
  const deck = new Array<Card>(52);
  for (let i = 0; i < 52; i++) {
    deck[i] = i;
  }
  return deck;
}

export function createJokerDeck(): Card[] {
  return [...createDeck(), JOKER_BLACK, JOKER_RED];
}

/** Fast deterministic PRNG (Mulberry32). */
export type Rng = () => number;

export function createRng(seed: number): Rng {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function shuffleInPlace<T>(arr: T[], rng: Rng): T[] {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = (rng() * (i + 1)) | 0;
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
  return arr;
}
