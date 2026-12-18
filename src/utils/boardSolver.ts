import {
  cardToString,
  createDeck,
  createJokerDeck,
  createRng,
  isJoker,
  parseCard,
  shuffleInPlace,
  type Card,
} from '../engine/cards';
import {
  applyNormalMove,
  boardCardCount,
  buildBotObservation,
  cloneBoard,
  createMatchState,
  dealNewHand,
  emptyBoard,
  getLegalActionSpec,
} from '../engine/game';
import { fastSelectMove, updateLiveDeckFromLists } from '../engine/heuristic';
import type {
  Board,
  BotObservation,
  FLMode,
  NumPlayers,
  OpponentObservation,
  PlayerId,
  RowId,
} from '../engine/types';
import { ROW_CAPACITY } from '../engine/types';

export interface SolverOpponentInput {
  board: Board;
  inFL: boolean;
  flCardCount: number;
}

export interface SolverBoardState {
  numPlayers: NumPlayers;
  flMode: FLMode;
  jokers: boolean;
  button: PlayerId;
  heroInFL: boolean;
  heroBoard: Board;
  heroDiscards: Card[];
  dealtCards: Card[];
  opponents: [SolverOpponentInput, SolverOpponentInput];
}

export type SolverValidationResult =
  | {
      ok: true;
      obs: BotObservation;
      street: number;
      streetLabel: string;
      usedCards: Set<Card>;
    }
  | {
      ok: false;
      error: string;
      usedCards: Set<Card>;
    };

export function createEmptySolverState(
  numPlayers: NumPlayers = 2,
  flMode: FLMode = 'progressive',
  jokers = false,
): SolverBoardState {
  return {
    numPlayers,
    flMode,
    jokers,
    button: (numPlayers - 1) as PlayerId,
    heroInFL: false,
    heroBoard: emptyBoard(),
    heroDiscards: [],
    dealtCards: [],
    opponents: [
      { board: emptyBoard(), inFL: false, flCardCount: 14 },
      { board: emptyBoard(), inFL: false, flCardCount: 14 },
    ],
  };
}

export function inferOppStreetFromCount(cardCount: number): number {
  if (cardCount <= 0) return 0;
  if (cardCount <= 5) return 1;
  return Math.min(5, Math.ceil((cardCount - 3) / 2));
}

export function collectSolverUsedCards(state: SolverBoardState): Card[] {
  const cards: Card[] = [
    ...state.heroBoard.top,
    ...state.heroBoard.mid,
    ...state.heroBoard.bot,
    ...state.heroDiscards,
    ...state.dealtCards,
  ];
  const oppCount = state.numPlayers - 1;
  for (let i = 0; i < oppCount; i++) {
    const opp = state.opponents[i];
    if (!opp.inFL) {
      cards.push(...opp.board.top, ...opp.board.mid, ...opp.board.bot);
    }
  }
  return cards;
}

export function validateAndBuildSolverObservation(
  state: SolverBoardState,
): SolverValidationResult {
  const allCards = collectSolverUsedCards(state);
  if (!state.jokers && allCards.some(isJoker)) {
    return {
      ok: false,
      error: 'Enable Jokers to use joker cards in this spot.',
      usedCards: new Set(allCards),
    };
  }
  const seen = new Set<Card>();
  const dups: Card[] = [];
  for (const c of allCards) {
    if (seen.has(c)) {
      if (!dups.includes(c)) dups.push(c);
    } else {
      seen.add(c);
    }
  }
  if (dups.length > 0) {
    return {
      ok: false,
      error: `Duplicate card(s): ${dups.map(cardToString).join(' ')}`,
      usedCards: seen,
    };
  }

  const checkRowCaps = (label: string, b: Board): string | null => {
    if (b.top.length > ROW_CAPACITY[0]) return `${label} Top exceeds 3 cards.`;
    if (b.mid.length > ROW_CAPACITY[1]) return `${label} Mid exceeds 5 cards.`;
    if (b.bot.length > ROW_CAPACITY[2]) return `${label} Bot exceeds 5 cards.`;
    return null;
  };

  const heroRowErr = checkRowCaps('Hero', state.heroBoard);
  if (heroRowErr) return { ok: false, error: heroRowErr, usedCards: seen };

  const oppCount = state.numPlayers - 1;
  for (let i = 0; i < oppCount; i++) {
    const opp = state.opponents[i];
    if (!opp.inFL) {
      const oppErr = checkRowCaps(`Opponent ${i + 1}`, opp.board);
      if (oppErr) return { ok: false, error: oppErr, usedCards: seen };
    }
  }

  const btn = (state.button % state.numPlayers) as PlayerId;
  const opponentsObs: OpponentObservation[] = [];
  for (let i = 0; i < oppCount; i++) {
    const opp = state.opponents[i];
    const seat = (i + 1) as PlayerId;
    const cnt = boardCardCount(opp.board);
    opponentsObs.push({
      playerIndex: seat,
      board: opp.inFL ? emptyBoard() : cloneBoard(opp.board),
      inFL: opp.inFL,
      flCardCount: opp.inFL ? Math.max(13, Math.min(17, opp.flCardCount || 14)) : 0,
      street: opp.inFL ? 5 : inferOppStreetFromCount(cnt),
    });
  }

  const primaryOpp = opponentsObs[0];

  if (state.heroInFL) {
    if (boardCardCount(state.heroBoard) > 0 || state.heroDiscards.length > 0) {
      return {
        ok: false,
        error: 'Clear Hero board and discards when solving Fantasyland.',
        usedCards: seen,
      };
    }
    if (state.dealtCards.length < 13 || state.dealtCards.length > 17) {
      return {
        ok: false,
        error: `Fantasyland needs 13–17 dealt cards (currently ${state.dealtCards.length}).`,
        usedCards: seen,
      };
    }
    const obs: BotObservation = {
      numPlayers: state.numPlayers,
      gameMode: state.jokers ? 'pineapple-jokers' : 'pineapple',
      flMode: state.flMode,
      playerIndex: 0,
      myBoard: emptyBoard(),
      myDiscards: [],
      myInFL: true,
      opponents: opponentsObs,
      oppBoard: cloneBoard(primaryOpp.board),
      oppInFL: primaryOpp.inFL,
      oppFlCardCount: primaryOpp.flCardCount,
      street: 1,
      dealtCards: state.dealtCards.slice(),
      isLastToActOnStreet: true,
      button: btn,
    };
    return {
      ok: true,
      obs,
      street: 1,
      streetLabel: `Fantasyland (${state.dealtCards.length} cards)`,
      usedCards: seen,
    };
  }

  const heroCount = boardCardCount(state.heroBoard);
  const countToStreet: Record<number, number> = {
    0: 1,
    5: 2,
    7: 3,
    9: 4,
    11: 5,
  };
  const street = countToStreet[heroCount];
  if (!street) {
    return {
      ok: false,
      error: `Hero board has ${heroCount} card(s). Pineapple streets require 0, 5, 7, 9, or 11 cards on board.`,
      usedCards: seen,
    };
  }

  const neededDealt = street === 1 ? 5 : 3;
  if (state.dealtCards.length !== neededDealt) {
    return {
      ok: false,
      error: `Street ${street} requires ${neededDealt} dealt cards (currently ${state.dealtCards.length}).`,
      usedCards: seen,
    };
  }

  const expectedMinDiscards = street - 1;
  if (state.heroDiscards.length > expectedMinDiscards) {
    return {
      ok: false,
      error: `Street ${street} has at most ${expectedMinDiscards} Hero discard(s) (currently ${state.heroDiscards.length}).`,
      usedCards: seen,
    };
  }

  const isLastToAct = opponentsObs.every((o) => o.inFL || o.street >= street);
  const obs: BotObservation = {
    numPlayers: state.numPlayers,
    gameMode: state.jokers ? 'pineapple-jokers' : 'pineapple',
    flMode: state.flMode,
    playerIndex: 0,
    myBoard: cloneBoard(state.heroBoard),
    myDiscards: state.heroDiscards.slice(),
    myInFL: false,
    opponents: opponentsObs,
    oppBoard: cloneBoard(primaryOpp.board),
    oppInFL: primaryOpp.inFL,
    oppFlCardCount: primaryOpp.flCardCount,
    street,
    dealtCards: state.dealtCards.slice(),
    isLastToActOnStreet: isLastToAct,
    button: btn,
  };

  return {
    ok: true,
    obs,
    street,
    streetLabel: `${state.numPlayers}-Max · Street ${street}`,
    usedCards: seen,
  };
}

function tokenizeCardList(raw: string): Card[] {
  const cleaned = raw
    .replace(/10/g, 'T')
    .replace(/[,\[\]]/g, ' ')
    .trim();
  if (!cleaned) return [];
  const chunks = cleaned.split(/\s+/);
  const cards: Card[] = [];
  for (const chunk of chunks) {
    if (chunk.length === 2) {
      cards.push(parseCard(chunk));
    } else if (chunk.length > 2 && chunk.length % 2 === 0) {
      for (let i = 0; i < chunk.length; i += 2) {
        cards.push(parseCard(chunk.slice(i, i + 2)));
      }
    } else {
      throw new Error(`Invalid card token: "${chunk}"`);
    }
  }
  return cards;
}

/**
 * Parse compact multi-player OFC board notation, e.g.:
 * `T:Qs M:JcJd B:AsKs D:Qh7s3s X:2h | O1 T:Ac M:9h9d B:Ts9s | O2 T:Kh M:8c8d`
 */
export function parseQuickBoardText(
  text: string,
  base: SolverBoardState,
): SolverBoardState {
  const sections = text
    .split('|')
    .map((s) => s.trim())
    .filter(Boolean);
  if (sections.length === 0) {
    throw new Error('Board text is empty.');
  }

  const next: SolverBoardState = {
    numPlayers: base.numPlayers,
    flMode: base.flMode,
    jokers: base.jokers,
    button: base.button,
    heroInFL: false,
    heroBoard: emptyBoard(),
    heroDiscards: [],
    dealtCards: [],
    opponents: [
      { board: emptyBoard(), inFL: false, flCardCount: 14 },
      { board: emptyBoard(), inFL: false, flCardCount: 14 },
    ],
  };

  let explicitPlayers: NumPlayers | null = null;
  let sawO2 = false;

  for (let sIdx = 0; sIdx < sections.length; sIdx++) {
    let sec = sections[sIdx];
    let target: 'hero' | 'o1' | 'o2' = sIdx === 0 ? 'hero' : sIdx === 1 ? 'o1' : 'o2';

    const prefixMatch = /^(H|HERO|O1|OPP1|O2|OPP2)\b\s*:?\s*/i.exec(sec);
    if (prefixMatch) {
      const pfx = prefixMatch[1].toUpperCase();
      if (pfx === 'H' || pfx === 'HERO') target = 'hero';
      else if (pfx === 'O1' || pfx === 'OPP1') target = 'o1';
      else {
        target = 'o2';
        sawO2 = true;
      }
      sec = sec.slice(prefixMatch[0].length).trim();
    } else if (target === 'o2') {
      sawO2 = true;
    }

    const tagRe = /\b(JOKERS|T|TOP|M|MID|B|BOT|D|DEALT|X|DISC|DEAD|FL|BTN|P)\s*:/gi;
    const matches = Array.from(sec.matchAll(tagRe));
    for (let i = 0; i < matches.length; i++) {
      const m = matches[i];
      const key = m[1].toUpperCase();
      const valStart = (m.index ?? 0) + m[0].length;
      const valEnd = i + 1 < matches.length ? (matches[i + 1].index ?? sec.length) : sec.length;
      const val = sec.slice(valStart, valEnd).trim();

      if (key === 'JOKERS') {
        next.jokers = /^(1|ON|TRUE|YES)$/i.test(val);
        continue;
      }

      if (key === 'BTN') {
        const up = val.toUpperCase();
        if (up === '0' || up === 'H' || up === 'HERO') next.button = 0;
        else if (up === '1' || up === 'O1') next.button = 1;
        else if (up === '2' || up === 'O2') {
          next.button = 2;
          sawO2 = true;
        }
        continue;
      }
      if (key === 'P') {
        if (val === '2' || val === '3') explicitPlayers = Number(val) as NumPlayers;
        continue;
      }
      if (key === 'FL') {
        const cnt = Math.max(13, Math.min(17, Number.parseInt(val || '14', 10) || 14));
        if (target === 'hero') next.heroInFL = true;
        else if (target === 'o1') {
          next.opponents[0].inFL = true;
          next.opponents[0].flCardCount = cnt;
        } else {
          next.opponents[1].inFL = true;
          next.opponents[1].flCardCount = cnt;
        }
        continue;
      }

      const cards = tokenizeCardList(val);
      const dstBoard =
        target === 'hero'
          ? next.heroBoard
          : target === 'o1'
            ? next.opponents[0].board
            : next.opponents[1].board;

      if (key === 'T' || key === 'TOP') dstBoard.top.push(...cards);
      else if (key === 'M' || key === 'MID') dstBoard.mid.push(...cards);
      else if (key === 'B' || key === 'BOT') dstBoard.bot.push(...cards);
      else if (key === 'D' || key === 'DEALT') next.dealtCards.push(...cards);
      else if (key === 'X' || key === 'DISC' || key === 'DEAD') next.heroDiscards.push(...cards);
    }
  }

  next.numPlayers = explicitPlayers ?? (sawO2 ? 3 : base.numPlayers);
  next.button = (next.button % next.numPlayers) as PlayerId;
  return next;
}

export function formatQuickBoardText(state: SolverBoardState): string {
  const fmtBoard = (b: Board) =>
    [
      b.top.length ? `T:${b.top.map(cardToString).join('')}` : '',
      b.mid.length ? `M:${b.mid.map(cardToString).join('')}` : '',
      b.bot.length ? `B:${b.bot.map(cardToString).join('')}` : '',
    ]
      .filter(Boolean)
      .join(' ');

  const heroParts: string[] = [];
  if (state.heroInFL) {
    heroParts.push(`FL:${state.dealtCards.length || 14}`);
  } else {
    const hb = fmtBoard(state.heroBoard);
    if (hb) heroParts.push(hb);
  }
  if (state.dealtCards.length) heroParts.push(`D:${state.dealtCards.map(cardToString).join('')}`);
  if (state.heroDiscards.length) heroParts.push(`X:${state.heroDiscards.map(cardToString).join('')}`);
  heroParts.push(`BTN:${state.button}`);
  if (state.jokers) heroParts.push('JOKERS:ON');

  const chunks = [heroParts.join(' ') || 'T:'];
  for (let i = 0; i < state.numPlayers - 1; i++) {
    const opp = state.opponents[i];
    const prefix = `O${i + 1}`;
    if (opp.inFL) {
      chunks.push(`${prefix} FL:${opp.flCardCount}`);
    } else {
      const ob = fmtBoard(opp.board);
      if (ob) chunks.push(`${prefix} ${ob}`);
      else if (state.numPlayers === 3 && i === 1) chunks.push(`${prefix}`);
    }
  }
  return chunks.join(' | ');
}

export function createRandomSolverSpot(
  numPlayers: NumPlayers,
  flMode: FLMode,
  seed = (Date.now() ^ 0x9e3779b9) >>> 0,
  jokers = false,
): SolverBoardState {
  const rng = createRng(seed);
  const gameMode = jokers ? 'pineapple-jokers' : 'pineapple';
  const deck = shuffleInPlace(jokers ? createJokerDeck() : createDeck(), rng);
  let state = dealNewHand(
    createMatchState({
      numPlayers,
      gameMode,
      flMode,
      seed,
      button: ((seed >>> 1) % numPlayers) as PlayerId,
    }),
    { customDeck: deck },
  );

  const targetStreet = 1 + (seed % 4); // Street 1..4
  while (state.phase === 'NORMAL_TURN') {
    const actor = state.activePlayer!;
    const st = state.players[actor].street;
    if (actor === 0 && st === targetStreet) {
      const obs = buildBotObservation(state, 0);
      return {
        numPlayers,
        flMode,
          jokers,
        button: obs.button,
        heroInFL: false,
        heroBoard: cloneBoard(obs.myBoard),
        heroDiscards: obs.myDiscards.slice(),
        dealtCards: obs.dealtCards.slice(),
        opponents: [
          {
            board: cloneBoard(obs.opponents[0]?.board ?? emptyBoard()),
            inFL: obs.opponents[0]?.inFL ?? false,
            flCardCount: obs.opponents[0]?.flCardCount || 14,
          },
          {
            board: cloneBoard(obs.opponents[1]?.board ?? emptyBoard()),
            inFL: obs.opponents[1]?.inFL ?? false,
            flCardCount: obs.opponents[1]?.flCardCount || 14,
          },
        ],
      };
    }

    const spec = getLegalActionSpec(state);
    if (!spec || spec.isFantasyland) break;
    const obs = buildBotObservation(state, actor);
    const live = updateLiveDeckFromLists(
      obs.myBoard,
      obs.myDiscards,
      obs.dealtCards,
      obs.oppBoard,
      undefined,
      jokers,
    );
    const move = fastSelectMove(
      cloneBoard(obs.myBoard),
      obs.dealtCards,
      spec.placeCount,
      live,
      Math.max(0, 5 - st),
      gameMode,
      flMode,
      obs.oppBoard,
      obs.oppInFL,
    );
    state = applyNormalMove(state, move);
  }

  const out = createEmptySolverState(numPlayers, flMode, jokers);
  out.dealtCards = deck.slice(0, 5);
  return out;
}

export function applyRowCard(board: Board, row: RowId, card: Card): Board {
  const copy = cloneBoard(board);
  if (row === 0 && copy.top.length < 3) copy.top.push(card);
  else if (row === 1 && copy.mid.length < 5) copy.mid.push(card);
  else if (row === 2 && copy.bot.length < 5) copy.bot.push(card);
  return copy;
}

export function removeCardFromBoard(board: Board, card: Card): Board {
  return {
    top: board.top.filter((c) => c !== card),
    mid: board.mid.filter((c) => c !== card),
    bot: board.bot.filter((c) => c !== card),
  };
}
