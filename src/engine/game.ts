import type { Card } from './cards';
import { createDeck, createJokerDeck, createRng, shuffleInPlace } from './cards';
import { evaluateBoard, scoreMultiShowdown } from './evaluator';
import { solveFantasyland } from './fantasyland';
import {
  applyMoveToBoardMut,
  evaluatePartialBoard,
  generateLegalMoves,
  generateStreet1Moves,
  undoMoveFromBoardMut,
  updateLiveDeckFromLists,
} from './heuristic';
import type {
  Board,
  BoardEval,
  BotObservation,
  FantasylandMove,
  FLMode,
  GameMode,
  HandRecord,
  LegalActionSpec,
  MatchState,
  Move,
  NumPlayers,
  OpponentObservation,
  PlayerHandState,
  PlayerId,
  RowId,
} from './types';
import { isPineapple, usesJokers, ROW_CAPACITY } from './types';

export function emptyBoard(): Board {
  return { top: [], mid: [], bot: [] };
}

export function cloneBoard(board: Board): Board {
  return {
    top: board.top.slice(),
    mid: board.mid.slice(),
    bot: board.bot.slice(),
  };
}

export function boardCardCount(board: Board): number {
  return board.top.length + board.mid.length + board.bot.length;
}

export function getRow(board: Board, row: RowId): Card[] {
  return row === 0 ? board.top : row === 1 ? board.mid : board.bot;
}

export function maxStreetsFor(gameMode: GameMode): number {
  return isPineapple(gameMode) ? 5 : 9;
}

export function streetDealCount(gameMode: GameMode, street: number): number {
  if (street === 1) return 5;
  return isPineapple(gameMode) ? 3 : 1;
}

export function streetPlaceCount(gameMode: GameMode, street: number): number {
  if (street === 1) return 5;
  return isPineapple(gameMode) ? 2 : 1;
}

function makePlayerHandState(flCards: number): PlayerHandState {
  return {
    board: emptyBoard(),
    discards: [],
    inFL: flCards > 0,
    flCardCount: flCards,
    flLocked: false,
    street: 0,
  };
}

export function createMatchState(options?: {
  numPlayers?: NumPlayers;
  gameMode?: GameMode;
  flMode?: FLMode;
  seed?: number;
  button?: PlayerId;
}): MatchState {
  const numPlayers: NumPlayers = options?.numPlayers ?? 2;
  const gameMode = options?.gameMode ?? 'pineapple';
  const flMode = options?.flMode ?? 'progressive';
  const seed = options?.seed ?? ((Date.now() ^ 0x9e3779b9) >>> 0);
  const button: PlayerId =
    options?.button !== undefined
      ? ((options.button % numPlayers) as PlayerId)
      : ((numPlayers - 1) as PlayerId);

  return {
    numPlayers,
    gameMode,
    flMode,
    handNumber: 0,
    button,
    scores: new Array<number>(numPlayers).fill(0),
    nextFLCards: new Array<number>(numPlayers).fill(0),
    lastHandHadFL: false,
    phase: 'IDLE',
    activePlayer: null,
    deck: [],
    deckIndex: 0,
    dealtCards: [],
    players: Array.from({ length: numPlayers }, () => makePlayerHandState(0)),
    evals: new Array<BoardEval | null>(numPlayers).fill(null),
    showdown: null,
    multiShowdown: null,
    lastHandNextFL: new Array<number>(numPlayers).fill(0),
    currentHandSnapshots: [],
    history: [],
    seed,
  };
}

function drawFromDeck(state: MatchState, count: number): Card[] {
  if (state.deckIndex + count > state.deck.length) {
    throw new Error(
      `Deck exhausted: need ${count}, remaining ${state.deck.length - state.deckIndex}`,
    );
  }
  const slice = state.deck.slice(state.deckIndex, state.deckIndex + count);
  state.deckIndex += count;
  return slice;
}

function resetBoardInPlace(b: Board): Board {
  return { top: b.top.slice(), mid: b.mid.slice(), bot: b.bot.slice() };
}

function nextSeed(seed: number): number {
  return (Math.imul(seed, 1664525) + 1013904223) >>> 0;
}

function findNextNormalSeat(
  state: MatchState,
  afterSeat: PlayerId,
): PlayerId | null {
  for (let offset = 1; offset <= state.numPlayers; offset++) {
    const cand = ((afterSeat + offset) % state.numPlayers) as PlayerId;
    const ps = state.players[cand];
    if (!ps.inFL && boardCardCount(ps.board) < 13) {
      return cand;
    }
  }
  return null;
}

export function dealNewHand(
  prevState: MatchState,
  overrides?: {
    customDeck?: Card[];
    gameMode?: GameMode;
    flMode?: FLMode;
  },
): MatchState {
  const numPlayers = prevState.numPlayers;
  const gameMode = overrides?.gameMode ?? prevState.gameMode;
  const flMode = overrides?.flMode ?? prevState.flMode;
  const handNumber = prevState.handNumber + 1;

  // Button freezes during Fantasyland!
  const button: PlayerId =
    prevState.handNumber === 0 || prevState.lastHandHadFL
      ? prevState.button
      : (((prevState.button + 1) % numPlayers) as PlayerId);

  const seed = nextSeed(prevState.seed);
  const rng = createRng(seed);
  const deck = overrides?.customDeck
    ? overrides.customDeck.slice()
    : shuffleInPlace(usesJokers(gameMode) ? createJokerDeck() : createDeck(), rng);

  const expectedDeckSize = usesJokers(gameMode) ? 54 : 52;
  if (deck.length !== expectedDeckSize) {
    throw new Error(`Deck must contain ${expectedDeckSize} cards for ${gameMode}, got ${deck.length}`);
  }

  const players = Array.from({ length: numPlayers }, (_, idx) =>
    makePlayerHandState(prevState.nextFLCards[idx] ?? 0),
  );

  const state: MatchState = {
    ...prevState,
    gameMode,
    flMode,
    handNumber,
    button,
    phase: 'NORMAL_TURN',
    activePlayer: null,
    deck,
    deckIndex: 0,
    dealtCards: [],
    players,
    evals: new Array<BoardEval | null>(numPlayers).fill(null),
    showdown: null,
    multiShowdown: null,
    lastHandNextFL: new Array<number>(numPlayers).fill(0),
    currentHandSnapshots: [],
    seed,
  };

  // Deal priority:
  // 1) Any Bot seat (1..numPlayers-1) in FL locks face-down first.
  // 2) Else Human (seat 0) in FL sets FL board before normal seats act.
  // 3) Else first non-FL seat clockwise after button plays Street 1.
  let botFLSeat: PlayerId | null = null;
  for (let s = 1; s < numPlayers; s++) {
    if (state.players[s].inFL) {
      botFLSeat = s as PlayerId;
      break;
    }
  }

  if (botFLSeat !== null) {
    state.phase = 'FANTASYLAND_BOT_LOCK';
    state.activePlayer = botFLSeat;
    state.dealtCards = drawFromDeck(state, state.players[botFLSeat].flCardCount);
  } else if (state.players[0].inFL) {
    state.phase = 'FANTASYLAND_HUMAN';
    state.activePlayer = 0;
    state.dealtCards = drawFromDeck(state, state.players[0].flCardCount);
  } else {
    const first = findNextNormalSeat(state, button)!;
    state.phase = 'NORMAL_TURN';
    state.activePlayer = first;
    state.players[first].street = 1;
    state.dealtCards = drawFromDeck(state, streetDealCount(gameMode, 1));
  }

  return state;
}

export function getLegalActionSpec(state: MatchState): LegalActionSpec | null {
  if (
    state.activePlayer === null ||
    state.phase === 'IDLE' ||
    state.phase === 'SHOWDOWN'
  ) {
    return null;
  }
  const p = state.activePlayer;
  const ps = state.players[p];
  if (
    state.phase === 'FANTASYLAND_BOT_LOCK' ||
    state.phase === 'FANTASYLAND_HUMAN'
  ) {
    return {
      player: p,
      isFantasyland: true,
      street: 1,
      dealtCards: state.dealtCards.slice(),
      placeCount: 13,
      discardCount: state.dealtCards.length - 13,
    };
  }
  return {
    player: p,
    isFantasyland: false,
    street: ps.street,
    dealtCards: state.dealtCards.slice(),
    placeCount: streetPlaceCount(state.gameMode, ps.street),
    discardCount:
      streetDealCount(state.gameMode, ps.street) -
      streetPlaceCount(state.gameMode, ps.street),
  };
}

function cloneMatch(state: MatchState): MatchState {
  return {
    ...state,
    scores: state.scores.slice(),
    nextFLCards: state.nextFLCards.slice(),
    dealtCards: state.dealtCards.slice(),
    players: state.players.map((ps) => ({
      ...ps,
      board: resetBoardInPlace(ps.board),
      discards: ps.discards.slice(),
    })),
    evals: state.evals.slice(),
    lastHandNextFL: state.lastHandNextFL.slice(),
    currentHandSnapshots: state.currentHandSnapshots.slice(),
  };
}

function finishShowdown(state: MatchState): MatchState {
  const evals = state.players.map((ps) =>
    evaluateBoard(
      ps.board.top,
      ps.board.mid,
      ps.board.bot,
      state.gameMode,
      state.flMode,
    ),
  );

  const multiShowdown = scoreMultiShowdown(evals);
  const stayCount = isPineapple(state.gameMode) ? 14 : 13;

  const nextFLCards = evals.map((ev, idx) =>
    state.players[idx].inFL
      ? ev.staysFL
        ? stayCount
        : 0
      : ev.flEntryCards,
  );

  for (let i = 0; i < state.numPlayers; i++) {
    state.scores[i] += multiShowdown.totals[i];
  }

  const p0vsP1 = multiShowdown.pairResults[0][1]!;
  state.nextFLCards = nextFLCards;
  state.lastHandNextFL = nextFLCards.slice();
  state.lastHandHadFL = state.players.some((ps) => ps.inFL);
  state.evals = evals;
  state.showdown = p0vsP1;
  state.multiShowdown = multiShowdown;
  state.phase = 'SHOWDOWN';
  state.activePlayer = null;
  state.dealtCards = [];

  const wasInFL = state.players.map((ps) => ps.inFL);

  const record: HandRecord = {
    handNumber: state.handNumber,
    numPlayers: state.numPlayers,
    gameMode: state.gameMode,
    flMode: state.flMode,
    button: state.button,
    p0Score: multiShowdown.totals[0],
    scores: multiShowdown.totals.slice(),
    evals,
    wasInFL,
    multiShowdown,
    nextFLCards: nextFLCards.slice(),
    snapshots: state.currentHandSnapshots.slice(),
    p0Eval: evals[0],
    p1Eval: evals[1],
    p0WasInFL: wasInFL[0],
    p1WasInFL: wasInFL[1],
    showdown: p0vsP1,
  };
  state.history = [record, ...state.history];
  return state;
}

export function applyNormalMove(prevState: MatchState, move: Move): MatchState {
  if (prevState.phase !== 'NORMAL_TURN' || prevState.activePlayer === null) {
    throw new Error(`Cannot apply normal move in phase ${prevState.phase}`);
  }
  const p = prevState.activePlayer;
  const state = cloneMatch(prevState);
  const ps = state.players[p];
  const dealt = state.dealtCards;

  // Record decision snapshot before mutating boards.
  state.currentHandSnapshots.push({
    player: p,
    street: ps.street,
    isFantasyland: false,
    observation: buildBotObservation(prevState, p),
    move: {
      placements: move.placements.map((pl) => ({ ...pl })),
      discard: move.discard,
    },
    flMove: null,
  });

  const expectedPlace = streetPlaceCount(state.gameMode, ps.street);
  const expectedDiscard = dealt.length - expectedPlace;

  if (move.placements.length !== expectedPlace) {
    throw new Error(
      `Expected ${expectedPlace} placements on street ${ps.street}, got ${move.placements.length}`,
    );
  }
  if (expectedDiscard === 0 && move.discard !== null) {
    throw new Error(`No discard allowed on street ${ps.street}`);
  }
  if (expectedDiscard === 1 && move.discard === null) {
    throw new Error(`Expected 1 discard on street ${ps.street}`);
  }

  const used = new Set<Card>();
  for (const pl of move.placements) {
    if (!dealt.includes(pl.card)) {
      throw new Error(`Placed card ${pl.card} was not dealt`);
    }
    if (used.has(pl.card)) {
      throw new Error(`Duplicate placed card ${pl.card}`);
    }
    used.add(pl.card);
    const rowArr = getRow(ps.board, pl.row);
    if (rowArr.length >= ROW_CAPACITY[pl.row]) {
      throw new Error(`Row ${pl.row} is already full`);
    }
    rowArr.push(pl.card);
  }
  if (move.discard !== null) {
    if (!dealt.includes(move.discard) || used.has(move.discard)) {
      throw new Error(`Invalid discard card ${move.discard}`);
    }
    used.add(move.discard);
    ps.discards.push(move.discard);
  }
  if (used.size !== dealt.length) {
    throw new Error(`Not all dealt cards accounted for`);
  }

  // If every player now has 13 cards, proceed to showdown.
  if (state.players.every((pl) => boardCardCount(pl.board) === 13)) {
    return finishShowdown(state);
  }

  // Next active non-FL player clockwise after `p`.
  const nextActor = findNextNormalSeat(state, p);
  if (nextActor === null) {
    return finishShowdown(state);
  }
  const nextState = state.players[nextActor];
  nextState.street += 1;
  state.activePlayer = nextActor;
  state.dealtCards = drawFromDeck(
    state,
    streetDealCount(state.gameMode, nextState.street),
  );

  return state;
}

export function applyFantasylandMove(
  prevState: MatchState,
  move: FantasylandMove,
): MatchState {
  if (
    (prevState.phase !== 'FANTASYLAND_BOT_LOCK' &&
      prevState.phase !== 'FANTASYLAND_HUMAN') ||
    prevState.activePlayer === null
  ) {
    throw new Error(`Cannot apply FL move in phase ${prevState.phase}`);
  }
  const p = prevState.activePlayer;
  const state = cloneMatch(prevState);
  const ps = state.players[p];
  const dealt = state.dealtCards;

  state.currentHandSnapshots.push({
    player: p,
    street: 1,
    isFantasyland: true,
    observation: buildBotObservation(prevState, p),
    move: null,
    flMove: {
      top: move.top.slice(),
      mid: move.mid.slice(),
      bot: move.bot.slice(),
      discards: move.discards.slice(),
    },
  });

  if (move.top.length !== 3 || move.mid.length !== 5 || move.bot.length !== 5) {
    throw new Error(`FL move must have 3/5/5 cards`);
  }
  const expectedDiscards = dealt.length - 13;
  if (move.discards.length !== expectedDiscards) {
    throw new Error(
      `FL move expected ${expectedDiscards} discards, got ${move.discards.length}`,
    );
  }

  const dealtSet = new Set(dealt);
  const seen = new Set<Card>();
  for (const c of [...move.top, ...move.mid, ...move.bot, ...move.discards]) {
    if (!dealtSet.has(c) || seen.has(c)) {
      throw new Error(`Invalid or duplicate card ${c} in FL move`);
    }
    seen.add(c);
  }
  if (seen.size !== dealt.length) {
    throw new Error(`FL move did not use all dealt cards`);
  }

  ps.board = {
    top: move.top.slice(),
    mid: move.mid.slice(),
    bot: move.bot.slice(),
  };
  ps.discards = move.discards.slice();
  ps.flLocked = true;
  ps.street = maxStreetsFor(state.gameMode);

  // 1) Any remaining unlocked Bot in FL?
  for (let s = 1; s < state.numPlayers; s++) {
    if (state.players[s].inFL && !state.players[s].flLocked) {
      state.phase = 'FANTASYLAND_BOT_LOCK';
      state.activePlayer = s as PlayerId;
      state.dealtCards = drawFromDeck(state, state.players[s].flCardCount);
      return state;
    }
  }

  // 2) Human in FL and unlocked?
  if (state.players[0].inFL && !state.players[0].flLocked) {
    state.phase = 'FANTASYLAND_HUMAN';
    state.activePlayer = 0;
    state.dealtCards = drawFromDeck(state, state.players[0].flCardCount);
    return state;
  }

  // 3) First non-FL seat clockwise from button starts Street 1!
  const firstNormal = findNextNormalSeat(state, state.button);
  if (firstNormal !== null) {
    state.phase = 'NORMAL_TURN';
    state.activePlayer = firstNormal;
    state.players[firstNormal].street = 1;
    state.dealtCards = drawFromDeck(state, streetDealCount(state.gameMode, 1));
    return state;
  }

  // 4) All seats are in FL and locked -> Showdown!
  return finishShowdown(state);
}

/**
 * Build a strictly fair-play observation for player `p` (zero hidden info leaked).
 */
export function buildBotObservation(
  state: MatchState,
  player: PlayerId,
): BotObservation {
  const myState = state.players[player];
  const opponents: OpponentObservation[] = [];

  for (let offset = 1; offset < state.numPlayers; offset++) {
    const oppId = ((player + offset) % state.numPlayers) as PlayerId;
    const oppState = state.players[oppId];
    opponents.push({
      playerIndex: oppId,
      board: oppState.inFL ? emptyBoard() : cloneBoard(oppState.board),
      inFL: oppState.inFL,
      flCardCount: oppState.flCardCount,
      street: oppState.street,
    });
  }

  const primaryOpp = opponents[0];
  const isLastToActOnStreet = opponents.every(
    (opp) => opp.inFL || opp.street >= myState.street,
  );

  return {
    numPlayers: state.numPlayers,
    gameMode: state.gameMode,
    flMode: state.flMode,
    playerIndex: player,
    myBoard: cloneBoard(myState.board),
    myDiscards: myState.discards.slice(),
    myInFL: myState.inFL,
    opponents,
    oppBoard: cloneBoard(primaryOpp.board),
    oppInFL: primaryOpp.inFL,
    oppFlCardCount: primaryOpp.flCardCount,
    street: myState.street,
    dealtCards: state.dealtCards.slice(),
    isLastToActOnStreet,
    button: state.button,
  };
}

/**
 * Returns true if at least one legal placement of `dealt` onto `board`
 * does not cause an immediate or guaranteed foul.
 */
export function hasAnyNonFoulingMove(
  board: Board,
  dealt: readonly Card[],
  placeCount: number,
  isFantasyland: boolean,
  gameMode: GameMode,
  flMode: FLMode,
): boolean {
  if (isFantasyland) {
    const res = solveFantasyland(dealt, {
      gameMode,
      flMode,
      timeBudgetMs: 80,
    });
    return !res.evalResult.fouled;
  }

  const moves =
    dealt.length === 5 && placeCount === 5
      ? generateStreet1Moves(dealt)
      : generateLegalMoves(board, dealt, placeCount);

  const testBoard = cloneBoard(board);
  const live = updateLiveDeckFromLists(board, [], dealt, emptyBoard(), undefined, usesJokers(gameMode));
  const isFinal = boardCardCount(board) + placeCount === 13;

  for (let i = 0; i < moves.length; i++) {
    const m = moves[i];
    applyMoveToBoardMut(testBoard, m);
    let ok: boolean;
    if (isFinal) {
      ok = !evaluateBoard(
        testBoard.top,
        testBoard.mid,
        testBoard.bot,
        gameMode,
        flMode,
      ).fouled;
    } else {
      const val = evaluatePartialBoard(
        testBoard,
        live,
        1,
        gameMode,
        flMode,
      );
      ok = val > -100;
    }
    undoMoveFromBoardMut(testBoard, m);
    if (ok) return true;
  }
  return false;
}
