import type { Card } from './cards';

export type GameMode = 'pineapple' | 'classic' | 'pineapple-jokers' | 'classic-jokers';
export const usesJokers = (mode: GameMode): boolean => mode.endsWith('-jokers');
export const isPineapple = (mode: GameMode): boolean => mode.startsWith('pineapple');
export type FLMode = 'standard' | 'progressive';
export type Difficulty = 'fast' | 'club' | 'shark' | 'alphaofc';
export type NumPlayers = 2 | 3;

export function normalizeDifficulty(val: string | undefined | null): Difficulty {
  switch (val) {
    case 'fast':
    case 'regular':
      return 'fast';
    case 'club':
      return 'club';
    case 'shark':
      return 'shark';
    case 'alphaofc':
    case 'grandmaster':
      return 'alphaofc';
    default:
      return 'alphaofc';
  }
}

/** 0 = Top (3 slots), 1 = Middle (5 slots), 2 = Bottom (5 slots) */
export type RowId = 0 | 1 | 2;

/** 0 = Human, 1 = Bot 1, 2 = Bot 2 */
export type PlayerId = 0 | 1 | 2;

export const ROW_CAPACITY: readonly [number, number, number] = [3, 5, 5];

export interface Board {
  top: Card[];
  mid: Card[];
  bot: Card[];
}

export interface Placement {
  card: Card;
  row: RowId;
}

export interface Move {
  placements: Placement[];
  discard: Card | null;
}

export interface FantasylandMove {
  top: Card[];
  mid: Card[];
  bot: Card[];
  discards: Card[];
}

export interface BoardEval {
  topScore: number;
  midScore: number;
  botScore: number;
  topRoyalty: number;
  midRoyalty: number;
  botRoyalty: number;
  totalRoyalty: number;
  fouled: boolean;
  qualifiesFL: boolean;
  flEntryCards: number;
  staysFL: boolean;
  topLabel: string;
  midLabel: string;
  botLabel: string;
}

export interface ShowdownResult {
  rowResults: [-1 | 0 | 1, -1 | 0 | 1, -1 | 0 | 1];
  linePoints: number;
  scoopBonus: number;
  foulBonus: number;
  royaltyDiff: number;
  totalP0: number;
}

export interface MultiShowdownResult {
  totals: number[];
  pairResults: Array<Array<ShowdownResult | null>>;
}

export type HandPhase =
  | 'IDLE'
  | 'FANTASYLAND_BOT_LOCK'
  | 'FANTASYLAND_HUMAN'
  | 'NORMAL_TURN'
  | 'SHOWDOWN';

export interface PlayerHandState {
  board: Board;
  discards: Card[];
  inFL: boolean;
  flCardCount: number;
  flLocked: boolean;
  street: number; // 0 = not started, 1..5 (Pineapple) or 1..9 (Classic)
}

export interface OpponentObservation {
  playerIndex: PlayerId;
  board: Board;
  inFL: boolean;
  flCardCount: number;
  street: number;
}

export interface BotObservation {
  numPlayers: NumPlayers;
  gameMode: GameMode;
  flMode: FLMode;
  playerIndex: PlayerId;
  myBoard: Board;
  myDiscards: Card[];
  myInFL: boolean;
  opponents: OpponentObservation[];
  // 2P backward-compatible mirrors of opponents[0]
  oppBoard: Board;
  oppInFL: boolean;
  oppFlCardCount: number;
  street: number;
  dealtCards: Card[];
  isLastToActOnStreet: boolean;
  button: PlayerId;
}

export interface StreetSnapshot {
  player: PlayerId;
  street: number;
  isFantasyland: boolean;
  observation: BotObservation;
  move: Move | null;
  flMove: FantasylandMove | null;
}

export interface HandRecord {
  handNumber: number;
  numPlayers: NumPlayers;
  gameMode: GameMode;
  flMode: FLMode;
  button: PlayerId;
  p0Score: number;
  scores: number[];
  evals: BoardEval[];
  wasInFL: boolean[];
  multiShowdown: MultiShowdownResult;
  nextFLCards: number[];
  snapshots: StreetSnapshot[];
  // Backward-compatible 2P mirrors
  p0Eval: BoardEval;
  p1Eval: BoardEval;
  p0WasInFL: boolean;
  p1WasInFL: boolean;
  showdown: ShowdownResult;
}

export interface MatchState {
  numPlayers: NumPlayers;
  gameMode: GameMode;
  flMode: FLMode;
  handNumber: number;
  button: PlayerId;
  scores: number[];
  nextFLCards: number[];
  lastHandHadFL: boolean;
  phase: HandPhase;
  activePlayer: PlayerId | null;
  deck: Card[];
  deckIndex: number;
  dealtCards: Card[];
  players: PlayerHandState[];
  evals: Array<BoardEval | null>;
  showdown: ShowdownResult | null;
  multiShowdown: MultiShowdownResult | null;
  lastHandNextFL: number[];
  currentHandSnapshots: StreetSnapshot[];
  history: HandRecord[];
  seed: number;
}

export interface LegalActionSpec {
  player: PlayerId;
  isFantasyland: boolean;
  street: number;
  dealtCards: Card[];
  placeCount: number;
  discardCount: number;
}

export interface CandidateAnalysis {
  move: Move;
  ev: number;
  foulRate: number;
  flRate: number;
  avgRoyalties: number;
  prior?: number;
  visits?: number;
}

export interface BotDecision {
  move: Move | null;
  fantasylandMove: FantasylandMove | null;
  ev: number;
  foulRate: number;
  flRate: number;
  avgRoyalties: number;
  candidates: CandidateAnalysis[];
  rolloutsRun: number;
  elapsedMs: number;
  usedNeuralNet?: boolean;
}
