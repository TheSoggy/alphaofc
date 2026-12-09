import type { Card } from '../engine/cards';
import type {
  Difficulty,
  FantasylandMove,
  FLMode,
  GameMode,
  NumPlayers,
  RowId,
} from '../engine/types';

export type AppScreen = 'play' | 'solver' | 'trainer' | 'arena';

export interface DraftPlacement {
  card: Card;
  row: RowId;
}

export interface SessionStats {
  handsPlayed: number;
  netPoints: number;
  fouls: number;
  flEntries: number;
  scoops: number;
  bestHandRoyalty: number;
}

export interface UserPreferences {
  numPlayers: NumPlayers;
  difficulty: Difficulty;
  gameMode: GameMode;
  flMode: FLMode;
  fourColor: boolean;
  soundEnabled: boolean;
  coachOpen: boolean;
}

export interface CoachState {
  loading: boolean;
  deepLoading: boolean;
  error: string | null;
  handNumber: number;
  street: number;
  isFantasyland: boolean;
  usedNeuralNet?: boolean;
  candidates: Array<{
    ev: number;
    prior?: number;
    visits?: number;
    foulRate: number;
    flRate: number;
    avgRoyalties: number;
    placements: DraftPlacement[];
    discard: Card | null;
    flMove?: FantasylandMove;
    summary: string;
  }>;
  elapsedMs?: number;
  rolloutsRun?: number;
}
