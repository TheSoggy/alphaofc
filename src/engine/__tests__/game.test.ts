import { describe, expect, it } from 'vitest';
import { createDeck, createRng, parseCards, shuffleInPlace } from '../cards';
import {
  applyFantasylandMove,
  applyNormalMove,
  boardCardCount,
  buildBotObservation,
  createMatchState,
  dealNewHand,
  getLegalActionSpec,
  hasAnyNonFoulingMove,
} from '../game';
import { chooseBotMove } from '../bot';
import { exportHandToJson, exportHandToText, importHandFromJson } from '../notation';
import type { FLMode, GameMode, MatchState, NumPlayers } from '../types';

function playFullMatch(
  numPlayers: NumPlayers,
  gameMode: GameMode,
  flMode: FLMode,
  hands: number,
  seed: number,
): MatchState {
  let state = createMatchState({ numPlayers, gameMode, flMode, seed });

  for (let h = 0; h < hands; h++) {
    state = dealNewHand(state);
    while (state.phase !== 'SHOWDOWN') {
      const p = state.activePlayer!;
      const obs = buildBotObservation(state, p);

      // Verify zero hidden information leakage for any opponent in FL.
      for (const opp of obs.opponents) {
        if (state.players[opp.playerIndex].inFL) {
          expect(opp.board.top).toEqual([]);
          expect(opp.board.mid).toEqual([]);
          expect(opp.board.bot).toEqual([]);
        }
      }

      const decision = chooseBotMove(obs, 'fast', seed + h * 17 + p);
      if (decision.fantasylandMove) {
        state = applyFantasylandMove(state, decision.fantasylandMove);
      } else {
        state = applyNormalMove(state, decision.move!);
      }
    }

    // Verify 52-card partition integrity across all seats and discards.
    const allSeen = new Set<number>();
    for (const ps of state.players) {
      expect(boardCardCount(ps.board)).toBe(13);
      for (const c of [
        ...ps.board.top,
        ...ps.board.mid,
        ...ps.board.bot,
        ...ps.discards,
      ]) {
        expect(allSeen.has(c)).toBe(false);
        allSeen.add(c);
      }
    }
    expect(state.multiShowdown).not.toBeNull();
    const sumScores = state.scores.reduce((a, b) => a + b, 0);
    expect(sumScores).toBe(0);
    expect(state.history[0].snapshots.length).toBeGreaterThanOrEqual(numPlayers);
  }
  return state;
}

describe('game state machine (2P & 3P)', () => {
  it('completes full multi-hand 2P and 3P Pineapple and Classic matches with 52-card integrity', () => {
    const p2 = playFullMatch(2, 'pineapple', 'progressive', 8, 12345);
    expect(p2.handNumber).toBe(8);
    expect(p2.history.length).toBe(8);

    const p3 = playFullMatch(3, 'pineapple', 'progressive', 6, 67890);
    expect(p3.handNumber).toBe(6);
    expect(p3.history.length).toBe(6);
    expect(p3.scores.length).toBe(3);

    const classic3 = playFullMatch(3, 'classic', 'standard', 3, 54321);
    expect(classic3.handNumber).toBe(3);
  });

  it('freezes the dealer button when any player was in Fantasyland and supports 3P mixed FL', () => {
    const rng = createRng(101);
    const deck = shuffleInPlace(createDeck(), rng);

    let state = createMatchState({
      numPlayers: 3,
      gameMode: 'pineapple',
      flMode: 'progressive',
      seed: 99,
      button: 2,
    });
    state = { ...state, nextFLCards: [15, 0, 14] };
    state = dealNewHand(state, { customDeck: deck });

    expect(state.button).toBe(2);
    // Seat 2 is a Bot in FL -> locks first!
    expect(state.phase).toBe('FANTASYLAND_BOT_LOCK');
    expect(state.activePlayer).toBe(2);
    expect(state.dealtCards.length).toBe(14);

    const bot2FL = chooseBotMove(buildBotObservation(state, 2), 'fast', 1).fantasylandMove!;
    state = applyFantasylandMove(state, bot2FL);

    // Seat 0 (Human) is also in FL -> sets FL next!
    expect(state.phase).toBe('FANTASYLAND_HUMAN');
    expect(state.activePlayer).toBe(0);
    expect(state.dealtCards.length).toBe(15);

    const humanSpec = getLegalActionSpec(state);
    expect(humanSpec?.isFantasyland).toBe(true);
    expect(humanSpec?.discardCount).toBe(2);

    const humanFL = chooseBotMove(buildBotObservation(state, 0), 'fast', 2).fantasylandMove!;
    state = applyFantasylandMove(state, humanFL);

    // Now Seat 1 plays all 5 streets solo, blind to Seats 0 & 2!
    let bot1Turns = 0;
    while (state.phase === 'NORMAL_TURN') {
      expect(state.activePlayer).toBe(1);
      const obs = buildBotObservation(state, 1);
      expect(obs.opponents.every((o) => o.inFL)).toBe(true);
      const dec = chooseBotMove(obs, 'fast', 3 + bot1Turns);
      state = applyNormalMove(state, dec.move!);
      bot1Turns++;
    }
    expect(bot1Turns).toBe(5);
    expect(state.phase).toBe('SHOWDOWN');
    expect(state.lastHandHadFL).toBe(true);

    // Dealing next hand MUST freeze the button at Seat 2 because FL was active!
    state = dealNewHand(state);
    expect(state.button).toBe(2);
  });

  it('detects accidental vs forced fouls and round-trips hand notation', () => {
    // Non-fouling move exists:
    const nonFouling = hasAnyNonFoulingMove(
      {
        top: parseCards('Kh 7d 2c'),
        mid: parseCards('Qc Qd 8s 5h'),
        bot: parseCards('9s 9d 4c 4h'),
      },
      parseCards('8d 6d 3s'),
      2,
      false,
      'pineapple',
      'standard',
    );
    expect(nonFouling).toBe(true);

    // Forced foul (Top is AA-K, Mid already 7-high 4 cards, Bot already 9-high 4 cards):
    const forcedFoul = hasAnyNonFoulingMove(
      {
        top: parseCards('As Ah Kd'),
        mid: parseCards('7s 5d 4c 2h'),
        bot: parseCards('9s 8d 6c 3h'),
      },
      parseCards('Td 9c 2s'),
      2,
      false,
      'pineapple',
      'standard',
    );
    expect(forcedFoul).toBe(false);

    // Hand notation export/import round-trip:
    const match = playFullMatch(3, 'pineapple', 'progressive', 1, 999);
    const rec = match.history[0];
    const text = exportHandToText(rec);
    expect(text).toContain('3-Max PINEAPPLE');
    const json = exportHandToJson(rec);
    const restored = importHandFromJson(json);
    expect(restored.handNumber).toBe(rec.handNumber);
    expect(restored.scores).toEqual(rec.scores);
  });
});
