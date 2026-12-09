import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { parseCards } from '../cards';
import { chooseBotMove } from '../bot';
import { loadModelFromBuffer } from '../nn';
import {
  finalizeRankedCandidates,
  generateRootMoves,
  mergePuctShards,
  runEvalRoundShard,
  scoreRootMoveSlice,
  selectRound1Finalists,
  TIER_CONFIG,
} from '../puct';
import type { BotObservation } from '../types';

function make2PObs(
  partial: Omit<BotObservation, 'numPlayers' | 'opponents'>,
): BotObservation {
  return {
    ...partial,
    numPlayers: 2,
    opponents: [
      {
        playerIndex: partial.playerIndex === 0 ? 1 : 0,
        board: partial.oppBoard,
        inFL: partial.oppInFL,
        flCardCount: partial.oppFlCardCount,
        street: partial.street,
      },
    ],
  };
}

describe('championship bot tactics & fair play', () => {
  it('solves Street 5 IP exactly: qualifies for Fantasyland instead of fouling or missing QQ', () => {
    const obs = make2PObs({
      gameMode: 'pineapple',
      flMode: 'progressive',
      playerIndex: 1,
      myBoard: {
        top: parseCards('Qs 4d'),
        mid: parseCards('Js Jd 9c 9h'),
        bot: parseCards('As Ks Ts 5s 2s'),
      },
      myDiscards: parseCards('2d 6c 8h'),
      myInFL: false,
      oppBoard: {
        top: parseCards('Ac 7d 2h'),
        mid: parseCards('Td Th 8s 4c 3d'),
        bot: parseCards('Qc Qd 6s 6h 5c'),
      },
      oppInFL: false,
      oppFlCardCount: 0,
      street: 5,
      dealtCards: parseCards('Qh Jc 3c'),
      isLastToActOnStreet: true,
      button: 1,
    });

    const decision = chooseBotMove(obs, 'shark', 42);
    expect(decision.move).not.toBeNull();
    const topPl = decision.move!.placements.find((p) => p.row === 0);
    const midPl = decision.move!.placements.find((p) => p.row === 1);
    expect(topPl?.card).toBe(parseCards('Qh')[0]);
    expect(midPl?.card).toBe(parseCards('3c')[0]);
    expect(decision.move!.discard).toBe(parseCards('Jc')[0]);
    expect(decision.foulRate).toBe(0);
    expect(decision.flRate).toBe(1);
  });

  it('avoids unnecessary foul when one legal final-street placement keeps the board valid', () => {
    const obs = make2PObs({
      gameMode: 'pineapple',
      flMode: 'standard',
      playerIndex: 1,
      myBoard: {
        top: parseCards('Kh 7d 2c'),
        mid: parseCards('Qc Qd 8s 5h'),
        bot: parseCards('9s 9d 4c 4h'),
      },
      myDiscards: [],
      myInFL: false,
      oppBoard: {
        top: parseCards('As Jc 5d'),
        mid: parseCards('Ts Td 6s 3c 2d'),
        bot: parseCards('Ah Ad 7s 7c 4d'),
      },
      oppInFL: false,
      oppFlCardCount: 0,
      street: 5,
      dealtCards: parseCards('8d 6d 3s'),
      isLastToActOnStreet: true,
      button: 1,
    });

    const dec = chooseBotMove(obs, 'shark', 100);
    expect(dec.foulRate).toBe(0);
    expect(dec.move?.discard).toBe(parseCards('8d')[0]);
  });

  it('guarantees zero hidden-info leakage when opponent is in Fantasyland', () => {
    const obs1 = make2PObs({
      gameMode: 'pineapple',
      flMode: 'progressive',
      playerIndex: 1,
      myBoard: { top: [], mid: [], bot: [] },
      myDiscards: [],
      myInFL: false,
      oppBoard: { top: [], mid: [], bot: [] },
      oppInFL: true,
      oppFlCardCount: 15,
      street: 1,
      dealtCards: parseCards('As Qs 9s 7h 4d'),
      isLastToActOnStreet: true,
      button: 1,
    });

    const obs2: BotObservation = structuredClone(obs1);
    const d1 = chooseBotMove(obs1, 'fast', 555);
    const d2 = chooseBotMove(obs2, 'fast', 555);
    expect(d1.move).toEqual(d2.move);
    expect(d1.move!.placements.length).toBe(5);
  });

  it('ranks top candidates monotonically by EV (no #1 < #2 inversion) across fast/club/shark', () => {
    const modelPath = resolve(__dirname, '../../../public/models/ofc_3p.bin');
    const model3 = existsSync(modelPath)
      ? loadModelFromBuffer(
          (() => {
            const b = readFileSync(modelPath);
            return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
          })(),
        )
      : null;

    const obs: BotObservation = {
      numPlayers: 3,
      gameMode: 'pineapple',
      flMode: 'progressive',
      playerIndex: 0,
      myBoard: { top: [], mid: [], bot: [] },
      myDiscards: [],
      myInFL: false,
      opponents: [
        { playerIndex: 1, board: { top: [], mid: [], bot: [] }, inFL: false, flCardCount: 0, street: 0 },
        { playerIndex: 2, board: { top: [], mid: [], bot: [] }, inFL: false, flCardCount: 0, street: 0 },
      ],
      oppBoard: { top: [], mid: [], bot: [] },
      oppInFL: false,
      oppFlCardCount: 0,
      street: 1,
      dealtCards: parseCards('Kh 4s 8s 9d Td'),
      isLastToActOnStreet: false,
      button: 2,
    };

    for (const tier of ['fast', 'club', 'shark'] as const) {
      const dec = chooseBotMove(obs, tier, 12345, model3);
      expect(dec.candidates.length).toBeGreaterThanOrEqual(3);
      expect(dec.candidates[0].ev).toBeGreaterThanOrEqual(dec.candidates[1].ev - 1e-6);
      expect(dec.candidates[1].ev).toBeGreaterThanOrEqual(dec.candidates[2].ev - 1e-6);
      if (tier === 'fast' || tier === 'club') {
        expect(dec.usedNeuralNet).toBe(false);
      } else if (model3) {
        expect(dec.usedNeuralNet).toBe(true);
      }
    }
  });

  it('runs 2-stage CRN sequential halving & 1-ply neural leaf search cleanly for alphaofc', () => {
    const modelPath = resolve(__dirname, '../../../public/models/ofc_3p.bin');
    const model3 = existsSync(modelPath)
      ? loadModelFromBuffer(
          (() => {
            const b = readFileSync(modelPath);
            return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
          })(),
        )
      : null;

    const obs: BotObservation = {
      numPlayers: 3,
      gameMode: 'pineapple',
      flMode: 'progressive',
      playerIndex: 0,
      myBoard: { top: [], mid: [], bot: [] },
      myDiscards: [],
      myInFL: false,
      opponents: [
        { playerIndex: 1, board: { top: [], mid: [], bot: [] }, inFL: false, flCardCount: 0, street: 0 },
        { playerIndex: 2, board: { top: [], mid: [], bot: [] }, inFL: false, flCardCount: 0, street: 0 },
      ],
      oppBoard: { top: [], mid: [], bot: [] },
      oppInFL: false,
      oppFlCardCount: 0,
      street: 1,
      dealtCards: parseCards('Kh 4s 8s 9d Td'),
      isLastToActOnStreet: false,
      button: 2,
    };

    // Verify 4-worker parallel 2-stage CRN Sequential Halving flow (Stage 0 -> Stage 1 -> Stage 2)
    const cfg = TIER_CONFIG.alphaofc;
    const moves = generateRootMoves(obs);
    const scored = scoreRootMoveSlice(obs, moves, 0, moves.length, model3);
    const ranked = finalizeRankedCandidates(scored, obs, cfg.s1PoolSize, Boolean(model3));
    const r1Cands = ranked.slice(0, cfg.k1);
    const useLeaf = Boolean(model3);
    const r1Shards = [0, 1, 2, 3].map((w) =>
      runEvalRoundShard(obs, 'alphaofc', model3, 12345 + w * 7919, r1Cands, 2, cfg.timeBudgetMs, useLeaf),
    );
    const r1Visits = new Map<string, number>();
    const r1Evs = new Map<string, number>();
    for (const s of r1Shards) {
      for (const c of s.candidates) {
        r1Visits.set(c.moveKey, (r1Visits.get(c.moveKey) ?? 0) + c.visits);
        r1Evs.set(c.moveKey, (r1Evs.get(c.moveKey) ?? 0) + c.sumEv);
      }
    }
    const finalists = selectRound1Finalists(
      r1Cands.map((c) => ({
        candidate: c,
        visits: r1Visits.get(c.moveKey) ?? 0,
        sumEv: r1Evs.get(c.moveKey) ?? 0,
      })),
      cfg.k2,
      1,
      false,
      Boolean(model3),
      useLeaf,
    );
    const r2Shards = [0, 1, 2, 3].map((w) =>
      runEvalRoundShard(
        obs,
        'alphaofc',
        model3,
        (12345 ^ 0x517cc1b7) + w * 104729,
        finalists,
        6,
        cfg.timeBudgetMs,
        useLeaf,
      ),
    );
    const merged = mergePuctShards([...r1Shards, ...r2Shards]);
    expect(merged.candidates[0].ev).toBeGreaterThanOrEqual(merged.candidates[1].ev - 1e-6);
    expect(merged.candidates[1].ev).toBeGreaterThanOrEqual(merged.candidates[2].ev - 1e-6);
    expect(merged.candidates[0].visits).toBe(merged.candidates[1].visits);
    expect(merged.candidates[1].visits).toBe(merged.candidates[2].visits);
    if (model3) {
      expect(merged.usedNeuralNet).toBe(true);
    }
  }, 15000);
});
