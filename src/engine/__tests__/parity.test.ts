import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { parseCards } from '../cards';
import {
  buildObsFeatureCache,
  encodeAfterstateCached,
  encodeAfterstateFromObservation,
  FEATURE_DIM,
} from '../features';
import { evaluateAfterstateNN, loadModelFromBuffer } from '../nn';
import type { BotObservation } from '../types';

const ROOT = resolve(__dirname, '../../..');
const CPP_BIN = resolve(ROOT, 'training/bin/ofc_selfplay');

describe('C++20 <-> TypeScript <-> PyTorch parity', () => {
  it('matches 352-float canonical features and quantized 320x6 NN outputs across C++, TS, and Python', () => {
    if (!existsSync(CPP_BIN)) {
      return;
    }

    const parityBin = resolve(ROOT, 'training/checkpoints/parity_test.bin');
    execFileSync(
      'uv',
      [
        'run',
        'python',
        '-c',
        [
          'import torch, json, numpy as np',
          'from model import AlphaOFCNet, export_quantized_bin, eval_quantized_bin_numpy',
          'torch.manual_seed(12345)',
          'm = AlphaOFCNet(input_dim=352, hidden_dim=320, num_blocks=6)',
          `export_quantized_bin(m, ${JSON.stringify(parityBin)})`,
        ].join('; '),
      ],
      { cwd: resolve(ROOT, 'training/python') },
    );

    const cppRaw = execFileSync(
      CPP_BIN,
      ['--mode', 'parity-check', '--weights', parityBin],
      { encoding: 'utf8' },
    );
    const cppJson = JSON.parse(cppRaw.trim()) as {
      features: number[];
      nn: { ev: number; foul: number; fl: number; logit: number };
    };

    expect(cppJson.features.length).toBe(FEATURE_DIM);

    // Exact matching test position (same card ints as selfplay.cpp run_parity_check):
    // 43=Qs, 36=Jc, 37=Jd, 51=As, 47=Ks, 2=2h, 42=Qh, 23=7s, 7=3s,
    // 48=Ac, 30=9h, 29=9d, 35=Ts, 31=9s
    const obs: BotObservation = {
      numPlayers: 2,
      gameMode: 'pineapple',
      flMode: 'progressive',
      playerIndex: 0,
      myBoard: {
        top: parseCards('Qs'),
        mid: parseCards('Jc Jd'),
        bot: parseCards('As Ks'),
      },
      myDiscards: parseCards('2h'),
      myInFL: false,
      opponents: [
        {
          playerIndex: 1,
          board: {
            top: parseCards('Ac'),
            mid: parseCards('9h 9d'),
            bot: parseCards('Ts 9s'),
          },
          inFL: false,
          flCardCount: 0,
          street: 1,
        },
      ],
      oppBoard: {
        top: parseCards('Ac'),
        mid: parseCards('9h 9d'),
        bot: parseCards('Ts 9s'),
      },
      oppInFL: false,
      oppFlCardCount: 0,
      street: 2,
      dealtCards: parseCards('Qh 7s 3s'),
      isLastToActOnStreet: false,
      button: 1,
    };

    const candBoard = {
      top: [...obs.myBoard.top, ...parseCards('Qh')],
      mid: obs.myBoard.mid.slice(),
      bot: [...obs.myBoard.bot, ...parseCards('7s')],
    };

    const tsFeat = encodeAfterstateFromObservation(obs, candBoard);
    const cache = buildObsFeatureCache(obs);
    const cachedFeat = encodeAfterstateCached(cache, candBoard);
    for (let i = 0; i < FEATURE_DIM; i++) {
      expect(cachedFeat[i]).toBe(tsFeat[i]);
      expect(Math.abs(tsFeat[i] - cppJson.features[i])).toBeLessThan(1e-5);
    }

    const buf = readFileSync(parityBin);
    const model = loadModelFromBuffer(
      buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength),
    );
    expect(model.inputDim).toBe(FEATURE_DIM);
    expect(model.hiddenDim).toBe(320);
    expect(model.numBlocks).toBe(6);

    const tsNN = evaluateAfterstateNN(model, tsFeat);

    expect(Math.abs(tsNN.ev - cppJson.nn.ev)).toBeLessThan(1e-3);
    expect(Math.abs(tsNN.foulProb - cppJson.nn.foul)).toBeLessThan(1e-4);
    expect(Math.abs(tsNN.flProb - cppJson.nn.fl)).toBeLessThan(1e-4);
    expect(Math.abs(tsNN.policyLogit - cppJson.nn.logit)).toBeLessThan(1e-4);
  });
});
