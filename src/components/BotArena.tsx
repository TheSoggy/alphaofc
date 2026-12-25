import React, { useEffect, useRef, useState } from 'react';
import { Pause, Play, RotateCcw } from 'lucide-react';
import {
  applyFantasylandMove,
  applyNormalMove,
  buildBotObservation,
  createMatchState,
  dealNewHand,
} from '../engine/game';
import type { Difficulty, FLMode, GameMode, MatchState, NumPlayers } from '../engine/types';
import { haptics } from '../utils/haptics';
import { botClient, BotCancelledError } from '../worker/botClient';
import { PlayerBoard } from './PlayerBoard';

interface BotArenaProps {
  numPlayers: NumPlayers;
  gameMode: GameMode;
  flMode: FLMode;
  fourColor: boolean;
}

export const BotArena: React.FC<BotArenaProps> = ({
  numPlayers,
  gameMode,
  flMode,
  fourColor,
}) => {
  const [seatEngines, setSeatEngines] = useState<[Difficulty, Difficulty, Difficulty]>([
    'alphaofc',
    'shark',
    'club',
  ]);
  const [match, setMatch] = useState<MatchState>(() =>
    dealNewHand(
      createMatchState({ numPlayers, gameMode, flMode }),
    ),
  );
  const [selectedSeatIdx, setSelectedSeatIdx] = useState<0 | 1 | 2>(0);
  const [running, setRunning] = useState(false);
  const runningRef = useRef(false);
  runningRef.current = running;

  useEffect(() => {
    botClient.cancelPending();
    setRunning(false);
    setSelectedSeatIdx(0);
    setMatch(
      dealNewHand(createMatchState({ numPlayers, gameMode, flMode })),
    );
  }, [numPlayers, gameMode, flMode]);

  useEffect(() => {
    if (running && match.activePlayer !== null) {
      setSelectedSeatIdx(match.activePlayer as 0 | 1 | 2);
    }
  }, [running, match.activePlayer]);

  useEffect(() => {
    if (!running) return;
    let cancelled = false;

    const step = async () => {
      if (cancelled || !runningRef.current) return;

      if (match.phase === 'SHOWDOWN') {
        await new Promise((r) => setTimeout(r, 900));
        if (!cancelled && runningRef.current) {
          setMatch((prev) => dealNewHand(prev));
        }
        return;
      }

      if (match.activePlayer === null) return;
      const actor = match.activePlayer;
      const obs = buildBotObservation(match, actor);
      const tier = seatEngines[actor] ?? 'shark';
      try {
        const dec = await botClient.computeMove(
          obs,
          tier,
          (match.seed ^ (match.handNumber * 997) ^ actor) >>> 0,
        );
        await new Promise((r) => setTimeout(r, 120));
        if (cancelled || !runningRef.current) return;
        setMatch((prev) => {
          if (prev.activePlayer !== actor) return prev;
          if (dec.fantasylandMove) return applyFantasylandMove(prev, dec.fantasylandMove);
          if (dec.move) return applyNormalMove(prev, dec.move);
          return prev;
        });
      } catch (err) {
        if (!(err instanceof BotCancelledError)) console.error(err);
      }
    };

    void step();
    return () => {
      cancelled = true;
    };
  }, [running, match, seatEngines]);

  const clampedSeatIdx =
    numPlayers === 3 ? selectedSeatIdx : (Math.min(1, selectedSeatIdx) as 0 | 1);

  const renderSeatSelect = (idx: number) => (
    <select
      value={seatEngines[idx]}
      onChange={(e) => {
        const next: [Difficulty, Difficulty, Difficulty] = [...seatEngines];
        next[idx] = e.target.value as Difficulty;
        setSeatEngines(next);
      }}
      aria-label={`Seat ${idx + 1} engine`}
      className="h-9 min-w-0 max-w-full rounded-xl border border-white/[0.1] bg-[#252a36] px-1.5 sm:px-2.5 text-xs font-semibold text-white outline-none cursor-pointer"
    >
      <option value="alphaofc">AlphaOFC</option>
      <option value="shark">Shark</option>
      <option value="club">Club</option>
      <option value="fast">Fast</option>
    </select>
  );

  const fmtScore = (sc: number) => (sc > 0 ? `+${sc}` : `${sc}`);
  const scoreTone = (sc: number) =>
    sc > 0 ? 'text-emerald-400' : sc < 0 ? 'text-rose-400' : 'text-white';

  return (
    <div className="flex-1 min-h-0 mx-auto w-full max-w-6xl safe-px pt-2 pb-[calc(1rem+env(safe-area-inset-bottom))] lg:py-3 flex flex-col justify-between gap-2.5 overflow-hidden">
      {/* Top Arena Controls */}
      <div className="shrink-0 rounded-2xl bg-[#1c2029] border border-white/[0.06] px-3 sm:px-4 py-2.5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-baseline gap-2 min-w-0">
          <h2 className="hidden sm:inline text-sm font-bold text-white">
            Bot Arena
          </h2>
          <span className="text-sm font-semibold text-zinc-300 tabular-nums truncate">
            {numPlayers}-Max · {gameMode.startsWith('pineapple') ? 'Pineapple' : 'Classic'}
            {gameMode.endsWith('-jokers') ? ' + Jokers' : ''} · Hand #{match.handNumber}
          </span>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => {
              haptics.tap();
              setRunning((r) => !r);
            }}
            className={`h-9 inline-flex items-center gap-1.5 rounded-xl px-4 text-sm font-extrabold transition cursor-pointer ${
              running
                ? 'bg-rose-600 text-white hover:bg-rose-500'
                : 'bg-[#f5c430] text-[#13161c] hover:bg-[#fbcf48]'
            }`}
          >
            {running ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
            {running ? 'Pause' : 'Start'}
          </button>

          <button
            type="button"
            onClick={() => {
              haptics.tap();
              botClient.cancelPending();
              setRunning(false);
              setMatch(
                dealNewHand(createMatchState({ numPlayers, gameMode, flMode })),
              );
            }}
            className="h-9 inline-flex items-center gap-1.5 rounded-xl border border-white/[0.1] bg-[#252a36] px-3 text-xs font-semibold text-zinc-200 hover:bg-[#2d3342] cursor-pointer"
          >
            <RotateCcw className="h-4 w-4" />
            <span className="hidden min-[380px]:inline">Reset</span>
          </button>
        </div>
      </div>

      {/* MOBILE VIEW (<md) */}
      <div className="md:hidden flex-1 min-h-0 flex flex-col justify-between gap-2.5 overflow-hidden">
        {numPlayers === 2 ? (
          <>
            <div className="grid grid-cols-2 gap-2 shrink-0">
              {match.players.map((_, idx) => {
                const sc = match.scores[idx] ?? 0;
                return (
                  <div
                    key={idx}
                    className="rounded-xl border border-white/[0.07] bg-[#1c2029] px-2.5 py-1.5 flex items-center justify-between gap-1 text-xs tabular-nums"
                  >
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span className="font-bold text-zinc-300">S{idx + 1}</span>
                      {renderSeatSelect(idx)}
                    </div>
                    <strong className={scoreTone(sc)}>{fmtScore(sc)}</strong>
                  </div>
                );
              })}
            </div>

            <div className="flex-1 min-h-0 flex flex-col justify-start sm:justify-center gap-2 overflow-y-auto overscroll-contain py-0.5">
              {match.players.map((ps, idx) => (
                <div key={idx} className="max-w-[340px] mx-auto w-full">
                  <PlayerBoard
                    title={`Seat ${idx + 1}`}
                    isHuman={false}
                    compactOpp={false}
                    matchScore={match.scores[idx]}
                    board={ps.board}
                    discards={ps.discards}
                    inFL={ps.inFL}
                    flCardCount={ps.flCardCount}
                    hideBoard={ps.inFL && match.phase !== 'SHOWDOWN'}
                    hasButton={match.button === idx}
                    isActiveTurn={match.activePlayer === idx}
                    isThinking={running && match.activePlayer === idx}
                    fourColor={fourColor}
                    canInteract={false}
                    hasSelectedCard={false}
                    evalResult={match.evals[idx]}
                  />
                </div>
              ))}
            </div>
          </>
        ) : (
          <>
            {/* 3-Max Mobile: 3 Seat Tabs + Active Engine Selector + Focused Seat Card */}
            <div className="space-y-2 shrink-0">
              <div className="grid grid-cols-3 gap-1.5">
                {match.players.map((ps, idx) => {
                  const sc = match.scores[idx] ?? 0;
                  const active = clampedSeatIdx === idx;
                  const acting = running && match.activePlayer === idx;
                  return (
                    <button
                      key={idx}
                      type="button"
                      onClick={() => {
                        haptics.tap();
                        setSelectedSeatIdx(idx as 0 | 1 | 2);
                      }}
                      className={`h-10 rounded-xl px-2 text-xs font-bold flex items-center justify-center gap-1.5 transition cursor-pointer tabular-nums ${
                        acting
                          ? 'border-2 border-[#f5c430] bg-[#f5c430]/18 text-white'
                          : active
                            ? 'border border-[#f5c430]/65 bg-[#1c2029] text-white'
                            : 'border border-white/[0.07] bg-[#1c2029] text-zinc-400'
                      }`}
                    >
                      <span>S{idx + 1}</span>
                      <strong className={scoreTone(sc)}>{fmtScore(sc)}</strong>
                      {ps.inFL && <span className="text-[#f5c430]">FL</span>}
                    </button>
                  );
                })}
              </div>

              <div className="rounded-xl border border-white/[0.07] bg-[#1c2029] px-3 py-1.5 flex items-center justify-between gap-2 text-xs">
                <div className="flex items-center gap-2">
                  <span className="font-bold text-white">
                    Seat {clampedSeatIdx + 1} Engine
                  </span>
                  {match.button === clampedSeatIdx && (
                    <span className="inline-flex h-4 w-4 items-center justify-center rounded-full bg-white text-[10px] font-black text-[#13161c]">
                      D
                    </span>
                  )}
                </div>
                {renderSeatSelect(clampedSeatIdx)}
              </div>
            </div>

            <div className="flex-1 min-h-0 flex flex-col justify-start sm:justify-center overflow-y-auto overscroll-contain py-0.5">
              {(() => {
                const ps = match.players[clampedSeatIdx];
                return (
                  <div className="max-w-[340px] mx-auto w-full">
                    <PlayerBoard
                      key={clampedSeatIdx}
                      title={`Seat ${clampedSeatIdx + 1}`}
                      isHuman={false}
                      compactOpp={false}
                      matchScore={match.scores[clampedSeatIdx]}
                      board={ps.board}
                      discards={ps.discards}
                      inFL={ps.inFL}
                      flCardCount={ps.flCardCount}
                      hideBoard={ps.inFL && match.phase !== 'SHOWDOWN'}
                      hasButton={match.button === clampedSeatIdx}
                      isActiveTurn={match.activePlayer === clampedSeatIdx}
                      isThinking={running && match.activePlayer === clampedSeatIdx}
                      fourColor={fourColor}
                      canInteract={false}
                      hasSelectedCard={false}
                      evalResult={match.evals[clampedSeatIdx]}
                    />
                  </div>
                );
              })()}
            </div>
          </>
        )}
      </div>

      {/* DESKTOP VIEW (md+) */}
      <div className="hidden md:flex flex-1 min-h-0 flex-col justify-start gap-3 overflow-hidden">
        <div className={`shrink-0 grid gap-2.5 ${numPlayers === 3 ? 'grid-cols-3' : 'grid-cols-2'}`}>
          {Array.from({ length: numPlayers }).map((_, idx) => {
            const sc = match.scores[idx] ?? 0;
            return (
              <div
                key={idx}
                className="rounded-xl border border-white/[0.07] bg-[#1c2029] px-3 py-1.5 flex items-center justify-between gap-2 text-xs tabular-nums"
              >
                <div className="flex items-center gap-2 min-w-0">
                  <span className="font-bold text-zinc-300 shrink-0">Seat {idx + 1}</span>
                  {renderSeatSelect(idx)}
                </div>
                <strong className={`shrink-0 ${scoreTone(sc)}`}>{fmtScore(sc)}</strong>
              </div>
            );
          })}
        </div>

        <div className="flex-1 min-h-0 flex items-start lg:items-center overflow-y-auto overscroll-contain py-0.5">
          <div
            className={`w-full grid gap-3 ${
              numPlayers === 3 ? 'grid-cols-3' : 'grid-cols-2 max-w-3xl mx-auto'
            }`}
          >
            {match.players.map((ps, idx) => (
              <PlayerBoard
                key={idx}
                title={`Seat ${idx + 1}`}
                isHuman={false}
                compactOpp={numPlayers === 3}
                matchScore={match.scores[idx]}
                board={ps.board}
                discards={ps.discards}
                inFL={ps.inFL}
                flCardCount={ps.flCardCount}
                hideBoard={ps.inFL && match.phase !== 'SHOWDOWN'}
                hasButton={match.button === idx}
                isActiveTurn={match.activePlayer === idx}
                isThinking={running && match.activePlayer === idx}
                fourColor={fourColor}
                canInteract={false}
                hasSelectedCard={false}
                evalResult={match.evals[idx]}
              />
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
