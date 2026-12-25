import React from 'react';
import type { BoardEval, MultiShowdownResult, NumPlayers } from '../engine/types';

interface ShowdownBannerProps {
  numPlayers: NumPlayers;
  p0Score: number;
  evals: BoardEval[];
  wasInFL: boolean[];
  multiShowdown: MultiShowdownResult;
  nextFLCards: number[];
  onReviewHand: () => void;
  onNextHand: () => void;
}

export const ShowdownBanner: React.FC<ShowdownBannerProps> = ({
  numPlayers,
  p0Score,
  evals,
  wasInFL,
  multiShowdown,
  nextFLCards,
  onReviewHand,
  onNextHand,
}) => {
  const isWin = p0Score > 0;
  const isLoss = p0Score < 0;
  const p0Eval = evals[0];
  const p1Pair = multiShowdown.pairResults[0][1];
  const p2Pair = numPlayers === 3 ? multiShowdown.pairResults[0][2] : null;

  return (
    <div
      className={`shrink-0 rounded-2xl border bg-[#1c2029] px-3.5 sm:px-4 py-3 flex flex-col min-[440px]:flex-row min-[440px]:items-center justify-between gap-2.5 ${
        isWin
          ? 'border-emerald-500/40'
          : isLoss
            ? 'border-rose-500/40'
            : 'border-white/[0.08]'
      }`}
    >
      <div className="min-w-0 space-y-1">
        <div className="flex flex-wrap items-center gap-1.5 tabular-nums">
          <span
            className={`text-base font-extrabold tracking-tight ${
              isWin
                ? 'text-emerald-400'
                : isLoss
                  ? 'text-rose-400'
                  : 'text-white'
            }`}
          >
            {p0Score > 0
              ? `Win +${p0Score}`
              : p0Score < 0
                ? `Loss ${p0Score}`
                : 'Push 0'}
          </span>

          {numPlayers === 2 &&
            p1Pair &&
            p1Pair.scoopBonus !== 0 &&
            p1Pair.foulBonus === 0 && (
              <span className="rounded bg-[#f5c430] px-1.5 py-0.5 text-xs font-extrabold text-[#13161c]">
                {p1Pair.scoopBonus > 0 ? 'Scoop +3' : 'Scooped -3'}
              </span>
            )}

          {p0Eval.fouled && (
            <span className="rounded bg-rose-600 px-1.5 py-0.5 text-xs font-extrabold text-white">
              Fouled
            </span>
          )}

          {nextFLCards[0] > 0 && (
            <span className="rounded bg-[#f5c430] px-1.5 py-0.5 text-xs font-extrabold text-[#13161c]">
              {wasInFL[0]
                ? `Stay FL (${nextFLCards[0]})`
                : `FL ${nextFLCards[0]}`}
            </span>
          )}
        </div>

        <div className="text-xs text-zinc-400 tabular-nums truncate">
          {numPlayers === 2 && p1Pair ? (
            <>
              Lines{' '}
              <strong className="font-bold text-white">
                {p1Pair.linePoints > 0 ? `+${p1Pair.linePoints}` : p1Pair.linePoints}
              </strong>
              {' · '}
              Roy{' '}
              <strong className="font-bold text-white">
                +{p0Eval.totalRoyalty} vs +{evals[1].totalRoyalty}
              </strong>
            </>
          ) : (
            <>
              {p1Pair && (
                <>
                  B1{' '}
                  <strong className="font-bold text-white">
                    {p1Pair.totalP0 > 0 ? `+${p1Pair.totalP0}` : p1Pair.totalP0}
                  </strong>
                  {' · '}
                </>
              )}
              {p2Pair && (
                <>
                  B2{' '}
                  <strong className="font-bold text-white">
                    {p2Pair.totalP0 > 0 ? `+${p2Pair.totalP0}` : p2Pair.totalP0}
                  </strong>
                  {' · '}
                </>
              )}
              Roy <strong className="font-bold text-white">+{p0Eval.totalRoyalty}</strong>
            </>
          )}
        </div>
      </div>

      <div className="flex items-center gap-2 shrink-0 w-full min-[440px]:w-auto">
        <button
          type="button"
          onClick={onReviewHand}
          className="flex-1 min-[440px]:flex-none h-11 rounded-xl bg-[#262c38] border border-white/[0.08] px-3.5 sm:px-4 text-sm font-semibold text-white hover:bg-[#2f3644] transition cursor-pointer"
        >
          Review
        </button>

        <button
          type="button"
          onClick={onNextHand}
          className="flex-1 min-[440px]:flex-none h-11 rounded-xl bg-[#f5c430] px-4 sm:px-5 text-sm font-extrabold text-[#13161c] hover:bg-[#fbcf48] active:scale-[0.98] transition cursor-pointer"
        >
          Next Hand
        </button>
      </div>
    </div>
  );
};
