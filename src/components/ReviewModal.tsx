import React, { useEffect, useState } from 'react';
import { ChevronLeft, ChevronRight, X } from 'lucide-react';
import { formatPlacementsShort } from '../engine/notation';
import type { Board, HandRecord, Move } from '../engine/types';
import { haptics } from '../utils/haptics';
import {
  botClient,
  type HandReviewReport,
  type ReviewGrade,
} from '../worker/botClient';
import { PlayingCard } from './PlayingCard';

interface ReviewModalProps {
  record: HandRecord | null;
  fourColor: boolean;
  onClose: () => void;
}

const GRADE_STYLE: Record<ReviewGrade, string> = {
  Best: 'bg-emerald-500/15 text-emerald-400 border-emerald-500/40',
  Good: 'bg-white/[0.06] text-zinc-200 border-white/[0.12]',
  Inaccuracy: 'bg-[#f5c430]/15 text-[#f5c430] border-[#f5c430]/45',
  Mistake: 'bg-amber-500/15 text-amber-300 border-amber-500/40',
  Blunder: 'bg-rose-500/18 text-rose-400 border-rose-500/45',
};

function applyMoveClone(board: Board, move: Move | null): Board {
  const out: Board = {
    top: board.top.slice(),
    mid: board.mid.slice(),
    bot: board.bot.slice(),
  };
  if (!move) return out;
  for (const pl of move.placements) {
    if (pl.row === 0) out.top.push(pl.card);
    else if (pl.row === 1) out.mid.push(pl.card);
    else out.bot.push(pl.card);
  }
  return out;
}

export const ReviewModal: React.FC<ReviewModalProps> = ({
  record,
  fourColor,
  onClose,
}) => {
  const [report, setReport] = useState<HandReviewReport | null>(null);
  const [progress, setProgress] = useState<[number, number]>([0, 0]);
  const [selectedStreetIdx, setSelectedStreetIdx] = useState(0);
  const [mobileBoardTab, setMobileBoardTab] = useState<'played' | 'best'>('best');
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!record) return;
    let cancelled = false;
    setReport(null);
    setSelectedStreetIdx(0);
    setMobileBoardTab('best');
    setError(null);

    botClient
      .reviewHand(record.snapshots, 0, 'alphaofc', (done, total) => {
        if (!cancelled) setProgress([done, total]);
      })
      .then((rep) => {
        if (!cancelled) setReport(rep);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Review failed');
        }
      });

    return () => {
      cancelled = true;
    };
  }, [record]);

  if (!record) return null;

  const entry = report?.entries[selectedStreetIdx];
  const playedBoard = entry
    ? applyMoveClone(entry.snapshot.observation.myBoard, entry.snapshot.move)
    : null;
  const bestBoard =
    entry && entry.topCandidates[0]
      ? applyMoveClone(
          entry.snapshot.observation.myBoard,
          entry.topCandidates[0].move,
        )
      : null;

  const panes =
    entry && playedBoard && bestBoard
      ? [
          {
            key: 'played' as const,
            title: `Your Play (${entry.playedEV >= 0 ? '+' : ''}${entry.playedEV.toFixed(2)})`,
            summary: entry.snapshot.move
              ? formatPlacementsShort(
                  entry.snapshot.move.placements,
                  entry.snapshot.move.discard,
                )
              : '',
            board: playedBoard,
            highlight: false,
          },
          {
            key: 'best' as const,
            title: `Best Line (${entry.bestEV >= 0 ? '+' : ''}${entry.bestEV.toFixed(2)})`,
            summary: entry.topCandidates[0]
              ? formatPlacementsShort(
                  entry.topCandidates[0].move.placements,
                  entry.topCandidates[0].move.discard,
                )
              : '',
            board: bestBoard,
            highlight: true,
          },
        ]
      : [];

  return (
    <div
      className="fixed inset-0 z-50 flex items-end sm:items-center justify-center bg-black/80 backdrop-blur-xs sm:p-4"
      onClick={onClose}
    >
      <div
        className="w-full sm:max-w-3xl max-h-[90dvh] overflow-y-auto overscroll-contain rounded-t-2xl sm:rounded-2xl border-t sm:border border-white/[0.12] bg-[#1c2029] safe-px pt-2.5 sm:p-5 pb-[calc(1rem+env(safe-area-inset-bottom))] text-[#f4f4f6] shadow-2xl space-y-2.5 animate-sheet-up"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="sm:hidden mx-auto h-1 w-10 rounded-full bg-white/20" />

        <div className="flex items-center justify-between border-b border-white/[0.08] pb-2">
          <div className="flex items-baseline gap-2 min-w-0">
            <h2 className="text-sm sm:text-base font-bold text-white truncate">
              Hand #{record.handNumber} EV Review
            </h2>
            <span className="text-xs text-zinc-400 tabular-nums shrink-0">
              {record.numPlayers}P ·{' '}
              <strong className={record.p0Score >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                {record.p0Score > 0 ? `+${record.p0Score}` : record.p0Score}
              </strong>
            </span>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close Review"
            className="rounded-lg p-1.5 text-zinc-400 hover:bg-white/[0.08] hover:text-white cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-500/35 bg-rose-500/12 p-3 text-xs text-rose-300">
            {error}
          </div>
        )}

        {!report && !error && (
          <div className="py-8 text-center space-y-2.5">
            <div className="text-xs sm:text-sm font-medium text-zinc-200 tabular-nums">
              Analyzing streets ({progress[0]}/{Math.max(1, progress[1])})…
            </div>
            <div className="mx-auto w-52 h-2 rounded-full bg-[#13161c] overflow-hidden">
              <div
                className="h-full bg-[#f5c430] transition-all"
                style={{
                  width: `${
                    progress[1] > 0 ? (progress[0] / progress[1]) * 100 : 15
                  }%`,
                }}
              />
            </div>
          </div>
        )}

        {report && (
          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-white/[0.08] bg-[#13161c] px-3 py-2">
              <div className="flex items-baseline gap-2 tabular-nums">
                <span className="text-sm font-bold text-white">
                  {report.accuracyPct}% Acc
                </span>
                <span className="text-xs text-zinc-400">
                  Loss -{report.totalEvLoss.toFixed(2)}
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-1">
                {report.entries.map((e, i) => (
                  <button
                    key={i}
                    type="button"
                    onClick={() => {
                      haptics.tap();
                      setSelectedStreetIdx(i);
                    }}
                    className={`h-9 rounded-lg border px-2.5 text-xs font-bold transition cursor-pointer ${
                      i === selectedStreetIdx
                        ? `ring-1 ring-[#f5c430] ${GRADE_STYLE[e.grade]}`
                        : `${GRADE_STYLE[e.grade]} opacity-70 hover:opacity-100`
                    }`}
                  >
                    S{e.snapshot.street}
                  </button>
                ))}
              </div>
            </div>

            {report.entries.length === 0 && (
              <div className="text-center text-xs sm:text-sm text-zinc-400 py-6">
                No normal-street decisions to review (Fantasyland hand).
              </div>
            )}

            {entry && panes.length === 2 && (
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 text-xs font-bold">
                    <span>Street {entry.snapshot.street}</span>
                    <span
                      className={`rounded-md border px-2 py-0.5 text-xs font-semibold tabular-nums ${
                        GRADE_STYLE[entry.grade]
                      }`}
                    >
                      {entry.grade} (-{entry.evLoss.toFixed(2)})
                    </span>
                  </div>

                  <div className="flex items-center gap-1.5">
                    <div className="md:hidden h-9 flex rounded-xl border border-white/[0.08] bg-[#13161c] p-0.5 text-xs">
                      {(['played', 'best'] as const).map((k) => (
                        <button
                          key={k}
                          type="button"
                          onClick={() => {
                            haptics.tap();
                            setMobileBoardTab(k);
                          }}
                          className={`rounded-lg px-2.5 font-bold cursor-pointer ${
                            mobileBoardTab === k
                              ? 'bg-[#f5c430] text-[#13161c]'
                              : 'text-zinc-400'
                          }`}
                        >
                          {k === 'played' ? 'Played' : 'Best'}
                        </button>
                      ))}
                    </div>

                    <button
                      type="button"
                      disabled={selectedStreetIdx === 0}
                      onClick={() => setSelectedStreetIdx((s) => Math.max(0, s - 1))}
                      aria-label="Previous Street"
                      className="h-9 w-9 inline-flex items-center justify-center rounded-xl border border-white/[0.1] bg-[#252a36] text-zinc-200 disabled:opacity-30 cursor-pointer"
                    >
                      <ChevronLeft className="h-4 w-4" />
                    </button>
                    <button
                      type="button"
                      disabled={selectedStreetIdx >= report.entries.length - 1}
                      onClick={() =>
                        setSelectedStreetIdx((s) =>
                          Math.min(report.entries.length - 1, s + 1),
                        )
                      }
                      aria-label="Next Street"
                      className="h-9 w-9 inline-flex items-center justify-center rounded-xl border border-white/[0.1] bg-[#252a36] text-zinc-200 disabled:opacity-30 cursor-pointer"
                    >
                      <ChevronRight className="h-4 w-4" />
                    </button>
                  </div>
                </div>

                <div className="grid gap-2.5 md:grid-cols-2">
                  {panes.map((pane) => (
                    <div
                      key={pane.key}
                      className={`${
                        pane.key === mobileBoardTab ? 'block' : 'hidden md:block'
                      } rounded-xl border p-2.5 space-y-1.5 ${
                        pane.highlight
                          ? 'border-[#f5c430]/55 bg-[#f5c430]/[0.06]'
                          : 'border-white/[0.08] bg-[#13161c]'
                      }`}
                    >
                      <div className="flex items-center justify-between text-xs font-bold tabular-nums gap-2">
                        <span className={pane.highlight ? 'text-[#f5c430]' : 'text-white'}>
                          {pane.title}
                        </span>
                        <span className="font-mono text-xs font-normal text-zinc-400 truncate">
                          {pane.summary}
                        </span>
                      </div>
                      {(['top', 'mid', 'bot'] as const).map((rk) => (
                        <div key={rk} className="flex items-center gap-1.5">
                          <span className="w-8 text-xs font-semibold uppercase tracking-wider text-zinc-500">
                            {rk}
                          </span>
                          <div className="flex flex-wrap gap-1 sm:gap-1.5">
                            {pane.board[rk].map((c) => (
                              <PlayingCard
                                key={c}
                                card={c}
                                size="sm"
                                fourColor={fourColor}
                                noAnimate
                              />
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
