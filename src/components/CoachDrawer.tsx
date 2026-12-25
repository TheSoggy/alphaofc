import React, { useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, Download, Upload, X } from 'lucide-react';
import { exportHandToJson, exportHandToText, importHandFromJson } from '../engine/notation';
import type { HandRecord } from '../engine/types';
import type { CoachState, SessionStats } from '../types/ui';
import { haptics } from '../utils/haptics';

interface CoachDrawerProps {
  open: boolean;
  onClose: () => void;
  coach: CoachState;
  canAnalyze: boolean;
  poolThreads: number;
  lastBotMeta: { rollouts: number; elapsedMs: number; usedNN?: boolean } | null;
  stats: SessionStats;
  history: HandRecord[];
  onAnalyze: (deep?: boolean) => void;
  onApplyCandidate: (idx: number) => void;
  onReviewRecord: (record: HandRecord) => void;
  onImportRecord: (record: HandRecord) => void;
  onResetStats: () => void;
}

const HISTORY_PAGE_SIZE = 4;

export const CoachDrawer: React.FC<CoachDrawerProps> = ({
  open,
  onClose,
  coach,
  canAnalyze,
  poolThreads,
  lastBotMeta,
  stats,
  history,
  onAnalyze,
  onApplyCandidate,
  onReviewRecord,
  onImportRecord,
  onResetStats,
}) => {
  const [tab, setTab] = useState<'coach' | 'stats'>('coach');
  const [historyPage, setHistoryPage] = useState(0);
  const [importError, setImportError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  if (!open) return null;

  void poolThreads;

  const hands = stats.handsPlayed;
  const ptsPerHand = hands > 0 ? (stats.netPoints / hands).toFixed(2) : '0.00';
  const foulPct = hands > 0 ? ((stats.fouls / hands) * 100).toFixed(1) : '0.0';
  const flPct = hands > 0 ? ((stats.flEntries / hands) * 100).toFixed(1) : '0.0';
  const scoopPct = hands > 0 ? ((stats.scoops / hands) * 100).toFixed(1) : '0.0';

  const totalPages = Math.max(1, Math.ceil(Math.min(history.length, 40) / HISTORY_PAGE_SIZE));
  const safePage = Math.min(historyPage, totalPages - 1);
  const visibleHistory = history.slice(
    safePage * HISTORY_PAGE_SIZE,
    safePage * HISTORY_PAGE_SIZE + HISTORY_PAGE_SIZE,
  );

  const handleExportLatest = (asText: boolean) => {
    if (history.length === 0) return;
    const latest = history[0];
    const content = asText ? exportHandToText(latest) : exportHandToJson(latest);
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = asText
      ? `alphaofc-hand-${latest.handNumber}.txt`
      : `alphaofc-hand-${latest.handNumber}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setImportError(null);
    try {
      const txt = await file.text();
      const rec = importHandFromJson(txt);
      onImportRecord(rec);
    } catch (err) {
      setImportError(err instanceof Error ? err.message : 'Failed to import hand');
    } finally {
      e.target.value = '';
    }
  };

  const nnActive = coach.usedNeuralNet ?? lastBotMeta?.usedNN;

  const panelBody = (
    <>
      <div className="flex items-center justify-between border-b border-white/[0.08] pb-2.5 shrink-0">
        <div className="flex h-9 gap-1 rounded-xl bg-[#13161c] p-0.5 text-xs">
          <button
            type="button"
            onClick={() => {
              haptics.tap();
              setTab('coach');
            }}
            className={`rounded-lg px-3 font-bold transition cursor-pointer ${
              tab === 'coach'
                ? 'bg-[#f5c430] text-[#13161c]'
                : 'text-zinc-400 hover:text-zinc-200'
            }`}
          >
            Coach
          </button>
          <button
            type="button"
            onClick={() => {
              haptics.tap();
              setTab('stats');
            }}
            className={`rounded-lg px-3 font-bold tabular-nums transition cursor-pointer ${
              tab === 'stats'
                ? 'bg-[#f5c430] text-[#13161c]'
                : 'text-zinc-400 hover:text-zinc-200'
            }`}
          >
            Stats ({hands})
          </button>
        </div>

        <button
          type="button"
          onClick={onClose}
          aria-label="Close Coach"
          className="rounded-lg p-1.5 text-zinc-400 hover:bg-white/[0.08] hover:text-white cursor-pointer"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {tab === 'coach' ? (
        <div className="flex-1 min-h-0 flex flex-col justify-between gap-2.5 overflow-hidden">
          <div className="flex-1 min-h-0 overflow-y-auto overscroll-contain space-y-2.5 pr-0.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs text-zinc-400 tabular-nums truncate">
                {coach.candidates.length > 0 && coach.elapsedMs !== undefined
                  ? `${coach.rolloutsRun ?? 0} sims · ${Math.round(coach.elapsedMs)}ms${nnActive ? ' · NN' : ''}`
                  : nnActive
                    ? 'NN Ready'
                    : 'Ready'}
              </span>

              <div className="flex items-center gap-2 shrink-0">
                <button
                  type="button"
                  onClick={() => {
                    haptics.tap();
                    onAnalyze(false);
                  }}
                  disabled={!canAnalyze || coach.loading || coach.deepLoading}
                  className="h-9 rounded-xl bg-[#f5c430] px-3.5 text-xs font-extrabold text-[#13161c] hover:bg-[#fbcf48] disabled:opacity-40 transition cursor-pointer"
                >
                  {coach.loading ? 'Analyzing…' : 'Analyze'}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    haptics.tap();
                    onAnalyze(true);
                  }}
                  disabled={!canAnalyze || coach.loading || coach.deepLoading}
                  className="h-9 rounded-xl border border-white/[0.1] bg-[#252a36] px-3 text-xs font-semibold text-white hover:bg-[#2d3342] disabled:opacity-40 transition cursor-pointer"
                  title="Run deep 8-second parallel PUCT search"
                >
                  {coach.deepLoading ? '8s…' : 'Deep 8s'}
                </button>
              </div>
            </div>

            {coach.error && (
              <div className="rounded-xl border border-rose-500/35 bg-rose-500/12 p-2.5 text-xs text-rose-300">
                {coach.error}
              </div>
            )}

            {coach.candidates.length > 0 ? (
              <div className="space-y-2">
                <div className="text-xs text-zinc-400 px-0.5">
                  EV = expected points per hand · tap Apply to preview
                </div>
                {coach.candidates.slice(0, 3).map((cand, idx) => (
                  <div
                    key={idx}
                    className={`rounded-xl border p-2.5 text-xs space-y-1.5 ${
                      idx === 0
                        ? 'border-[#f5c430]/55 bg-[#f5c430]/[0.08]'
                        : 'border-white/[0.08] bg-[#252a36]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-sm font-bold text-white tabular-nums">
                        #{idx + 1} · EV{' '}
                        <span
                          className={
                            cand.ev >= 0 ? 'text-emerald-400' : 'text-rose-400'
                          }
                        >
                          {cand.ev >= 0 ? `+${cand.ev.toFixed(2)}` : cand.ev.toFixed(2)}
                        </span>
                      </span>

                      <button
                        type="button"
                        onClick={() => onApplyCandidate(idx)}
                        disabled={!canAnalyze}
                        className="h-8 rounded-lg bg-[#f5c430] px-3 text-xs font-extrabold text-[#13161c] hover:bg-[#fbcf48] disabled:opacity-40 cursor-pointer"
                      >
                        Apply
                      </button>
                    </div>

                    <div className="font-mono text-xs text-zinc-100 leading-snug truncate">
                      {cand.summary}
                    </div>

                    <div className="flex flex-wrap gap-2.5 text-xs text-zinc-400 tabular-nums">
                      {cand.prior !== undefined && (
                        <span className="text-[#f5c430]">
                          Prior {(cand.prior * 100).toFixed(0)}%
                        </span>
                      )}
                      <span>Foul {(cand.foulRate * 100).toFixed(0)}%</span>
                      <span>FL {(cand.flRate * 100).toFixed(0)}%</span>
                      <span>Roy +{cand.avgRoyalties.toFixed(1)}</span>
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="rounded-xl border border-white/[0.07] bg-[#13161c] p-5 text-center text-xs sm:text-sm text-zinc-400">
                Tap <strong className="font-bold text-white">Analyze</strong> on your turn
                for EV lines.
              </div>
            )}
          </div>

          {lastBotMeta && (
            <div className="hidden lg:flex shrink-0 rounded-xl border border-white/[0.07] bg-[#13161c] px-3 py-2 text-xs text-zinc-400 justify-between tabular-nums">
              <span>Last bot move</span>
              <span className="text-zinc-200">
                {lastBotMeta.rollouts.toLocaleString()} sims ·{' '}
                {Math.round(lastBotMeta.elapsedMs)}ms
              </span>
            </div>
          )}
        </div>
      ) : (
        <div className="flex-1 min-h-0 flex flex-col justify-between gap-2 overflow-hidden">
          <div className="flex-1 min-h-0 overflow-y-auto overscroll-contain space-y-2.5 pr-0.5">
            <div className="grid grid-cols-2 gap-2 text-xs tabular-nums">
              <div className="rounded-xl border border-white/[0.07] bg-[#252a36] p-2.5">
                <div className="text-xs text-zinc-400">Net Score</div>
                <div
                  className={`text-base font-bold ${
                    stats.netPoints > 0
                      ? 'text-emerald-400'
                      : stats.netPoints < 0
                        ? 'text-rose-400'
                        : 'text-white'
                  }`}
                >
                  {stats.netPoints > 0 ? `+${stats.netPoints}` : stats.netPoints}
                </div>
                <div className="text-xs text-zinc-500">{ptsPerHand} / hand</div>
              </div>

              <div className="rounded-xl border border-white/[0.07] bg-[#252a36] p-2.5">
                <div className="text-xs text-zinc-400">Foul Rate</div>
                <div className="text-base font-bold text-white">
                  {foulPct}%
                </div>
                <div className="text-xs text-zinc-500">
                  {stats.fouls} / {hands} hands
                </div>
              </div>

              <div className="rounded-xl border border-white/[0.07] bg-[#252a36] p-2.5">
                <div className="text-xs text-zinc-400">FL Entry</div>
                <div className="text-base font-bold text-[#f5c430]">
                  {flPct}%
                </div>
                <div className="text-xs text-zinc-500">Scoop {scoopPct}%</div>
              </div>

              <div className="rounded-xl border border-white/[0.07] bg-[#252a36] p-2.5">
                <div className="text-xs text-zinc-400">Best Hand</div>
                <div className="text-base font-bold text-emerald-400">
                  +{stats.bestHandRoyalty}
                </div>
                <div className="text-xs text-zinc-500">Royalty peak</div>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => handleExportLatest(false)}
                  disabled={history.length === 0}
                  className="h-9 inline-flex items-center gap-1 rounded-lg border border-white/[0.08] bg-[#252a36] px-2.5 text-xs font-medium text-zinc-200 hover:bg-[#2d3342] disabled:opacity-40 cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5" />
                  JSON
                </button>
                <button
                  type="button"
                  onClick={() => handleExportLatest(true)}
                  disabled={history.length === 0}
                  className="h-9 inline-flex items-center gap-1 rounded-lg border border-white/[0.08] bg-[#252a36] px-2.5 text-xs font-medium text-zinc-200 hover:bg-[#2d3342] disabled:opacity-40 cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5" />
                  Text
                </button>
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="h-9 inline-flex items-center gap-1 rounded-lg border border-white/[0.08] bg-[#252a36] px-2.5 text-xs font-medium text-zinc-200 hover:bg-[#2d3342] cursor-pointer"
                >
                  <Upload className="h-3.5 w-3.5" />
                  Import
                </button>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".json,application/json"
                  onChange={handleImportFile}
                  className="hidden"
                />
              </div>

              <button
                type="button"
                onClick={() => {
                  setHistoryPage(0);
                  onResetStats();
                }}
                className="h-9 px-2 text-xs font-medium text-zinc-400 hover:text-rose-400 cursor-pointer"
              >
                Reset
              </button>
            </div>

            {importError && (
              <div className="text-xs text-rose-400">{importError}</div>
            )}

            <div className="space-y-1.5">
              {visibleHistory.length === 0 ? (
                <div className="rounded-xl border border-white/[0.06] bg-[#13161c] p-3 text-center text-xs text-zinc-500">
                  No completed hands yet.
                </div>
              ) : (
                visibleHistory.map((h, hIdx) => (
                  <div
                    key={`${h.handNumber}-${h.numPlayers}-${hIdx}`}
                    className="rounded-xl border border-white/[0.07] bg-[#252a36] px-3 py-2 text-xs flex items-center justify-between gap-2"
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-2 font-bold tabular-nums">
                        <span className="text-zinc-200">
                          #{h.handNumber} ({h.numPlayers}P)
                        </span>
                        <span
                          className={
                            h.p0Score > 0
                              ? 'text-emerald-400'
                              : h.p0Score < 0
                                ? 'text-rose-400'
                                : 'text-zinc-400'
                          }
                        >
                          {h.p0Score > 0 ? `+${h.p0Score}` : h.p0Score}
                        </span>
                      </div>
                      <div className="text-xs text-zinc-400 truncate">
                        {h.p0Eval.fouled
                          ? 'Foul'
                          : `${h.p0Eval.topLabel} / ${h.p0Eval.midLabel} (+${h.p0Eval.totalRoyalty})`}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => onReviewRecord(h)}
                      className="shrink-0 h-8 rounded-lg border border-white/[0.1] bg-[#1c2029] px-2.5 text-xs font-semibold text-white hover:bg-[#13161c] cursor-pointer"
                    >
                      Review
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>

          {history.length > HISTORY_PAGE_SIZE && (
            <div className="shrink-0 flex items-center justify-between pt-2 border-t border-white/[0.08] text-xs text-zinc-400 tabular-nums">
              <button
                type="button"
                disabled={safePage === 0}
                onClick={() => setHistoryPage((p) => Math.max(0, p - 1))}
                className="h-9 inline-flex items-center gap-1 rounded-lg px-2.5 hover:bg-white/[0.06] disabled:opacity-30 cursor-pointer"
              >
                <ChevronLeft className="h-4 w-4" />
                Prev
              </button>
              <span>
                Page {safePage + 1} / {totalPages}
              </span>
              <button
                type="button"
                disabled={safePage >= totalPages - 1}
                onClick={() => setHistoryPage((p) => Math.min(totalPages - 1, p + 1))}
                className="h-9 inline-flex items-center gap-1 rounded-lg px-2.5 hover:bg-white/[0.06] disabled:opacity-30 cursor-pointer"
              >
                Next
                <ChevronRight className="h-4 w-4" />
              </button>
            </div>
          )}
        </div>
      )}
    </>
  );

  return (
    <>
      {/* Desktop fixed sidebar */}
      <aside className="hidden lg:flex w-80 xl:w-96 h-full shrink-0 rounded-2xl border border-white/[0.07] bg-[#1c2029] p-3.5 flex-col gap-2.5 overflow-hidden">
        {panelBody}
      </aside>

      {/* Mobile native Bottom Sheet overlay */}
      <div
        className="lg:hidden fixed inset-0 z-40 flex flex-col justify-end bg-black/65 backdrop-blur-xs"
        onClick={onClose}
      >
        <div
          onClick={(e) => e.stopPropagation()}
          className="w-full max-h-[85dvh] rounded-t-2xl border-t border-white/[0.12] bg-[#1c2029] safe-px pt-3 pb-[calc(1.5rem+env(safe-area-inset-bottom))] shadow-2xl flex flex-col gap-3 overflow-hidden animate-sheet-up"
        >
          <div className="mx-auto h-1 w-10 shrink-0 rounded-full bg-white/20" />
          {panelBody}
        </div>
      </div>
    </>
  );
};
