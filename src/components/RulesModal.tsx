import React, { useState } from 'react';
import { X } from 'lucide-react';
import { haptics } from '../utils/haptics';

interface RulesModalProps {
  open: boolean;
  onClose: () => void;
}

type RulesTab = 'rules' | 'royalties' | 'controls';

export const RulesModal: React.FC<RulesModalProps> = ({ open, onClose }) => {
  const [tab, setTab] = useState<RulesTab>('rules');

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-end sm:items-center justify-center bg-black/75 backdrop-blur-xs sm:p-4"
      onClick={onClose}
    >
      <div
        className="w-full sm:max-w-lg max-h-[88dvh] overflow-y-auto overscroll-contain rounded-t-2xl sm:rounded-2xl border-t sm:border border-white/[0.12] bg-[#1c2029] safe-px pt-3 sm:p-5 pb-[calc(1.25rem+env(safe-area-inset-bottom))] text-[#f4f4f6] shadow-2xl space-y-3 animate-sheet-up"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="sm:hidden mx-auto h-1 w-10 rounded-full bg-white/20" />

        <div className="flex items-center justify-between border-b border-white/[0.08] pb-2.5">
          <div className="flex h-9 items-center gap-1 rounded-xl bg-[#13161c] p-0.5 text-xs">
            {(
              [
                ['rules', 'Rules'],
                ['royalties', 'Royalties'],
                ['controls', 'Controls'],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => {
                  haptics.tap();
                  setTab(id);
                }}
                className={`h-full rounded-lg px-3 font-bold transition cursor-pointer ${
                  tab === id
                    ? 'bg-[#f5c430] text-[#13161c]'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close Rules"
            className="rounded-lg p-1.5 text-zinc-400 hover:bg-white/[0.08] hover:text-white cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {tab === 'rules' && (
          <div className="space-y-2.5 text-xs sm:text-sm leading-relaxed">
            <section className="rounded-xl border border-white/[0.07] bg-[#13161c] p-3 space-y-1">
              <h3 className="font-bold text-[#f5c430]">Hand &amp; Foul Rule</h3>
              <p className="text-zinc-300">
                Place 13 cards across <strong className="text-white">Bottom (5)</strong>,{' '}
                <strong className="text-white">Middle (5)</strong>, and{' '}
                <strong className="text-white">Top (3 — no straights or flushes)</strong>{' '}
                so that <span className="font-mono text-[#f5c430]">Bottom ≥ Middle ≥ Top</span>.
                Heads-up scoring awards +1 per row, +3 scoop, +6 vs fouled hand, plus royalty diffs.
              </p>
            </section>

            <section className="rounded-xl border border-white/[0.07] bg-[#13161c] p-3 space-y-1">
              <h4 className="font-bold text-[#f5c430]">Pineapple &amp; Classic</h4>
              <p className="text-zinc-300">
                Pineapple deals 5 cards on S1, then 3 on S2–S5 (place 2, muck 1).
                Classic deals 5 on S1, then 1 per street S2–S9.
                Joker variants add two wild jokers; a joker takes the best available rank and suit
                for its row when hands are scored.
              </p>
            </section>

            <section className="rounded-xl border border-white/[0.07] bg-[#13161c] p-3 space-y-1">
              <h4 className="font-bold text-[#f5c430]">Fantasyland &amp; Button Freeze</h4>
              <p className="text-zinc-300">
                Qualify with <strong className="text-white">QQ+</strong> on Top:
                Progressive deals QQ=14, KK=15, AA=16, Trips=17 (Standard=14,
                Classic=13). Stay with <strong className="text-white">Trips Top</strong> or{' '}
                <strong className="text-white">Quads+ Bottom</strong>. Button freezes during FL.
              </p>
            </section>
          </div>
        )}

        {tab === 'royalties' && (
          <div className="grid grid-cols-1 min-[420px]:grid-cols-3 gap-2 text-xs tabular-nums">
            <div className="rounded-xl border border-white/[0.07] bg-[#13161c] p-2.5">
              <h4 className="mb-1.5 font-bold text-[#f5c430]">Top</h4>
              <div className="space-y-1 text-zinc-300">
                <div className="flex justify-between"><span>66–JJ</span><span>+1–6</span></div>
                <div className="flex justify-between"><span>QQ (FL)</span><span>+7</span></div>
                <div className="flex justify-between"><span>KK (FL)</span><span>+8</span></div>
                <div className="flex justify-between"><span>AA (FL)</span><span>+9</span></div>
                <div className="flex justify-between"><span>222–AAA</span><span>+10–22</span></div>
              </div>
            </div>

            <div className="rounded-xl border border-white/[0.07] bg-[#13161c] p-2.5">
              <h4 className="mb-1.5 font-bold text-[#f5c430]">Middle</h4>
              <div className="space-y-1 text-zinc-300">
                <div className="flex justify-between"><span>Trips</span><span>+2</span></div>
                <div className="flex justify-between"><span>Straight</span><span>+4</span></div>
                <div className="flex justify-between"><span>Flush</span><span>+8</span></div>
                <div className="flex justify-between"><span>Full Hs</span><span>+12</span></div>
                <div className="flex justify-between"><span>Quads</span><span>+20</span></div>
                <div className="flex justify-between"><span>SF</span><span>+30</span></div>
                <div className="flex justify-between"><span>Royal</span><span>+50</span></div>
              </div>
            </div>

            <div className="rounded-xl border border-white/[0.07] bg-[#13161c] p-2.5">
              <h4 className="mb-1.5 font-bold text-[#f5c430]">Bottom</h4>
              <div className="space-y-1 text-zinc-300">
                <div className="flex justify-between"><span>Straight</span><span>+2</span></div>
                <div className="flex justify-between"><span>Flush</span><span>+4</span></div>
                <div className="flex justify-between"><span>Full Hs</span><span>+6</span></div>
                <div className="flex justify-between"><span>Quads</span><span>+10</span></div>
                <div className="flex justify-between"><span>SF</span><span>+15</span></div>
                <div className="flex justify-between"><span>Royal</span><span>+25</span></div>
              </div>
            </div>
          </div>
        )}

        {tab === 'controls' && (
          <div className="space-y-2.5 text-xs sm:text-sm text-zinc-300 leading-relaxed">
            <div className="rounded-xl border border-white/[0.07] bg-[#13161c] p-3 space-y-1">
              <h4 className="font-bold text-[#f5c430]">Touch &amp; Mouse</h4>
              <p>
                Drag cards directly onto Top, Mid, or Bot rows, drag onto another draft card
                to swap, or drag back to the tray to unplace. Tap a card and tap an open slot
                to place rapidly. Tap <strong className="text-[#f5c430]">Set</strong> to confirm.
              </p>
            </div>
            <div className="rounded-xl border border-white/[0.07] bg-[#13161c] p-3 space-y-1">
              <h4 className="font-bold text-[#f5c430]">Keyboard Shortcuts</h4>
              <p>
                <strong className="text-white">1 / 2 / 3</strong> or <strong className="text-white">T / M / B</strong> place selected card,{' '}
                <strong className="text-white">← / →</strong> cycle cards,{' '}
                <strong className="text-white">Z</strong> undoes last draft placement, and{' '}
                <strong className="text-white">Enter</strong> confirms Set or Next Hand.
              </p>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
