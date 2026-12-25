import React, { useEffect, useRef, useState } from 'react';
import {
  BookOpen,
  ChevronDown,
  ChevronLeft,
  Cpu,
  LayoutGrid,
  MoreHorizontal,
  RotateCcw,
  SlidersHorizontal,
  Spade,
  Sparkles,
  Swords,
  Target,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import type {
  Difficulty,
  FLMode,
  GameMode,
  NumPlayers,
  PlayerId,
} from '../engine/types';
import type { AppScreen } from '../types/ui';
import { haptics } from '../utils/haptics';

interface TopBarProps {
  screen: AppScreen;
  onScreenChange: (s: AppScreen) => void;
  scores: number[];
  handNumber: number;
  button: PlayerId;
  inFLFlags: boolean[];
  numPlayers: NumPlayers;
  difficulty: Difficulty;
  gameMode: GameMode;
  flMode: FLMode;
  fourColor: boolean;
  soundEnabled: boolean;
  coachOpen: boolean;
  openSettingsTrigger?: number;
  onNumPlayersChange: (n: NumPlayers) => void;
  onDifficultyChange: (d: Difficulty) => void;
  onGameModeChange: (m: GameMode) => void;
  onFLModeChange: (f: FLMode) => void;
  onToggleFourColor: () => void;
  onToggleSound: () => void;
  onToggleCoach: () => void;
  onOpenRules: () => void;
  onNewMatch: () => void;
}

const DIFF_LABELS: Record<Difficulty, string> = {
  fast: 'Fast',
  club: 'Club',
  shark: 'Shark',
  alphaofc: 'AlphaOFC',
};

const MODES: ReadonlyArray<{
  id: AppScreen;
  label: string;
  desc: string;
  Icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: 'play', label: 'Play Table', desc: 'Play 2-Max or 3-Max vs AI', Icon: Spade },
  { id: 'solver', label: 'Board Solver', desc: 'Find best EV line for any spot', Icon: Cpu },
  { id: 'trainer', label: 'Spot Trainer', desc: 'Drill difficult street decisions', Icon: Target },
  { id: 'arena', label: 'Bot Arena', desc: 'Watch engine tiers play live', Icon: Swords },
];

export const TopBar: React.FC<TopBarProps> = ({
  screen,
  onScreenChange,
  scores,
  handNumber,
  button,
  inFLFlags,
  numPlayers,
  difficulty,
  gameMode,
  flMode,
  fourColor,
  soundEnabled,
  coachOpen,
  openSettingsTrigger = 0,
  onNumPlayersChange,
  onDifficultyChange,
  onGameModeChange,
  onFLModeChange,
  onToggleFourColor,
  onToggleSound,
  onToggleCoach,
  onOpenRules,
  onNewMatch,
}) => {
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [modeMenuOpen, setModeMenuOpen] = useState(false);
  const settingsRef = useRef<HTMLDivElement>(null);
  const fmt = (n: number) => (n > 0 ? `+${n}` : `${n}`);

  useEffect(() => {
    if (openSettingsTrigger > 0) {
      setModeMenuOpen(false);
      setSettingsOpen(true);
    }
  }, [openSettingsTrigger]);

  useEffect(() => {
    if (!settingsOpen && !modeMenuOpen) return;
    const onPointerDown = (e: PointerEvent) => {
      if (
        settingsOpen &&
        settingsRef.current &&
        !settingsRef.current.contains(e.target as Node)
      ) {
        // Ignore clicks inside fixed mobile bottom-sheet backdrop handler (handled via overlay onClick)
        if (window.innerWidth >= 1024) {
          setSettingsOpen(false);
        }
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setSettingsOpen(false);
        setModeMenuOpen(false);
      }
    };
    document.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [settingsOpen, modeMenuOpen]);

  const segBtn = (active: boolean) =>
    `flex flex-1 items-center justify-center h-9 rounded-lg px-2.5 text-center text-xs font-semibold transition cursor-pointer ${
      active
        ? 'bg-[#f5c430]/18 text-[#f5c430] border border-[#f5c430]/55'
        : 'border border-white/[0.08] bg-[#252a36] text-zinc-400 hover:text-zinc-200'
    }`;

  const screenTitle =
    screen === 'solver'
      ? 'Board Solver'
      : screen === 'trainer'
        ? 'Spot Trainer'
        : screen === 'arena'
          ? 'Bot Arena'
          : 'AlphaOFC';

  const scoreTone = (sc: number) =>
    sc > 0 ? 'text-emerald-400' : sc < 0 ? 'text-rose-400' : 'text-zinc-200';

  const settingsBody = (
    <>
      <div className="space-y-3 text-xs">
        <div>
          <div className="mb-1.5 text-xs text-zinc-400">Table</div>
          <div className="flex gap-2">
            {([2, 3] as const).map((n) => (
              <button
                key={n}
                type="button"
                onClick={() => {
                  haptics.tap();
                  onNumPlayersChange(n);
                }}
                className={segBtn(numPlayers === n)}
              >
                {n}-Max
              </button>
            ))}
          </div>
        </div>

        <div>
          <div className="mb-1.5 text-xs text-zinc-400">Engine</div>
          <div className="grid grid-cols-2 gap-2">
            {(['fast', 'club', 'shark', 'alphaofc'] as const).map((d) => (
              <button
                key={d}
                type="button"
                onClick={() => {
                  haptics.tap();
                  onDifficultyChange(d);
                }}
                className={segBtn(difficulty === d)}
              >
                {DIFF_LABELS[d]}
              </button>
            ))}
          </div>
        </div>

        <div>
          <div className="mb-1.5 text-xs text-zinc-400">Variant</div>
          <div className="grid grid-cols-2 gap-2">
            {(
              [
                ['pineapple', 'Pineapple'],
                ['classic', 'Classic'],
                ['pineapple-jokers', 'Pineapple + Jokers'],
                ['classic-jokers', 'Classic + Jokers'],
              ] as const
            ).map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                onClick={() => {
                  haptics.tap();
                  onGameModeChange(mode);
                }}
                className={`${segBtn(gameMode === mode)} w-full min-w-0 px-1.5 text-[11px] sm:text-xs truncate`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div>
          <div className="mb-1.5 text-xs text-zinc-400">Fantasyland</div>
          <div className="flex gap-2">
            {(
              [
                ['progressive', 'Progressive'],
                ['standard', 'Standard'],
              ] as const
            ).map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                onClick={() => {
                  haptics.tap();
                  onFLModeChange(mode);
                }}
                className={segBtn(flMode === mode)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="flex items-center justify-between gap-2 pt-3 border-t border-white/[0.08]">
        <button
          type="button"
          onClick={() => {
            haptics.tap();
            onToggleFourColor();
          }}
          className={`flex-1 h-9 rounded-lg border px-3 text-xs font-semibold transition cursor-pointer ${
            fourColor
              ? 'border-[#f5c430]/55 bg-[#f5c430]/18 text-[#f5c430]'
              : 'border-white/[0.08] bg-[#252a36] text-zinc-400 hover:text-zinc-200'
          }`}
        >
          4-Color Deck
        </button>

        <button
          type="button"
          onClick={() => {
            haptics.tap();
            onToggleSound();
          }}
          className={`flex-1 h-9 inline-flex items-center justify-center gap-1.5 rounded-lg border px-3 text-xs font-semibold transition cursor-pointer ${
            soundEnabled
              ? 'border-white/[0.14] bg-[#252a36] text-white'
              : 'border-white/[0.08] bg-[#1c2029] text-zinc-500 hover:text-zinc-300'
          }`}
        >
          {soundEnabled ? (
            <Volume2 className="h-4 w-4" />
          ) : (
            <VolumeX className="h-4 w-4" />
          )}
          <span>{soundEnabled ? 'Sound On' : 'Muted'}</span>
        </button>
      </div>
    </>
  );

  return (
    <header className="w-full shrink-0 bg-[#13161c] pt-[calc(0.25rem+env(safe-area-inset-top))] pb-0.5 safe-px z-30 lg:border-b lg:border-white/[0.06]">
      {/* MOBILE HEADER (<lg): Matches Reference Screenshot */}
      <div className="lg:hidden flex h-12 w-full items-center justify-between gap-2">
        {/* Left: Mode Grid Button on Play, < Back Button on secondary screens */}
        {screen === 'play' ? (
          <button
            type="button"
            onClick={() => {
              haptics.tap();
              setModeMenuOpen(true);
            }}
            aria-label="Open Modes Menu"
            className="h-9 w-9 shrink-0 rounded-full bg-[#1f242e] border border-white/[0.07] inline-flex items-center justify-center text-zinc-200 active:scale-95 transition cursor-pointer"
          >
            <LayoutGrid className="h-4 w-4" />
          </button>
        ) : (
          <button
            type="button"
            onClick={() => {
              haptics.tap();
              onScreenChange('play');
            }}
            aria-label="Back to Play"
            className="h-9 w-9 shrink-0 rounded-full bg-[#1f242e] border border-white/[0.07] inline-flex items-center justify-center text-zinc-200 active:scale-95 transition cursor-pointer"
          >
            <ChevronLeft className="h-5 w-5" />
          </button>
        )}

        {/* Center Two-Line Header Button */}
        <button
          type="button"
          onClick={() => {
            haptics.tap();
            if (screen === 'play') {
              setSettingsOpen(true);
            } else {
              setModeMenuOpen(true);
            }
          }}
          className="min-w-0 flex flex-col items-center justify-center leading-tight px-2 py-0.5 cursor-pointer"
        >
          {screen === 'play' ? (
            <>
              <div className="flex items-center gap-1.5 text-sm font-bold text-white">
                <span className="text-[#38bdf8] text-xs" aria-hidden="true">
                  ▲
                </span>
                <span>{flMode === 'progressive' ? 'Progressive' : 'Standard'}</span>
                <ChevronDown className="h-3.5 w-3.5 text-zinc-400" />
              </div>
              <div className="text-xs text-zinc-400 tabular-nums">
                Hand {Math.max(1, handNumber)} · {numPlayers}-Max
              </div>
            </>
          ) : (
            <>
              <div className="flex items-center gap-1 text-sm font-bold text-white">
                <span>{screenTitle}</span>
                <ChevronDown className="h-3.5 w-3.5 text-zinc-400" />
              </div>
              <div className="text-xs text-zinc-400 tabular-nums">
                {numPlayers}-Max · {flMode === 'progressive' ? 'Progressive' : 'Standard'}
              </div>
            </>
          )}
        </button>

        {/* Right Circular Dark Buttons */}
        <div className="flex items-center gap-2 shrink-0">
          {screen === 'play' && (
            <button
              type="button"
              onClick={() => {
                haptics.tap();
                onToggleCoach();
              }}
              aria-label="Toggle AI Coach"
              className={`h-9 w-9 rounded-full border inline-flex items-center justify-center active:scale-95 transition cursor-pointer ${
                coachOpen
                  ? 'border-[#f5c430]/70 bg-[#f5c430]/18 text-[#f5c430]'
                  : 'border-white/[0.07] bg-[#1f242e] text-zinc-200'
              }`}
            >
              <Sparkles className="h-4 w-4" />
            </button>
          )}

          <button
            type="button"
            onClick={() => {
              haptics.tap();
              setSettingsOpen(true);
            }}
            aria-label="Table Settings and Actions"
            className="h-9 w-9 rounded-full bg-[#1f242e] border border-white/[0.07] inline-flex items-center justify-center text-zinc-200 active:scale-95 transition cursor-pointer"
          >
            <MoreHorizontal className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* DESKTOP HEADER (lg+) */}
      <div className="hidden lg:flex mx-auto h-12 w-full max-w-7xl items-center justify-between gap-2">
        <div className="flex items-center gap-3 min-w-0">
          <div className="flex items-center gap-1.5 shrink-0">
            <span className="text-sm text-[#38bdf8]" aria-hidden="true">
              ▲
            </span>
            <span className="text-sm font-bold tracking-tight text-white">
              AlphaOFC
            </span>
          </div>

          <nav className="flex items-center rounded-lg border border-white/[0.07] bg-[#1c2029] p-0.5 text-xs shrink-0">
            {(
              [
                ['play', 'Play'],
                ['solver', 'Solver'],
                ['trainer', 'Trainer'],
                ['arena', 'Arena'],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => {
                  haptics.tap();
                  onScreenChange(id);
                }}
                className={`rounded-md px-3 py-1 font-semibold transition cursor-pointer ${
                  screen === id
                    ? 'bg-white/[0.12] text-white'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                {label}
              </button>
            ))}
          </nav>

          {screen === 'play' && (
            <div className="flex items-center gap-2 xl:gap-3 border-l border-white/[0.08] pl-2.5 xl:pl-3 text-xs tabular-nums whitespace-nowrap min-w-0 overflow-hidden">
              <span className="text-zinc-400">Hand {Math.max(1, handNumber)}</span>
              {scores.map((sc, idx) => (
                <div key={idx} className="flex items-center gap-1.5 shrink-0">
                  <span className="text-zinc-400">
                    {idx === 0 ? 'You' : numPlayers === 2 ? 'Bot' : `B${idx}`}
                  </span>
                  {button === idx && (
                    <span className="inline-flex h-4 w-4 items-center justify-center rounded-full bg-white text-[11px] font-black text-[#13161c]">
                      D
                    </span>
                  )}
                  {inFLFlags[idx] && (
                    <span className="text-xs font-bold text-[#f5c430]">FL</span>
                  )}
                  <span className={`font-bold ${scoreTone(sc)}`}>{fmt(sc)}</span>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {screen === 'play' && (
            <button
              type="button"
              onClick={() => {
                haptics.tap();
                onToggleCoach();
              }}
              className={`h-9 inline-flex items-center gap-1.5 rounded-lg border px-3 text-xs font-semibold transition cursor-pointer ${
                coachOpen
                  ? 'border-[#f5c430]/55 bg-[#f5c430]/18 text-[#f5c430]'
                  : 'border-white/[0.08] bg-[#1c2029] text-zinc-200 hover:text-white hover:bg-[#252a36]'
              }`}
            >
              <Sparkles className="h-3.5 w-3.5" />
              Coach
            </button>
          )}

          <div className="relative" ref={settingsRef}>
            <button
              type="button"
              onClick={() => {
                haptics.tap();
                setSettingsOpen((v) => !v);
              }}
              aria-expanded={settingsOpen}
              aria-label="Table Settings"
              className={`h-9 inline-flex items-center gap-1.5 rounded-lg border px-3 text-xs font-semibold transition cursor-pointer ${
                settingsOpen
                  ? 'border-[#f5c430]/55 bg-[#f5c430]/18 text-[#f5c430]'
                  : 'border-white/[0.08] bg-[#1c2029] text-zinc-200 hover:text-white hover:bg-[#252a36]'
              }`}
            >
              <SlidersHorizontal className="h-4 w-4" />
              <span className="tabular-nums">
                {numPlayers}P · {DIFF_LABELS[difficulty]}
              </span>
            </button>

            {settingsOpen && (
              <div className="hidden lg:block absolute right-0 top-full mt-2 z-50 w-80 max-h-[calc(100dvh-4.5rem)] overflow-y-auto overscroll-contain rounded-2xl border border-white/[0.1] bg-[#1c2029] p-4 shadow-2xl space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-white">
                    Table Settings
                  </span>
                  <button
                    type="button"
                    onClick={() => setSettingsOpen(false)}
                    className="rounded-md p-1 text-zinc-400 hover:bg-white/[0.08] hover:text-white cursor-pointer"
                    aria-label="Close Settings"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>
                {settingsBody}
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={() => {
              haptics.tap();
              onOpenRules();
            }}
            className="h-9 w-9 inline-flex items-center justify-center rounded-lg border border-white/[0.08] bg-[#1c2029] text-zinc-300 hover:text-white hover:bg-[#252a36] transition cursor-pointer"
            title="Rules & Royalties"
            aria-label="Rules & Royalties"
          >
            <BookOpen className="h-4 w-4" />
          </button>

          {screen === 'play' && (
            <button
              type="button"
              onClick={() => {
                haptics.tap();
                onNewMatch();
              }}
              className="h-9 inline-flex items-center gap-1.5 rounded-lg border border-white/[0.08] bg-[#1c2029] px-3 text-xs font-semibold text-zinc-200 hover:text-white hover:bg-[#252a36] transition cursor-pointer"
              title="New Match"
              aria-label="New Match"
            >
              <RotateCcw className="h-4 w-4" />
              <span className="hidden xl:inline">New</span>
            </button>
          )}
        </div>
      </div>

      {/* MOBILE TABLE SETTINGS BOTTOM SHEET */}
      {settingsOpen && (
        <div
          className="lg:hidden fixed inset-0 z-50 flex flex-col justify-end bg-black/65 backdrop-blur-xs"
          onClick={() => setSettingsOpen(false)}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-h-[88dvh] overflow-y-auto overscroll-contain rounded-t-2xl border-t border-white/[0.12] bg-[#1c2029] safe-px pt-3.5 pb-[calc(1.5rem+env(safe-area-inset-bottom))] shadow-2xl space-y-3.5 animate-sheet-up"
          >
            <div className="mx-auto h-1 w-10 rounded-full bg-white/20" />
            <div className="flex items-center justify-between">
              <span className="text-sm font-bold text-white">Table Settings</span>
              <button
                type="button"
                onClick={() => setSettingsOpen(false)}
                className="rounded-lg p-1.5 text-zinc-400 hover:bg-white/[0.08] hover:text-white cursor-pointer"
                aria-label="Close Settings"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            {settingsBody}
            <div className="grid grid-cols-2 gap-2 pt-2 border-t border-white/[0.08]">
              <button
                type="button"
                onClick={() => {
                  haptics.tap();
                  setSettingsOpen(false);
                  onOpenRules();
                }}
                className="h-10 inline-flex items-center justify-center gap-1.5 rounded-xl border border-white/[0.1] bg-[#252a36] text-xs font-semibold text-zinc-100 cursor-pointer"
              >
                <BookOpen className="h-4 w-4" />
                Rules &amp; Royalties
              </button>
              <button
                type="button"
                onClick={() => {
                  haptics.tap();
                  setSettingsOpen(false);
                  onNewMatch();
                }}
                className="h-10 inline-flex items-center justify-center gap-1.5 rounded-xl border border-white/[0.1] bg-[#252a36] text-xs font-semibold text-zinc-100 cursor-pointer"
              >
                <RotateCcw className="h-4 w-4" />
                New Match
              </button>
            </div>
          </div>
        </div>
      )}

      {/* MOBILE MODE SWITCHER BOTTOM SHEET */}
      {modeMenuOpen && (
        <div
          className="lg:hidden fixed inset-0 z-50 flex flex-col justify-end bg-black/65 backdrop-blur-xs"
          onClick={() => setModeMenuOpen(false)}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-h-[88dvh] overflow-y-auto overscroll-contain rounded-t-2xl border-t border-white/[0.12] bg-[#1c2029] safe-px pt-3.5 pb-[calc(1.5rem+env(safe-area-inset-bottom))] shadow-2xl space-y-3.5 animate-sheet-up"
          >
            <div className="mx-auto h-1 w-10 rounded-full bg-white/20" />
            <div className="flex items-center justify-between">
              <span className="text-sm font-bold text-white">Switch Mode</span>
              <button
                type="button"
                onClick={() => setModeMenuOpen(false)}
                className="rounded-lg p-1.5 text-zinc-400 hover:bg-white/[0.08] hover:text-white cursor-pointer"
                aria-label="Close Modes"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="grid grid-cols-1 min-[360px]:grid-cols-2 gap-2">
              {MODES.map(({ id, label, desc, Icon }) => {
                const active = screen === id;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => {
                      haptics.tap();
                      setModeMenuOpen(false);
                      onScreenChange(id);
                    }}
                    className={`rounded-xl border p-3 text-left transition cursor-pointer space-y-1 ${
                      active
                        ? 'border-[#f5c430]/70 bg-[#f5c430]/15'
                        : 'border-white/[0.08] bg-[#252a36] hover:bg-[#2c3240]'
                    }`}
                  >
                    <div className="flex items-center gap-2">
                      <Icon
                        className={`h-4 w-4 ${active ? 'text-[#f5c430]' : 'text-zinc-300'}`}
                      />
                      <span
                        className={`text-xs font-bold ${
                          active ? 'text-[#f5c430]' : 'text-white'
                        }`}
                      >
                        {label}
                      </span>
                    </div>
                    <div className="text-xs text-zinc-400 leading-snug">{desc}</div>
                  </button>
                );
              })}
            </div>
            <div className="grid grid-cols-2 gap-2 pt-2 border-t border-white/[0.08]">
              <button
                type="button"
                onClick={() => {
                  haptics.tap();
                  setModeMenuOpen(false);
                  onOpenRules();
                }}
                className="h-10 inline-flex items-center justify-center gap-1.5 rounded-xl border border-white/[0.1] bg-[#252a36] text-xs font-semibold text-zinc-100 cursor-pointer"
              >
                <BookOpen className="h-4 w-4" />
                Rules &amp; Royalties
              </button>
              <button
                type="button"
                onClick={() => {
                  haptics.tap();
                  setModeMenuOpen(false);
                  onNewMatch();
                }}
                className="h-10 inline-flex items-center justify-center gap-1.5 rounded-xl border border-white/[0.1] bg-[#252a36] text-xs font-semibold text-zinc-100 cursor-pointer"
              >
                <RotateCcw className="h-4 w-4" />
                New Match
              </button>
            </div>
          </div>
        </div>
      )}
    </header>
  );
};
