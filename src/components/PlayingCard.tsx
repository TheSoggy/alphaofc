import React from 'react';
import { X } from 'lucide-react';
import type { Card } from '../engine/cards';
import { isJoker, JOKER_BLACK, RANK_CHARS, rankIdx, suitOf } from '../engine/cards';

export type PlayingCardSize =
  | 'opp'
  | 'opp-single'
  | 'sm'
  | 'hero'
  | 'tray'
  | 'tray-s1';

interface PlayingCardProps {
  card?: Card;
  faceDown?: boolean;
  flBack?: boolean;
  fourColor?: boolean;
  size?: PlayingCardSize;
  selected?: boolean;
  isDraft?: boolean;
  isLocked?: boolean;
  lockedShake?: boolean;
  noAnimate?: boolean;
  isAutoMuck?: boolean;
  isBeingDragged?: boolean;
  isGhost?: boolean;
  draggable?: boolean;
  dropCardId?: Card;
  onClick?: (e: React.MouseEvent<HTMLButtonElement>) => void;
  onPointerDown?: (e: React.PointerEvent<HTMLButtonElement>) => void;
  title?: string;
}

const SIZE_CLASSES: Record<PlayingCardSize, string> = {
  opp: 'card-opp',
  'opp-single': 'card-opp-single',
  sm: 'card-size-sm',
  hero: 'card-hero',
  tray: 'card-tray',
  'tray-s1': 'card-tray-s1',
};

const RANK_TEXT_CLASSES: Record<PlayingCardSize, string> = {
  opp: 'text-[11px] min-[390px]:text-[12px] sm:text-[14px] lg:text-[15px]',
  'opp-single': 'text-[14px] sm:text-[16px] lg:text-[18px]',
  sm: 'text-[14px] min-[380px]:text-[16px] sm:text-lg',
  hero: 'text-[17px] min-[360px]:text-[20px] min-[390px]:text-[23px] sm:text-[26px] lg:text-[28px]',
  tray: 'text-[18px] min-[360px]:text-[21px] min-[390px]:text-[24px] sm:text-[27px]',
  'tray-s1': 'text-[16px] min-[360px]:text-[18px] min-[390px]:text-[20px] sm:text-[24px]',
};

const PIP_SIZE_CLASSES: Record<PlayingCardSize, string> = {
  opp: 'w-[48%] h-[48%]',
  'opp-single': 'w-[48%] h-[48%]',
  sm: 'w-[48%] h-[48%]',
  hero: 'w-[46%] h-[46%]',
  tray: 'w-[46%] h-[46%]',
  'tray-s1': 'w-[46%] h-[46%]',
};

function getSuitColorClass(suit: number, fourColor: boolean): string {
  if (fourColor) {
    switch (suit) {
      case 0:
        return 'text-[#16a34a]';
      case 1:
        return 'text-[#2563eb]';
      case 2:
        return 'text-[#dc2626]';
      case 3:
      default:
        return 'text-[#18181b]';
    }
  }
  return suit === 1 || suit === 2 ? 'text-[#dc2626]' : 'text-[#18181b]';
}

const SuitPip: React.FC<{ suit: number; className: string }> = ({ suit, className }) => {
  switch (suit) {
    case 0: // Club
      return (
        <svg viewBox="0 0 24 24" fill="currentColor" className={className} aria-hidden="true">
          <circle cx="12" cy="7.3" r="4.1" />
          <circle cx="7.6" cy="13.6" r="4.1" />
          <circle cx="16.4" cy="13.6" r="4.1" />
          <rect x="10.2" y="9.5" width="3.6" height="5" />
          <path d="M11 14C10.8 17.8 9.9 20.1 8.6 21.8H15.4C14.1 20.1 13.2 17.8 13 14Z" />
        </svg>
      );
    case 1: // Diamond
      return (
        <svg viewBox="0 0 24 24" fill="currentColor" className={className} aria-hidden="true">
          <path d="M12 2.5L19.2 12L12 21.5L4.8 12Z" />
        </svg>
      );
    case 2: // Heart
      return (
        <svg viewBox="0 0 24 24" fill="currentColor" className={className} aria-hidden="true">
          <path d="M12 21.2C12 21.2 4 15.6 4 9.6C4 6.6 6.3 4.3 9 4.3C10.6 4.3 11.5 5.1 12 6.2C12.5 5.1 13.4 4.3 15 4.3C17.7 4.3 20 6.6 20 9.6C20 15.6 12 21.2 12 21.2Z" />
        </svg>
      );
    case 3: // Spade
    default:
      return (
        <svg viewBox="0 0 24 24" fill="currentColor" className={className} aria-hidden="true">
          <path d="M12 2C8.5 6.8 4 10.5 4 14.5C4 17 6 19 8.4 19C9.8 19 11 18.3 11.7 17.2C11.4 19.3 10.4 20.8 9 22H15C13.6 20.8 12.6 19.3 12.3 17.2C13 18.3 14.2 19 15.6 19C18 19 20 17 20 14.5C20 10.5 15.5 6.8 12 2Z" />
        </svg>
      );
  }
};

export const PlayingCard: React.FC<PlayingCardProps> = ({
  card,
  faceDown = false,
  flBack = false,
  fourColor = true,
  size = 'hero',
  selected = false,
  isDraft = false,
  isLocked = false,
  lockedShake = false,
  noAnimate = false,
  isAutoMuck = false,
  isBeingDragged = false,
  isGhost = false,
  draggable = false,
  dropCardId,
  onClick,
  onPointerDown,
  title,
}) => {
  const sizeCls = SIZE_CLASSES[size];

  if (faceDown || card === undefined) {
    return (
      <div
        className={`${sizeCls} relative select-none overflow-hidden border ${
          flBack
            ? 'border-[#f5c430]/55 bg-[#222834]'
            : 'border-white/15 bg-[#222834]'
        } shadow-sm flex items-center justify-center`}
        title={title}
      >
        <div
          className={`w-[78%] h-[80%] rounded border ${
            flBack ? 'border-[#f5c430]/35' : 'border-white/10'
          } flex items-center justify-center`}
          style={{
            backgroundImage: flBack
              ? 'radial-gradient(circle at center, rgba(245,196,48,0.18) 1px, transparent 1px)'
              : 'radial-gradient(circle at center, rgba(255,255,255,0.08) 1px, transparent 1px)',
            backgroundSize: '6px 6px',
          }}
        >
          {flBack && (
            <span className="text-xs font-extrabold tracking-widest text-[#f5c430]">
              FL
            </span>
          )}
        </div>
      </div>
    );
  }

  if (isJoker(card)) {
    const jokerColor = card === JOKER_BLACK ? 'text-[#18181b]' : 'text-[#dc2626]';
    const jokerState = isGhost
      ? 'bg-white shadow-2xl ring-2 ring-[#f5c430] scale-[1.04] border border-black/10'
      : selected
        ? 'bg-white card-shadow-lifted -translate-y-1.5 border-2 border-[#f5c430]'
        : isAutoMuck
          ? 'bg-white card-shadow border-2 border-rose-500'
          : isDraft
            ? 'bg-white card-shadow border-2 border-dashed border-[#f5c430]'
            : 'bg-white card-shadow border border-black/15';
    return (
      <button type="button" draggable={false} data-playing-card="true"
        data-drop-card={dropCardId !== undefined ? String(dropCardId) : undefined}
        onClick={onClick} onPointerDown={onPointerDown} title={title ?? 'Wild Joker'}
        className={`${sizeCls} ${jokerState} ${jokerColor} relative block p-0 select-none overflow-visible transition-transform duration-150 ease-out ${isGhost ? 'pointer-events-none' : ''} ${draggable || isLocked ? 'touch-none' : ''} ${draggable ? 'cursor-grab active:cursor-grabbing' : 'cursor-default'}`}>
        <span className={`pointer-events-none absolute top-[5%] left-[8%] font-black leading-none tabular-nums ${RANK_TEXT_CLASSES[size]}`}>J</span>
        <span className={`pointer-events-none absolute bottom-[6%] right-[8%] ${PIP_SIZE_CLASSES[size]} flex items-center justify-center font-black leading-none ${size === 'opp' || size === 'opp-single' ? 'text-[12px]' : 'text-2xl'}`}>★</span>
        {isAutoMuck && <span className="pointer-events-none absolute -top-1.5 -right-1.5 h-5 w-5 rounded-full bg-rose-500 text-white flex items-center justify-center shadow"><X className="h-3 w-3 stroke-[3]" /></span>}
      </button>
    );
  }

  const rChar = RANK_CHARS[rankIdx(card)];
  const rDisplay = rChar === 'T' ? '10' : rChar;
  const suit = suitOf(card);
  const colorCls = getSuitColorClass(suit, fourColor);

  const stateCls = isGhost
    ? 'bg-white shadow-2xl ring-2 ring-[#f5c430] scale-[1.04] border border-black/10'
    : selected
      ? 'bg-white card-shadow-lifted -translate-y-1.5 border-2 border-[#f5c430]'
      : isAutoMuck
        ? 'bg-white card-shadow border-2 border-rose-500'
        : isDraft
          ? 'bg-white card-shadow border-2 border-dashed border-[#f5c430]'
          : 'bg-white card-shadow border border-black/15';

  const cursorCls = draggable
    ? 'cursor-grab active:cursor-grabbing'
    : onClick && !isLocked && !isAutoMuck
      ? 'cursor-pointer'
      : 'cursor-default';

  const skipDealAnim = noAnimate || isGhost || isDraft || isLocked;

  return (
    <button
      type="button"
      draggable={false}
      data-playing-card="true"
      data-drop-card={dropCardId !== undefined ? String(dropCardId) : undefined}
      onDragStart={(e) => e.preventDefault()}
      onClick={onClick}
      onPointerDown={onPointerDown}
      title={title}
      className={`${sizeCls} ${stateCls} ${colorCls} relative block p-0 select-none overflow-visible transition-transform duration-150 ease-out ${
        skipDealAnim ? '' : 'animate-deal-in'
      } ${lockedShake ? 'animate-locked-shake' : ''} ${
        isGhost ? 'pointer-events-none' : ''
      } ${draggable || isLocked ? 'touch-none' : ''} ${cursorCls} ${
        isBeingDragged ? 'opacity-25 scale-95' : ''
      }`}
    >
      <span
        className={`pointer-events-none absolute top-[5%] left-[8%] font-black leading-none tabular-nums ${
          RANK_TEXT_CLASSES[size]
        } ${rDisplay === '10' ? 'tracking-[-0.09em]' : 'tracking-tight'}`}
      >
        {rDisplay}
      </span>

      <SuitPip
        suit={suit}
        className={`pointer-events-none absolute bottom-[6%] right-[8%] ${PIP_SIZE_CLASSES[size]}`}
      />

      {isAutoMuck && (
        <span
          className="pointer-events-none absolute -top-1.5 -right-1.5 h-5 w-5 rounded-full bg-rose-500 text-white flex items-center justify-center shadow"
          aria-label="Will be mucked"
        >
          <X className="h-3 w-3 stroke-[3]" />
        </span>
      )}
    </button>
  );
};
