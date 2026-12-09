import { cardToDisplay, cardToString } from './cards';
import type { Board, HandRecord } from './types';

function formatBoardText(b: Board): string {
  return `T:[${b.top.map(cardToString).join(' ')}] M:[${b.mid.map(cardToString).join(' ')}] B:[${b.bot.map(cardToString).join(' ')}]`;
}

export function exportHandToText(record: HandRecord): string {
  const lines: string[] = [];
  lines.push(
    `AlphaOFC Hand #${record.handNumber} | ${record.numPlayers}-Max ${record.gameMode.toUpperCase()} (${record.flMode} FL) | Btn: Seat ${record.button}`,
  );
  for (let i = 0; i < record.evals.length; i++) {
    const ev = record.evals[i];
    const snapBoard = record.snapshots
      .filter((s) => s.player === i)
      .reduce<Board>(
        (acc, s) => {
          if (s.flMove) {
            return {
              top: s.flMove.top.slice(),
              mid: s.flMove.mid.slice(),
              bot: s.flMove.bot.slice(),
            };
          }
          if (s.move) {
            for (const pl of s.move.placements) {
              if (pl.row === 0) acc.top.push(pl.card);
              else if (pl.row === 1) acc.mid.push(pl.card);
              else acc.bot.push(pl.card);
            }
          }
          return acc;
        },
        { top: [], mid: [], bot: [] },
      );
    const label = i === 0 ? 'You' : `Bot ${i}`;
    const score = record.scores[i] ?? 0;
    const scoreStr = score > 0 ? `+${score}` : `${score}`;
    const flStr = record.wasInFL[i] ? ' [FL]' : '';
    const status = ev.fouled ? 'FOUL' : `+${ev.totalRoyalty} roy`;
    lines.push(
      `  ${label}${flStr} (${scoreStr} pts, ${status}): ${formatBoardText(snapBoard)}`,
    );
  }
  return lines.join('\n');
}

export function exportHandToJson(record: HandRecord): string {
  return JSON.stringify(record, null, 2);
}

export function importHandFromJson(jsonStr: string): HandRecord {
  const parsed = JSON.parse(jsonStr) as HandRecord;
  if (
    typeof parsed !== 'object' ||
    parsed === null ||
    typeof parsed.handNumber !== 'number' ||
    !Array.isArray(parsed.evals) ||
    !Array.isArray(parsed.scores) ||
    !Array.isArray(parsed.snapshots)
  ) {
    throw new Error('Invalid AlphaOFC hand JSON');
  }
  return parsed;
}

export function formatPlacementsShort(
  placements: ReadonlyArray<{ card: number; row: number }>,
  discard: number | null,
): string {
  const rows: [number[], number[], number[]] = [[], [], []];
  for (const pl of placements) {
    rows[pl.row].push(pl.card);
  }
  const parts: string[] = [];
  if (rows[0].length > 0) parts.push(`T:${rows[0].map(cardToDisplay).join('')}`);
  if (rows[1].length > 0) parts.push(`M:${rows[1].map(cardToDisplay).join('')}`);
  if (rows[2].length > 0) parts.push(`B:${rows[2].map(cardToDisplay).join('')}`);
  if (discard !== null) parts.push(`X:${cardToDisplay(discard)}`);
  return parts.join(' ');
}
