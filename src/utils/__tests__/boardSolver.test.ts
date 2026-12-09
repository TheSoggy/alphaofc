import { describe, expect, it } from 'vitest';
import { parseCards } from '../../engine/cards';
import {
  applyRowCard,
  createEmptySolverState,
  createRandomSolverSpot,
  formatQuickBoardText,
  parseQuickBoardText,
  validateAndBuildSolverObservation,
} from '../boardSolver';

describe('boardSolver helper (2P & 3P layout solver)', () => {
  it('infers street and last-to-act accurately for 2P and 3P normal boards', () => {
    const s2 = parseQuickBoardText(
      'T:Qs M:JcJd B:AsKs D:Qh7s3s X:2h BTN:1 | O1 T:Ac M:9h9d B:Ts9s',
      createEmptySolverState(2, 'progressive'),
    );
    const v2 = validateAndBuildSolverObservation(s2);
    expect(v2.ok).toBe(true);
    if (!v2.ok) return;
    expect(v2.street).toBe(2);
    expect(v2.obs.numPlayers).toBe(2);
    expect(v2.obs.isLastToActOnStreet).toBe(false);
    expect(v2.obs.myBoard.top).toEqual(parseCards('Qs'));
    expect(v2.obs.opponents[0].street).toBe(1);

    const s3 = parseQuickBoardText(
      'T:QsKc M:JcJd2c B:AsKs D:7s3s4h X:2h8d BTN:0 | O1 T:AcKh M:9h9d4c B:Ts9s | O2 T:Qd M:Qh5d5c B:8s8c7c',
      createEmptySolverState(3, 'progressive'),
    );
    const v3 = validateAndBuildSolverObservation(s3);
    expect(v3.ok).toBe(true);
    if (!v3.ok) return;
    expect(v3.street).toBe(3);
    expect(v3.obs.numPlayers).toBe(3);
    expect(v3.obs.opponents.length).toBe(2);
    expect(v3.obs.opponents[0].street).toBe(2);
    expect(v3.obs.opponents[1].street).toBe(2);
    expect(v3.obs.isLastToActOnStreet).toBe(false);
  });

  it('rejects duplicate cards and invalid Hero card counts', () => {
    const dupState = parseQuickBoardText(
      'T:Qs M:JcJd B:AsKs D:Qs7s3s | O1 T:Ac M:9h9d B:Ts9s',
      createEmptySolverState(2, 'progressive'),
    );
    const vDup = validateAndBuildSolverObservation(dupState);
    expect(vDup.ok).toBe(false);
    if (!vDup.ok) {
      expect(vDup.error).toContain('Duplicate');
    }

    let partial = createEmptySolverState(2, 'progressive');
    partial.heroBoard = applyRowCard(partial.heroBoard, 2, parseCards('As')[0]);
    partial.dealtCards = parseCards('Ks Qs Js Ts 9s');
    const vBadCnt = validateAndBuildSolverObservation(partial);
    expect(vBadCnt.ok).toBe(false);
    if (!vBadCnt.ok) {
      expect(vBadCnt.error).toContain('0, 5, 7, 9, or 11');
    }
  });

  it('supports Fantasyland hero & opponent setups and round-trips quick notation', () => {
    const flState = parseQuickBoardText(
      'FL:14 D:AsKsQsJsTs9s8s7s6s5s4s3s2sAc | O1 T:Ah M:KdKh B:QcQd',
      createEmptySolverState(2, 'progressive'),
    );
    const vFl = validateAndBuildSolverObservation(flState);
    expect(vFl.ok).toBe(true);
    if (!vFl.ok) return;
    expect(vFl.obs.myInFL).toBe(true);
    expect(vFl.obs.dealtCards.length).toBe(14);

    const spot3 = createRandomSolverSpot(3, 'progressive', 123456);
    const txt = formatQuickBoardText(spot3);
    const reparsed = parseQuickBoardText(txt, createEmptySolverState(3, 'progressive'));
    const vReparsed = validateAndBuildSolverObservation(reparsed);
    expect(vReparsed.ok).toBe(true);
  });
});
