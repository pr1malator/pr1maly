/**
 * How a match ended, and how each ending is shown.
 *
 * A draw is neither a win nor a loss. Each page used to ask only "was it a
 * win?" and showed everything else as a defeat.
 */

/** "win", "loss" or "draw"; anything else is a match whose result is unknown. */
export const matchResult = (m) => (m.match_result || '').toLowerCase();

const STYLES = {
  win: { label: 'VICTORY', text: 'text-good', border: 'border-good' },
  loss: { label: 'DEFEAT', text: 'text-error', border: 'border-error' },
  draw: { label: 'DRAW', text: 'text-on-surface-variant', border: 'border-outline-variant' },
};

export const resultStyle = (m) => STYLES[matchResult(m)] || { ...STYLES.draw, label: 'UNKNOWN' };

/** "16W / 17L", with "/ 8D" only when there are draws. */
export function resultCounts(matches) {
  const count = (result) => matches.filter((m) => matchResult(m) === result).length;
  const wins = count('win');
  const draws = count('draw');
  return { wins, text: `${wins}W / ${count('loss')}L` + (draws ? ` / ${draws}D` : '') };
}
