/* Backups panel — shared by every page that hosts the settings modal.
 *
 * Same shape as updates.js: this file owns the markup and the behaviour, and a
 * page opts in with a tab button, an empty <div id="settings-backups-panel">,
 * and 'backups' in its tab list.
 */

import { actionArgs, registerActions } from './actions.js';
import { API } from './api.js';
import { esc } from './escape.js';

const BACKUPS_PANEL_HTML = `
  <h3 class="font-headline text-[11px] font-bold uppercase tracking-widest text-on-surface-variant mb-1 flex items-center gap-2">
    <span class="material-symbols-outlined text-sm">backup</span> Backups
  </h3>
  <p class="text-[10px] text-on-surface-variant leading-relaxed mb-3">
    A copy of your matches, AI chats, notes, accounts and settings. Demo files are not included.
    One is also made automatically the first time a new version starts, before it touches your data.
  </p>

  <div id="backup-problem" class="hidden rounded-xl bg-error/5 border border-error/20 p-3 mb-3 text-[11px] text-error leading-relaxed"></div>

  <button id="backup-create-btn" data-action="createBackup"
          class="px-3 py-1.5 rounded-lg bg-primary/20 text-primary text-[10px] font-bold uppercase tracking-widest hover:bg-primary/30 transition-colors disabled:opacity-40">
    Back up now
  </button>
  <div id="backup-status" class="text-[11px] mt-2 min-h-[1rem]" role="status"></div>

  <div id="backup-list" class="space-y-2 mt-3"></div>

  <p class="text-[10px] text-on-surface-variant/70 leading-relaxed mt-4">
    Kept in <code id="backup-folder" class="font-mono"></code> where pr1maly is installed, on the same disk as your data.
    Copy one to another drive now and then to survive that disk failing.
    They contain your Steam sign-ins and API keys, so do not share them.
  </p>
`;

const REASONS = {
  manual: 'Made by you',
  update: 'Before an update',
  restore: 'Before a restore',
};

function _panel() {
  const panel = document.getElementById('settings-backups-panel');
  if (!panel) return null;
  if (!panel.dataset.built) {
    panel.innerHTML = BACKUPS_PANEL_HTML;
    panel.dataset.built = '1';
  }
  return panel;
}

function _say(text, tone) {
  const status = document.getElementById('backup-status');
  status.textContent = text;
  status.className = 'text-[11px] mt-2 min-h-[1rem] '
    + ({ error: 'text-error', ok: 'text-secondary' }[tone] || 'text-on-surface-variant');
}

function _size(bytes) {
  const mb = bytes / 1024 / 1024;
  return mb >= 1024 ? (mb / 1024).toFixed(1) + ' GB' : mb >= 1 ? Math.round(mb) + ' MB' : '< 1 MB';
}

function _when(backup) {
  return backup.created_at ? new Date(backup.created_at).toLocaleString() : backup.name;
}

function _matches(count) {
  return count + (count === 1 ? ' match' : ' matches');
}

function _row(backup) {
  const what = backup.usable
    ? _matches(backup.matches) + ' &middot; ' + esc(REASONS[backup.reason] || backup.reason)
      + ' &middot; v' + esc(backup.app_version || '?')
    : '<span class="text-error">This file is damaged and cannot be restored</span>';
  const args = actionArgs(backup.name, _when(backup), backup.matches);
  return `
    <div class="flex items-center justify-between gap-3 rounded-xl bg-surface-container-highest/60 p-3">
      <div class="min-w-0">
        <div class="text-xs text-on-surface">${esc(_when(backup))}</div>
        <div class="text-[10px] text-on-surface-variant mt-0.5">${what} &middot; ${_size(backup.size_bytes)}</div>
      </div>
      <div class="flex gap-1 shrink-0">
        ${backup.usable ? `<button data-action="restoreBackup" data-args="${args}" data-backup-control
          class="px-2 py-1 rounded-lg text-[10px] font-bold uppercase tracking-widest text-primary hover:bg-primary/20 transition-colors disabled:opacity-40">Restore</button>` : ''}
        <button data-action="deleteBackup" data-args="${args}" data-backup-control
          class="px-2 py-1 rounded-lg text-[10px] font-bold uppercase tracking-widest text-on-surface-variant hover:text-error transition-colors disabled:opacity-40">Delete</button>
      </div>
    </div>`;
}

export async function loadBackups() {
  if (!_panel()) return;
  try {
    const res = await fetch(API + '/backups');
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Could not read the backups');
    document.getElementById('backup-folder').textContent = data.folder;
    document.getElementById('backup-list').innerHTML = data.backups.length
      ? data.backups.map(_row).join('')
      : '<p class="text-[11px] text-on-surface-variant">No backups yet.</p>';
    const problem = document.getElementById('backup-problem');
    problem.classList.toggle('hidden', !data.update_problem);
    problem.textContent = data.update_problem
      ? 'This version started without a backup being made first. ' + data.update_problem
        + ' It will be tried again the next time the app starts.'
      : '';
  } catch (err) {
    _say(err.message, 'error');
  }
}

/* One at a time: every button is off while a request is out, because two
   restores overlapping would leave the second backing up the first. */
async function _request(path, method, busy, done) {
  const controls = document.querySelectorAll('#backup-create-btn, [data-backup-control]');
  controls.forEach((button) => { button.disabled = true; });
  _say(busy);
  try {
    const res = await fetch(API + path, { method });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'That did not work');
    await loadBackups();
    _say(done(data), 'ok');
    return data;
  } catch (err) {
    _say(err.message, 'error');
    return null;
  } finally {
    document.querySelectorAll('#backup-create-btn, [data-backup-control]')
      .forEach((button) => { button.disabled = false; });
  }
}

function createBackup() {
  return _request('/backups', 'POST', 'Backing up...',
    (made) => 'Backed up ' + _matches(made.matches) + '.');
}

async function restoreBackup(name, when, matches) {
  const ok = confirm('Go back to the backup made ' + when + ' (' + _matches(matches) + ')?\n\n'
    + 'Your matches, accounts and settings are replaced by the ones in it. '
    + 'What you have now is backed up first, so you can undo this.');
  if (!ok) return;
  const done = await _request('/backups/' + encodeURIComponent(name) + '/restore', 'POST', 'Restoring...',
    (result) => 'Restored ' + _matches(result.matches) + '. Reloading...');
  if (done) setTimeout(() => window.location.reload(), 1200);
}

function deleteBackup(name, when) {
  if (!confirm('Delete the backup made ' + when + '? This cannot be undone.')) return undefined;
  return _request('/backups/' + encodeURIComponent(name), 'DELETE', 'Deleting...', () => 'Backup deleted.');
}


/* What this file offers the markup. See js/actions.js. */
registerActions({
  createBackup,
  deleteBackup,
  restoreBackup,
});
