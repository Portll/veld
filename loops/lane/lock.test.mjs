// One supervisor per host across both lock names: a live holder under either refuses a second.
//   node --test loops/lane/lock.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const LOCK_ZSH = fileURLToPath(new URL('./lock.zsh', import.meta.url));
const HOST = 'stand-in';
const fresh = () => mkdtempSync(join(tmpdir(), 'veld-lane-lock-'));
const hold = (dir, name, pid) => { mkdirSync(join(dir, name)); if (pid !== null) writeFileSync(join(dir, name, 'pid'), `${pid}\n`); };
const deadPid = () => spawnSync('/usr/bin/true').pid;
const acquire = (dir) => {
  const r = spawnSync('/bin/zsh', ['-c', 'source "$1"; acquire_lane_lock "$2" "$3" && print -r -- "$$ $LOCK"', '--', LOCK_ZSH, dir, HOST], { encoding: 'utf8' });
  const [pid, lock] = r.stdout.trim().split(' ');
  return { took: r.status === 0, pid, lock };
};
const CURRENT = `pli-lmstudio-${HOST}.lock`;
const EARLIER = `pli-qwen-${HOST}.lock`;

test('a free host is taken under the lmstudio name, with the holder pid inside', () => {
  const dir = fresh();
  const r = acquire(dir);
  assert.equal(r.took, true);
  assert.equal(r.lock, join(dir, CURRENT));
  assert.equal(readFileSync(join(dir, CURRENT, 'pid'), 'utf8').trim(), r.pid);
});

test('a live supervisor holding the qwen-named lock refuses the host and takes nothing', () => {
  const dir = fresh();
  hold(dir, EARLIER, process.pid);
  assert.equal(acquire(dir).took, false);
  assert.equal(existsSync(join(dir, CURRENT)), false);
  assert.equal(readFileSync(join(dir, EARLIER, 'pid'), 'utf8').trim(), String(process.pid));
});

test('a live supervisor holding the lmstudio-named lock refuses the host and keeps its pid', () => {
  const dir = fresh();
  hold(dir, CURRENT, process.pid);
  assert.equal(acquire(dir).took, false);
  assert.equal(readFileSync(join(dir, CURRENT, 'pid'), 'utf8').trim(), String(process.pid));
});

test('locks whose holder is dead, under either name, do not block the host', () => {
  const dir = fresh();
  hold(dir, EARLIER, deadPid());
  hold(dir, CURRENT, deadPid());
  const r = acquire(dir);
  assert.equal(r.took, true);
  assert.equal(readFileSync(join(dir, CURRENT, 'pid'), 'utf8').trim(), r.pid);
});

test('a lock directory with no pid file is taken over', () => {
  const dir = fresh();
  hold(dir, CURRENT, null);
  assert.equal(acquire(dir).took, true);
});

test('another host holding its lock does not block this one', () => {
  const dir = fresh();
  hold(dir, 'pli-qwen-other.lock', process.pid);
  hold(dir, 'pli-lmstudio-other.lock', process.pid);
  assert.equal(acquire(dir).took, true);
});
