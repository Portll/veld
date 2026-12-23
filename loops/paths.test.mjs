// Where a data root resolves: the variables in order, then the directory already in use.
//   node --test loops/paths.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, mkdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { dataHome } from './paths.mjs';
import { DEFAULT_MODEL, laneModel } from './model.mjs';

const root = '/scratch';
const only = (...present) => (p) => present.includes(p);
const home = (env, exists) => dataHome('pli', { env, root, exists });

test('the lmstudio variable outranks the qwen one, and either outranks the directories', () => {
  const both = only('/scratch/pli-qwen', '/scratch/pli-lmstudio');
  assert.equal(home({ PLI_LMSTUDIO_HOME: '/a', PLI_QWEN_HOME: '/b' }, both), '/a');
  assert.equal(home({ PLI_QWEN_HOME: '/b' }, both), '/b');
  assert.equal(home({ PLI_LMSTUDIO_HOME: '', PLI_QWEN_HOME: '/b' }, both), '/b');
});

test('with no variable an existing qwen directory is kept, whether or not an lmstudio one exists', () => {
  assert.equal(home({}, only('/scratch/pli-qwen', '/scratch/pli-lmstudio')), '/scratch/pli-qwen');
  assert.equal(home({}, only('/scratch/pli-qwen')), '/scratch/pli-qwen');
});

test('with no variable and no qwen directory the lmstudio name is used', () => {
  assert.equal(home({}, only('/scratch/pli-lmstudio')), '/scratch/pli-lmstudio');
  assert.equal(home({}, only()), '/scratch/pli-lmstudio');
});

test('each stem reads its own variables and directories', () => {
  assert.equal(dataHome('lang', { env: { PLI_QWEN_HOME: '/b', LANG_QWEN_HOME: '/c' }, root, exists: only() }), '/c');
  assert.equal(dataHome('lang', { env: { PLI_QWEN_HOME: '/b' }, root, exists: only('/scratch/pli-qwen') }), '/scratch/lang-lmstudio');
});

test('the lane model is VELD_LANE_MODEL, else the default', () => {
  assert.equal(laneModel({}), DEFAULT_MODEL);
  assert.equal(laneModel({ VELD_LANE_MODEL: '' }), DEFAULT_MODEL);
  assert.equal(laneModel({ VELD_LANE_MODEL: 'vendor/stand-in-1b' }), 'vendor/stand-in-1b');
});

test('settings.mjs gives run.sh the home and the model the runner will use', () => {
  const settings = fileURLToPath(new URL('./lane/settings.mjs', import.meta.url));
  const fakeHome = mkdtempSync(join(tmpdir(), 'veld-paths-'));
  const lines = (env) => execFileSync(process.execPath, [settings], { encoding: 'utf8', env: { PATH: process.env.PATH, HOME: fakeHome, ...env } }).trimEnd().split('\n');
  assert.deepEqual(lines({ PLI_QWEN_HOME: '/q', VELD_LANE_MODEL: 'vendor/stand-in-1b' }), ['/q', 'vendor/stand-in-1b']);
  assert.deepEqual(lines({}), [join(fakeHome, '.claude', 'scratch', 'pli-lmstudio'), DEFAULT_MODEL]);
  mkdirSync(join(fakeHome, '.claude', 'scratch', 'pli-qwen'), { recursive: true });
  mkdirSync(join(fakeHome, '.claude', 'scratch', 'pli-lmstudio'), { recursive: true });
  assert.deepEqual(lines({}), [join(fakeHome, '.claude', 'scratch', 'pli-qwen'), DEFAULT_MODEL]);
});
