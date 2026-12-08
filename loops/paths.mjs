// Where the loop producers keep their data. The code lives in this repository; the data (job bank,
// state, outputs, ledgers, corpora, sources) does not, and each root can be moved by its variable.
import { existsSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';

const SCRATCH = join(homedir(), '.claude', 'scratch');
const scratch = (name) => join(SCRATCH, name);

/**
 * A data root named <stem>-lmstudio, moved by <STEM>_LMSTUDIO_HOME. Roots made under the -qwen name
 * still hold live banks and corpora: <STEM>_QWEN_HOME is honoured, and with neither variable set an
 * existing <stem>-qwen directory wins over <stem>-lmstudio.
 */
export function dataHome(stem, { env = process.env, root = SCRATCH, exists = existsSync } = {}) {
  const key = stem.toUpperCase();
  const named = env[`${key}_LMSTUDIO_HOME`] || env[`${key}_QWEN_HOME`];
  if (named) return named;
  const established = join(root, `${stem}-qwen`);
  return exists(established) ? established : join(root, `${stem}-lmstudio`);
}

export const LANE_HOME = dataHome('pli');
export const KB_HOME = process.env.VELD_KB_HOME || scratch('veld-kb');
export const LANG_HOME = dataHome('lang');
export const SPINE_REPO = process.env.SPINE_REPO || join(homedir(), 'Repositories', 'Portll', 'spine');
export const Z390_HOME = process.env.Z390 || join(scratch('z390'), 'z390_1.8.4.4');
export const SPINE_PROMPTS_DIR = process.env.SPINE_PROMPTS_DIR || scratch('spine-prompts');
