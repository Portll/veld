// The model a lane drafts with. A lane's launchd plist sets VELD_LANE_MODEL to change it; a job that
// names a hosted provider may name its own model.
export const DEFAULT_MODEL = 'qwen/qwen3.8-27b';
export const laneModel = (env = process.env) => env.VELD_LANE_MODEL || DEFAULT_MODEL;
