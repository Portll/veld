// What run.sh needs before it starts a runner, one value per line: the lane home, then the model.
import { LANE_HOME } from '../paths.mjs';
import { laneModel } from '../model.mjs';

console.log(`${LANE_HOME}\n${laneModel()}`);
