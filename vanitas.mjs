import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
const child = spawnSync('python',['-X','utf8',fileURLToPath(new URL('./vanitas.py',import.meta.url)),...process.argv.slice(2)],{stdio:'inherit'});
if (child.error) throw child.error;
process.exitCode = child.status ?? 1;
