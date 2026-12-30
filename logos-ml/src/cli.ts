#!/usr/bin/env node
import { initWorkspace, Workspace } from './workspace.js';

const USAGE = `usage:
  logos-ml init <dir> [--model <key>] [--models-from <dir>]   create a workspace (MiniLM by default)
  logos-ml verify <dir>                                        check the manifest and model sha256
  logos-ml info <dir>                                          print the manifest`;

function flag(args: string[], name: string): string | undefined {
  const i = args.indexOf(name);
  if (i < 0) return undefined;
  const v = args[i + 1];
  if (!v || v.startsWith('--')) throw new Error(`${name} needs a value`);
  args.splice(i, 2);
  return v;
}

async function main(argv: string[]): Promise<number> {
  const args = argv.slice();
  const cmd = args.shift();
  if (!cmd || cmd === '-h' || cmd === '--help') {
    console.log(USAGE);
    return cmd ? 0 : 2;
  }
  if (cmd === 'init') {
    const model = flag(args, '--model');
    const modelsFrom = flag(args, '--models-from');
    const dir = args[0];
    if (!dir) throw new Error('init needs <dir>');
    const r = await initWorkspace(dir, { model, modelsFrom });
    const e = r.manifest.embedder;
    console.log(`initialized ${r.root}`);
    console.log(`runtime ${r.manifest.runtime}, embedder ${e.key} (${e.hub_repo}@${e.revision}), dim ${e.dim}`);
    for (const f of e.files) console.log(`  ${f.sha256}  ${f.path}`);
    console.log(`download ${r.downloadSeconds.toFixed(2)} s`);
    return 0;
  }
  if (cmd === 'verify' || cmd === 'info') {
    const dir = args[0];
    if (!dir) throw new Error(`${cmd} needs <dir>`);
    const ws = await Workspace.open(dir);
    try {
      if (cmd === 'info') console.log(JSON.stringify(ws.manifest, null, 2));
      else console.log(`ok: ${ws.root} (${ws.manifest.embedder.files.length} files match the manifest sha256)`);
    } finally {
      await ws.close();
    }
    return 0;
  }
  console.error(USAGE);
  return 2;
}

main(process.argv.slice(2)).then(
  (code) => process.exit(code),
  (e) => {
    console.error(`logos-ml: ${e instanceof Error ? e.message : String(e)}`);
    process.exit(1);
  }
);
