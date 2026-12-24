// Optional maintainer step. The Python packer uses the committed browser bundle.
import {build} from 'esbuild';
import {mkdirSync, copyFileSync} from 'node:fs';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {createRequire} from 'node:module';

const here = dirname(fileURLToPath(import.meta.url));
const vendor = join(here, 'vendor');
const three = resolve(dirname(createRequire(import.meta.url).resolve('three')), '..');
mkdirSync(vendor, {recursive: true});
await build({
  entryPoints: [join(here, 'viewer-client.js')],
  outfile: join(vendor, 'viewer.bundle.js'),
  platform: 'browser', bundle: true, format: 'iife', target: 'es2020', minify: true
});
copyFileSync(join(three, 'LICENSE'), join(vendor, 'three.LICENSE'));
