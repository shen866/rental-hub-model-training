// Only used when rebuilding a snapshot from its original file. Macros are never executed.
const fs = require('node:fs');
const path = require('node:path');
const {createRequire} = require('node:module');
const [app, file, ...names] = process.argv.slice(2);
const api = createRequire(path.resolve(app, 'apps/api/package.json'));
const x = api('xlsx');
const {routeWorkbook} = api('./dist/modules/imports/parsers/workbook-routing');
const bytes = fs.readFileSync(file);
const full = x.read(bytes, {sheets: names});
const preview = x.read(bytes, {sheets: names, sheetRows: 48});

/** Run product rules on the full original range including merges, independently of ML. */
function read(name) {
  const sheet = full.Sheets[name];
  if (!sheet || !sheet['!ref']) throw new Error('工作表缺失或为空：' + name);
  const one = x.utils.book_new();
  x.utils.book_append_sheet(one, sheet, name);
  let baseline = null;
  try {
    const p = routeWorkbook(one, Buffer.alloc(0)).preview.sheets[0];
    if (p.suggestedTarget) baseline = p.suggestedTarget + '.' + p.layout;
  } catch (e) {
    if (e.getStatus?.() !== 400) throw e;
  }
  return {name, baseline, rows: x.utils.sheet_to_json(preview.Sheets[name],
    {header: 1, blankrows: true, raw: true}).map(row => row.slice(0, 48))};
}
process.stdout.write(JSON.stringify(names.map(read)));
