// 对已知目标工作表调用产品中的识别函数，避免实验与产品各维护一份别名表。
const { readFileSync } = require('node:fs');
const { createRequire } = require('node:module');
const api = createRequire(require('node:path').resolve(process.argv[2], 'apps/api/package.json'));
const { utils } = api('xlsx');
const { routeWorkbook } = api(
  './dist/modules/imports/parsers/workbook-routing',
);
const tables = JSON.parse(readFileSync(0, 'utf8'));

const predictions = tables.map(({ name, headers, target }) => {
  const book = utils.book_new();
  utils.book_append_sheet(book, utils.aoa_to_sheet([headers]), '来源表');
  const {
    preview: { sheets },
  } = routeWorkbook(book, Buffer.alloc(0));
  const options = sheets[0].suggestions.find(
    (entry) => entry.target === target,
  );
  if (!options) throw new Error(`目标表缺失：${name} / ${target}`);
  return options.fields;
});
process.stdout.write(JSON.stringify(predictions));
