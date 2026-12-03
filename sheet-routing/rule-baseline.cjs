// 本地实验复用产品 Excel 读取器；基线调用现行分流函数。
const { readFileSync } = require('node:fs');
const { createRequire } = require('node:module');
const api = createRequire(require('node:path').resolve(process.argv[2], 'apps/api/package.json'));
const XLSX = api('xlsx');

/** 每次只对一个工作表打分，未知、并列或结构错误均计入基线未命中。 */
function baseline(name, sheet) {
  const { routeWorkbook } = api(
    './dist/modules/imports/parsers/workbook-routing',
  );
  const book = XLSX.utils.book_new();
  XLSX.utils.book_append_sheet(book, sheet, name);
  try {
    const result = routeWorkbook(book, Buffer.alloc(0)).preview.sheets[0];
    return result.suggestedTarget
      ? result.suggestedTarget + '.' + result.layout
      : null;
  } catch (error) {
    if (error.getStatus?.() === 400) return null;
    throw error;
  }
}

const samples = JSON.parse(readFileSync(0, 'utf8'));
console.log(JSON.stringify(samples.map(({ name, rows }) =>
  baseline(name, XLSX.utils.aoa_to_sheet(rows)))));
