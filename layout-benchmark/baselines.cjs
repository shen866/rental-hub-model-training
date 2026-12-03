// Replay the built product parser. The source-cell object survives parseRoutedSheet's copyValue.
const fs = require("node:fs");
const path = require("node:path");
const { createHash } = require("node:crypto");
const { createRequire } = require("node:module");
const [app, predictor] = process.argv.slice(2);
const api = createRequire(path.resolve(app, "apps/api/package.json"));
const x = api("xlsx");
const { routeWorkbook } = api(
  "./dist/modules/imports/parsers/workbook-routing",
);
const { parseRoutedSheet } = api(
  "./dist/modules/imports/parsers/workbook-mapping",
);
const { targets } = api("./dist/modules/imports/parsers/sheet-field-matching");
const { predictSheet, predictFields } = require(path.resolve(predictor));
const schema = Object.fromEntries(
  targets.map((t) => [
    t.key,
    Object.fromEntries(t.columns.map((c) => [c.header, c.field])),
  ]),
);

function worksheet({ cells, range, merges }) {
  const sheet = { "!ref": range, "!merges": merges.map(x.utils.decode_range) };
  for (const [a, v] of Object.entries(cells))
    sheet[a] = { t: typeof v === "number" ? "n" : "s", v };
  return sheet;
}

function extract(source, target, kind, fields) {
  if (!target || !fields.some(Boolean))
    return { target, records: [], status: "abstain" };
  const { sheet } = parseRoutedSheet(
    { ...source, layout: { ...source.layout, kind } },
    { name: source.preview.name, target, fields },
  );
  const byObject = new Map(
    Object.entries(source.sheet)
      .filter(([a]) => !a.startsWith("!"))
      .map(([a, cell]) => [cell, a]),
  );
  const range = x.utils.decode_range(sheet["!ref"]);
  const labels = new Map(
    fields.map((f, i) => [
      f,
      x.utils.encode_cell(source.layout.positions[i].label),
    ]),
  );
  const records = [];
  for (let r = range.s.r + 1; r <= range.e.r; r++) {
    const record = {};
    for (let c = range.s.c; c <= range.e.c; c++) {
      const label = sheet[x.utils.encode_cell({ r: range.s.r, c })]?.v;
      const cell = sheet[x.utils.encode_cell({ r, c })];
      if (!cell || cell.v == null || cell.v === "") continue;
      const field = schema[target][label];
      const address = byObject.get(cell);
      if (!field || !address) throw Error("Untraceable projection: " + label);
      record[field] = [labels.get(field), address];
    }
    if (Object.keys(record).length) records.push(record);
  }
  return { target, records, status: "ok" };
}

function attempt(action) {
  try {
    return action();
  } catch (err) {
    if (err.getStatus?.() !== 400) throw err;
    return { status: "abstain", records: [], target: "", reason: err.message };
  }
}

function run(sample) {
  const book = x.utils.book_new();
  const sheet = worksheet(sample);
  x.utils.book_append_sheet(book, sheet, sample.name);
  const rows = x.utils.sheet_to_json(sheet, {
    header: 1,
    range: { s: { r: 0, c: 0 }, e: x.utils.decode_range(sample.range).e },
  });
  const modelRoute = predictSheet(sample.name, rows);
  try {
    const source = routeWorkbook(book, Buffer.alloc(0)).sources[0];
    const { headers, suggestedTarget, suggestions } = source.preview;
    const fieldsFor = (target) =>
      suggestions.find((s) => s.target === target)?.fields || [];
    const rules = attempt(() =>
      extract(
        source,
        suggestedTarget,
        source.layout.kind,
        fieldsFor(suggestedTarget),
      ),
    );
    const [modelTarget, modelKind] = modelRoute.split(".");
    // Keep explicit template targets. The small model selects the layout projection;
    // both projections still rely on the product's independently located field positions.
    const exact = targets.find((t) => t.title === sample.name);
    const target = exact?.key || modelTarget;
    const fields = predictFields(target, headers, fieldsFor(target)).map(
      (s) => s.suggested || "",
    );
    return {
      rules,
      small: attempt(() => extract(source, target, modelKind, fields)),
      modelRoute,
    };
  } catch (err) {
    if (err.getStatus?.() !== 400) throw err;
    const failure = {
      status: "abstain",
      records: [],
      target: "",
      reason: err.message,
    };
    return { rules: failure, small: failure, modelRoute };
  }
}

const inputs = JSON.parse(fs.readFileSync(path.join(__dirname, "inputs.json")));
const samples = Object.fromEntries(
  Object.entries(inputs).map(([id, s]) => [id, run(s)]),
);
// The application checkout may contain local parser changes. Fingerprint what actually ran.
const appRoot = path.resolve(app);
const digest = (filename) =>
  createHash("sha256").update(fs.readFileSync(filename)).digest("hex");
const artifacts = Object.fromEntries(
  Object.keys(require.cache)
    .filter((file) =>
      file.startsWith(
        path.join(appRoot, "apps/api/dist/modules/imports") + path.sep,
      ),
    )
    .sort()
    .map((file) => [path.relative(appRoot, file), digest(file)]),
);
artifacts["predict.cjs"] = digest(path.resolve(predictor));
artifacts["weights-v1.json"] = digest(
  path.resolve(path.dirname(predictor), "weights-v1.json"),
);
console.log(JSON.stringify({ artifacts, schema, samples }, null, 2));
