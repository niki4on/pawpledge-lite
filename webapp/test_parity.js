// node webapp/test_parity.js <model.json> <parity_cases.json>  : JS scorer must match the Python scorer.
const fs = require("fs"), S = require("./score.js");
const spec = JSON.parse(fs.readFileSync(process.argv[2])), cases = JSON.parse(fs.readFileSync(process.argv[3]));
let max = 0;
for (const c of cases) max = Math.max(max, Math.abs(S.score(spec, c.row).p - c.p));
console.log("cases:", cases.length, "max abs diff:", max.toExponential(2));
if (max > 1e-6) { console.error("PARITY FAIL"); process.exit(1); }
console.log("PARITY OK");
