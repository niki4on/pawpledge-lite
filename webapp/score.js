// Client-side scorer. Mirrors notebook/pawpledge.py raw_numeric() and score_row() exactly.
var PawScore = (function () {
  var CAT_FIELDS = ["Type", "Gender", "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Breed1"];
  function num(v, d) { var x = parseFloat(v); return isNaN(x) ? d : x; }
  function words(s) { s = String(s || "").trim(); return s ? s.split(/\s+/).length : 0; }
  function rawNumeric(row) {
    var breed2 = Math.trunc(num(row.Breed2, 0)), breed1 = Math.trunc(num(row.Breed1, 0)), fee = num(row.Fee, 0);
    return {
      age_log: Math.log1p(Math.min(num(row.Age, 0), 120)),
      qty_log: Math.log1p(Math.min(num(row.Quantity, 1) || 1, 10)),
      fee_pos: fee > 0 ? 1 : 0,
      fee_log: Math.log1p(Math.min(fee, 1000)),
      video: Math.min(num(row.VideoAmt, 0), 3),
      photo: Math.min(num(row.PhotoAmt, 0), 10),
      words_log: Math.log1p(Math.min(words(row.Description), 300)),
      mixed: (breed2 > 0 || breed1 === 307) ? 1 : 0
    };
  }
  // returns {p, parts:[{name, value}]} where value is the logit contribution of that feature
  function score(spec, row) {
    var raw = rawNumeric(row), z = spec.intercept, i = 0, parts = [];
    spec.numeric.forEach(function (k) {
      var c = spec.coef[i] * (raw[k] - spec.mean[k]) / spec.std[k];
      z += c; parts.push({ name: k, value: c }); i++;
    });
    CAT_FIELDS.forEach(function (f) {
      var v = Math.trunc(num(row[f], 0));
      spec.levels[f].forEach(function (l) {
        var hit = v === l ? 1 : 0, c = spec.coef[i] * hit;
        if (hit) { z += c; parts.push({ name: f + "=" + l, value: c }); }
        i++;
      });
    });
    if (spec.levels.Breed1.indexOf(Math.trunc(num(row.Breed1, 0))) < 0) {
      z += spec.coef[i]; parts.push({ name: "Breed1=other", value: spec.coef[i] });
    }
    return { p: 1 / (1 + Math.exp(-z)), parts: parts };
  }
  return { score: score, rawNumeric: rawNumeric };
})();
if (typeof module !== "undefined") module.exports = PawScore;
