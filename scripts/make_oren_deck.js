// Slide deck for Oren's pairwise LOSO experiment, built from
// report/oren_pairwise_numbers.json (written by scripts/make_oren_report.py).
//
//   npm install pptxgenjs          (once; or set NODE_PATH to where it is installed)
//   node scripts/make_oren_deck.js [path/to/apply_theme.js]
//
// Output: report/Oren_Pairwise_Experiment_Summary.pptx
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");

const ROOT = path.dirname(__dirname);
const J = JSON.parse(fs.readFileSync(process.env.OREN_JSON || path.join(ROOT, "report", "oren_pairwise_numbers.json"), "utf8"));
const OUT = process.env.OREN_PPTX || path.join(ROOT, "report", "Oren_Pairwise_Experiment_Summary.pptx");
const applyThemePath = process.argv[2];

const THEME = {
  name: "Urban Heat",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2333", lt1: "FFFFFF", dk2: "24395E", lt2: "EEF1F5",
    accent1: "D9822B", accent2: "24395E", accent3: "6A994E", accent4: "9AA5B1",
    accent5: "B5462E", accent6: "5B8DB8", hlink: "24395E", folHlink: "6A994E",
  },
};
const HEX = THEME.colors;
const DAY = HEX.accent1, NIGHT = HEX.accent2, SITE = HEX.accent3, GREY = HEX.accent4;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Pairwise micro-climate offsets: LOSO experiment summary";
pres.author = "Yosef Danan";
const C = pres.SchemeColor;
const W = 13.33;

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.2, w: 11.7, h: 1.6, fontSize: 40, bold: true,
      color: C.background1, fontFace: THEME.headFontFace, valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.95, w: 11.7, h: 1.6, fontSize: 18,
      color: HEX.accent4, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "DARK_LIST",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.6, w: 11.7, h: 1.0, fontSize: 36, bold: true,
      color: C.background1, fontFace: THEME.headFontFace, valign: "middle", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 1.9, w: 11.7, h: 4.9, fontSize: 20,
      color: C.background1, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 30, bold: true,
      color: C.text1, fontFace: THEME.headFontFace, valign: "middle", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.3, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: HEX.accent4 },
});

const f2 = (x) => (x == null ? "--" : x.toFixed(2));
const f3 = (x) => (x == null ? "--" : x.toFixed(3));
const sgn = (x) => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(2);
const LN = J.learner_names;
const cap = (s) => s[0].toUpperCase() + s.slice(1);
const acc = (sl, cfg, lr) => J.accuracy.filter((a) => a.slice === sl && a.config === cfg && (!lr || a.learner === lr))
  .sort((a, b) => a.RMSE - b.RMSE)[0];

const AXIS = { catAxisLabelColor: "555555", valAxisLabelColor: "555555", catAxisLabelFontSize: 12, valAxisLabelFontSize: 12,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", valGridLine: { color: "DDDDDD", size: 0.5 },
  catGridLine: { style: "none" }, dataLabelFontSize: 11, dataLabelFontFace: "+mn-lt", dataLabelColor: "333333",
  legendFontSize: 12, legendFontFace: "+mn-lt", titleFontFace: "+mn-lt", titleFontSize: 14, titleColor: "333333" };

function text(slide, t, o) {
  slide.addText(t, { isTextBox: true, fontSize: 16, color: C.text1, valign: "top", margin: 0, ...o });
}
function card(slide, x, y, w, h, name, fill) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill || C.background2 },
    line: { type: "none" }, objectName: name });
}
function stat(slide, x, y, w, big, small, color) {
  text(slide, big, { x, y, w, h: 0.8, fontSize: 40, bold: true, color: color || C.text2, fontFace: THEME.headFontFace });
  text(slide, small, { x, y: y + 0.82, w, h: 0.6, fontSize: 13, color: "555555" });
}
const content = (sec) => pres.addSlide({ masterName: "CONTENT", sectionTitle: sec });

// ---------------------------------------------------------------- 1 title
pres.addSection({ title: "Setup" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Setup" });
s.addText("Pairwise micro-climate offsets, day and night", { placeholder: "title" });
s.addText(`Leave-one-station-out experiment on Durham UrbanSENSE (${J.N.stations} stations), following Oren Glickman's guideline\nYosef Danan  ·  Bar Ilan University`, { placeholder: "body" });

// ---------------------------------------------------------------- 2 what we predict
s = content("Setup");
s.addText("What the model predicts", { placeholder: "title" });
// diagram: reference j -> target i
const dg = { y: 1.75 };
s.addShape(pres.shapes.OVAL, { x: 0.9, y: dg.y, w: 1.6, h: 1.6, fill: { color: C.text2 }, line: { type: "none" }, objectName: "ref j" });
text(s, "j", { x: 0.9, y: dg.y + 0.35, w: 1.6, h: 0.6, fontSize: 30, bold: true, color: C.background1, align: "center" });
text(s, "reference\nreading T_j known", { x: 0.5, y: dg.y + 1.75, w: 2.4, h: 0.7, fontSize: 13, align: "center", color: "555555" });
s.addShape(pres.shapes.LINE, { x: 2.65, y: dg.y + 0.8, w: 2.3, h: 0, line: { color: GREY, width: 2, endArrowType: "triangle" }, objectName: "arrow" });
text(s, "distance, bearing", { x: 2.6, y: dg.y + 0.35, w: 2.4, h: 0.35, fontSize: 12, align: "center", color: "555555" });
s.addShape(pres.shapes.OVAL, { x: 5.1, y: dg.y, w: 1.6, h: 1.6, fill: { color: DAY }, line: { type: "none" }, objectName: "target i" });
text(s, "i", { x: 5.1, y: dg.y + 0.35, w: 1.6, h: 0.6, fontSize: 30, bold: true, color: C.background1, align: "center" });
text(s, "target\nnever seen in training", { x: 4.7, y: dg.y + 1.75, w: 2.4, h: 0.7, fontSize: 13, align: "center", color: "555555" });

card(s, 0.6, 4.75, 6.4, 1.65, "label card");
text(s, [
  { text: "Label:  ΔT_ij = T_i − T_j", options: { bold: true, fontSize: 20, breakLine: true } },
  { text: "The reading T_j is not a model input. It is used only afterwards:", options: { fontSize: 15, breakLine: true } },
  { text: "T_i,pred = T_j + ΔT_ij,pred", options: { bold: true, fontSize: 18, color: DAY } },
], { x: 0.85, y: 4.95, w: 6.0, h: 1.6 });

stat(s, 7.7, 1.6, 2.4, J.N.stations.toString(), "stations, hourly\n" + J.N.period.join(" to "));
stat(s, 10.3, 1.6, 2.6, J.N.pairs_ordered.toLocaleString("en-US"), "ordered pairs: (i,j) and (j,i) are two rows");
stat(s, 7.7, 3.4, 2.4, J.N.hours.day.toString(), "day hours (sun above horizon)", DAY);
stat(s, 10.3, 3.4, 2.6, J.N.hours.night.toString(), "night hours (zenith ≥ 90°)", NIGHT);
stat(s, 7.7, 5.2, 2.4, (J.N.rows.day / 1e6).toFixed(2) + "M", "day rows", DAY);
stat(s, 10.3, 5.2, 2.6, (J.N.rows.night / 1e6).toFixed(2) + "M", "night rows", NIGHT);

// ---------------------------------------------------------------- 3 setup
s = content("Setup");
s.addText("Four nested models, one strict validation", { placeholder: "title" });
const fc = (r, c) => J.N.features[r][c].length;
const cfgCards = [
  ["B0", "Copy the neighbour: ΔT_pred = 0", "0 features", GREY],
  ["B1", "Distance, bearing j→i, hour of day", `${fc("day", "B1")} features`, GREY],
  ["M2", "B1 + site features of i, j and i−j: sky view, NDBI, NDVI (+ albedo, NDMI by day), main-road distance, built-up, Δelevation", `${fc("day", "M2")} day / ${fc("night", "M2")} night`, SITE],
  ["M3", "M2 + the regime's ERA5 weather and radiation", `${fc("day", "M3")} day / ${fc("night", "M3")} night`, DAY],
];
cfgCards.forEach(([k, d, n, col], idx) => {
  const y = 1.45 + idx * 1.3;
  card(s, 0.6, y, 7.2, 1.1, "config " + k);
  s.addShape(pres.shapes.OVAL, { x: 0.8, y: y + 0.17, w: 0.76, h: 0.76, fill: { color: col }, line: { type: "none" }, objectName: "badge " + k });
  text(s, k, { x: 0.8, y: y + 0.33, w: 0.76, h: 0.45, fontSize: 18, bold: true, color: C.background1, align: "center" });
  text(s, d, { x: 1.8, y: y + 0.12, w: 4.4, h: 0.9, fontSize: 14, valign: "middle" });
  text(s, n, { x: 6.2, y: y + 0.12, w: 1.45, h: 0.9, fontSize: 13, color: "555555", valign: "middle", align: "right" });
});
text(s, [
  { text: "Leave-one-station-out (39 folds)", options: { bold: true, fontSize: 18, breakLine: true } },
  { text: "Fold q trains only on pairs where neither i nor j is q, then predicts every pair (q, j).", options: { bullet: true, breakLine: true } },
  { text: "Each row is predicted exactly once; errors are pooled over all rows.", options: { bullet: true, breakLine: true } },
  { text: "Learners", options: { bold: true, fontSize: 18, breakLine: true } },
  { text: J.N.learners_done.map((l) => LN[l]).join(", ") + ": library defaults, same " + (J.N.n_train / 1000) + "k-row sample per fold.", options: { bullet: true, breakLine: true } },
  { text: "Metric", options: { bold: true, fontSize: 18, breakLine: true } },
  { text: "Pooled pair-level RMSE and MAE (°C); 95% CI by resampling stations; Wilcoxon on 39 per-station RMSEs.", options: { bullet: true } },
], { x: 8.3, y: 1.45, w: 4.45, h: 5.3, fontSize: 15, paraSpaceAfter: 6 });

// ---------------------------------------------------------------- 4 example input
pres.addSection({ title: "Example" });
const ex = J.examples.day;
s = content("Example");
s.addText("One input row (day example)", { placeholder: "title" });
text(s, `Target i = station ${ex.i}, reference j = station ${ex.j}, ${ex.time.slice(0, 16)}`,
  { x: 0.6, y: 1.2, w: 12.1, h: 0.35, fontSize: 15, color: "555555", align: "center" });
const pick = new Set(["dist_m", "bearing_sin", "bearing_cos", "hour_sin", "hour_cos", "SVF_i", "SVF_j", "dSVF",
  "NDVI_i", "NDVI_j", "NDBI_i", "log_mw_i", "ESA_50_i", "same_landcover", "delev"]);
const fmt = (v) => (Math.abs(v) >= 1000 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(3));
const shortDesc = (d) => d.replace(/\\%/g, "%").replace(/ \(Landsat, summer 2024\)/, "").replace(/ \(tree \+ building DSM, 0--1\)/, "");
const hdr = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 } } });
const rowsOf = (list) => list.map((f) => [
  { text: f.feature, options: { fontFace: "Courier New" } }, { text: fmt(f.value), options: { align: "right" } }, shortDesc(f.description)]);
const left = ex.features.filter((f) => pick.has(f.feature));
const right = ex.features.filter((f) => f.group === "M3");
s.addTable([[hdr("B1 + M2 feature (sample)"), hdr("value"), hdr("meaning")], ...rowsOf(left)],
  { x: 0.6, y: 1.7, w: 6.3, colW: [1.7, 0.8, 3.8], fontSize: 11, color: "222222", border: { type: "solid", pt: 0.5, color: "DDDDDD" }, rowH: 0.3, margin: 0.04 });
s.addTable([[hdr("M3 feature (ERA5)"), hdr("value"), hdr("meaning")], ...rowsOf(right)],
  { x: 7.1, y: 1.7, w: 5.6, colW: [2.6, 0.75, 2.25], fontSize: 10, color: "222222", border: { type: "solid", pt: 0.5, color: "DDDDDD" }, rowH: 0.3, margin: 0.04 });
text(s, `Showing ${left.length + right.length} of ${ex.features.length} M3 features; the full list is in the LaTeX summary. Suffix _i = target, _j = reference, d = i minus j.`,
  { x: 0.6, y: 6.75, w: 11.5, h: 0.35, fontSize: 11, color: "555555" });

// ---------------------------------------------------------------- 5 label + outputs
s = content("Example");
s.addText("Label and model output for that row", { placeholder: "title" });
card(s, 0.6, 1.4, 3.7, 5.3, "label card");
text(s, "Label", { x: 0.85, y: 1.6, w: 3.2, h: 0.4, fontSize: 16, bold: true });
text(s, `T_i = ${f2(ex.T_i)} °C\nT_j = ${f2(ex.T_j)} °C`, { x: 0.85, y: 2.05, w: 3.2, h: 0.9, fontSize: 16 });
text(s, sgn(ex.label) + " °C", { x: 0.85, y: 3.0, w: 3.2, h: 0.85, fontSize: 40, bold: true, color: DAY, fontFace: THEME.headFontFace });
text(s, "ΔT_ij: the target is this much warmer than the reference", { x: 0.85, y: 3.85, w: 3.2, h: 0.7, fontSize: 13, color: "555555" });
const ag = ex.aggregation;
text(s, [
  { text: `All ${ag.n_ref} neighbours together`, options: { bold: true, breakLine: true } },
  { text: `M3, equal weights: ${f2(ag.M3_equal)} °C`, options: { breakLine: true } },
  { text: `M3, inverse distance: ${f2(ag.M3_idw)} °C`, options: { breakLine: true } },
  { text: `B0, mean of neighbours: ${f2(ag.B0_equal)} °C`, options: { breakLine: true } },
  { text: `True: ${f2(ag.T_true)} °C`, options: { bold: true } },
], { x: 0.85, y: 4.7, w: 3.3, h: 1.9, fontSize: 13 });

const cfgsEx = ["B1", "M2", "M3", "M3sel"].filter((c) => ex.predictions[c]);
const labs = ["B0", ...cfgsEx.map((c) => (c === "M3sel" ? "M3 sel." : c)), "True"];
const vals = [0, ...cfgsEx.map((c) => ex.predictions[c].dT_hat), ex.label];
s.addChart(pres.charts.BAR, [{ name: "predicted ΔT_ij (°C)", labels: labs, values: vals.map((v) => +v.toFixed(2)) }], {
  x: 4.7, y: 1.4, w: 8.0, h: 4.0, barDir: "col",
  chartColors: labs.map((l) => ({ B0: GREY, B1: GREY, M2: SITE, M3: DAY, "M3 sel.": "E3A15F", True: HEX.dk1 })[l]),
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.00;-0.00", showLegend: false,
  showTitle: true, title: "Predicted ΔT_ij by configuration (best learner) vs the label", valAxisLabelFormatCode: "0.0", ...AXIS,
});
const errTxt = cfgsEx.map((c) => `${c === "M3sel" ? "M3 sel." : c} (${LN[ex.predictions[c].learner]}): T_i,pred = ${f2(ex.T_j + ex.predictions[c].dT_hat)} °C`).join("   ·   ");
text(s, `B0: T_i,pred = ${f2(ex.T_j)} °C   ·   ` + errTxt, { x: 4.7, y: 5.55, w: 8.0, h: 0.75, fontSize: 13, color: "333333" });
text(s, "A typical row, not a good case: its M3 error is the median for day rows at 15:00 with stations 1–3 km apart.",
  { x: 4.7, y: 6.3, w: 8.0, h: 0.45, fontSize: 12, color: "555555", italic: true });

// ---------------------------------------------------------------- 6 data look
pres.addSection({ title: "Data" });
s = content("Data");
s.addText("Stations differ most from late morning to evening", { placeholder: "title" });
const hrs = Object.keys(J.data.all_std_by_hour).map(Number).sort((a, b) => a - b);
s.addChart(pres.charts.LINE, [{ name: "sd of ΔT_ij", labels: hrs.map(String), values: hrs.map((h) => +J.data.all_std_by_hour[h].toFixed(3)) }], {
  x: 0.6, y: 1.4, w: 7.6, h: 5.1, chartColors: [DAY], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 6,
  showLegend: false, showTitle: true, title: "Spread of the label (sd of ΔT_ij, °C) by hour of day", showCatAxisTitle: true,
  catAxisTitle: "hour of day (local)", catAxisTitleFontSize: 12, catAxisTitleColor: "555555", valAxisLabelFormatCode: "0.0", ...AXIS,
});
const Dd = J.data.day, Dn = J.data.night;
stat(s, 8.7, 1.4, 2.0, f2(Dd.std), "sd of ΔT by day (°C)", DAY);
stat(s, 10.8, 1.4, 2.0, f2(Dn.std), "sd of ΔT at night (°C)", NIGHT);
text(s, [
  { text: `${Math.round(100 * Dd.share_abs_gt2)}% of day rows and ${Math.round(100 * Dn.share_abs_gt2)}% of night rows differ by more than 2 °C. That spread is the error of B0.`, options: { bullet: true, breakLine: true } },
  { text: `Distance barely matters: Spearman ρ(distance, |ΔT|) = ${f2(Dd.rho_dist_absdT)} by day, ${f2(Dn.rho_dist_absdT)} at night.`, options: { bullet: true, breakLine: true } },
  { text: `Each station has a steady offset: mean ΔT from ${sgn(Dd.station_mean_offset_range[0])} to ${sgn(Dd.station_mean_offset_range[1])} °C by day. Site features must explain it for an unseen station.`, options: { bullet: true } },
], { x: 8.7, y: 3.2, w: 4.1, h: 3.5, fontSize: 14, paraSpaceAfter: 8 });

// ---------------------------------------------------------------- 7 results
pres.addSection({ title: "Results" });
s = content("Results");
s.addText("Site features give the first cut, weather the second", { placeholder: "title" });
const cfgs = ["B0", "B1", "M2", "M3"];
s.addChart(pres.charts.BAR, ["Day", "Night"].map((sl) => ({ name: sl, labels: cfgs, values: cfgs.map((c) => +acc(sl, c).RMSE.toFixed(3)) })), {
  x: 0.6, y: 1.4, w: 7.4, h: 5.2, barDir: "col", barGapWidthPct: 60, chartColors: [DAY, NIGHT], showValue: true,
  dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", showLegend: true, legendPos: "t", showTitle: true,
  title: "Pooled pair-level RMSE (°C), best learner per configuration", valAxisLabelFormatCode: "0.0", ...AXIS,
});
const rows7 = [[hdr("Config"), hdr("Day RMSE"), hdr("Night RMSE"), hdr("Combined")]];
["B0", "B1", "M2", "M3", "M3sel"].forEach((c) => {
  if (!acc("Day", c)) return;
  rows7.push([c === "M3sel" ? "M3 selected" : c, f3(acc("Day", c).RMSE), f3(acc("Night", c).RMSE), acc("Combined", c) ? f3(acc("Combined", c).RMSE) : "--"]);
});
s.addTable(rows7, { x: 8.4, y: 1.5, w: 4.3, colW: [1.3, 1.0, 1.0, 1.0], fontSize: 13, color: "222222", align: "center",
  border: { type: "solid", pt: 0.5, color: "DDDDDD" }, rowH: 0.38 });
const g = (sl) => 1 - acc(sl, "M3").RMSE / acc(sl, "B0").RMSE;
const dr = (sl, a, b) => (acc(sl, a).RMSE - acc(sl, b).RMSE).toFixed(2);
text(s, [
  { text: `M3 cuts the error of copying the neighbour by ${Math.round(100 * g("Day"))}% by day and ${Math.round(100 * g("Night"))}% at night.`, options: { bullet: true, breakLine: true } },
  { text: `Site features (B0→M2): −${dr("Day", "B0", "M2")} °C day, −${dr("Night", "B0", "M2")} °C night. Weather (M2→M3): −${dr("Day", "M2", "M3")} / −${dr("Night", "M2", "M3")} °C.`, options: { bullet: true, breakLine: true } },
  { text: "Distance + bearing + hour alone (B1) gives nothing.", options: { bullet: true } },
], { x: 8.4, y: 4.15, w: 4.3, h: 2.6, fontSize: 14, paraSpaceAfter: 6 });

// ---------------------------------------------------------------- 8 decision
s = content("Results");
s.addText("Decision rule: best M3 vs best B1", { placeholder: "title" });
["Day", "Night"].forEach((sl, k) => {
  const d = J.decision[sl];
  if (!d) return;
  const x = 0.6 + k * 6.2, col = sl === "Day" ? DAY : NIGHT;
  card(s, x, 1.45, 5.9, 4.3, "decision " + sl);
  text(s, sl, { x: x + 0.3, y: 1.65, w: 5.3, h: 0.45, fontSize: 20, bold: true, color: col });
  text(s, "−" + d.gain.toFixed(3) + " °C", { x: x + 0.3, y: 2.2, w: 5.3, h: 0.9, fontSize: 44, bold: true, color: col, fontFace: THEME.headFontFace });
  text(s, `RMSE ${f3(d.RMSE_B1)} (B1, ${LN[d.B1.split("|")[1]]}) → ${f3(d.RMSE_M3)} (M3, ${LN[d.M3.split("|")[1]]}), a ${Math.round(100 * d.gain / d.RMSE_B1)}% cut`,
    { x: x + 0.3, y: 3.15, w: 5.3, h: 0.7, fontSize: 15 });
  text(s, [
    { text: `95% CI of the gain: ${f3(d.gain_ci[0])} to ${f3(d.gain_ci[1])} °C`, options: { bullet: true, breakLine: true } },
    { text: `M3 better on ${d.stations_M3_better} of 39 stations`, options: { bullet: true, breakLine: true } },
    { text: `Wilcoxon p = ${d.wilcoxon_p.toExponential(1)}`, options: { bullet: true, breakLine: true } },
    { text: d.significant ? "Significant: M3 beats B1" : "Not significant", options: { bullet: true, bold: true } },
  ], { x: x + 0.3, y: 3.95, w: 5.3, h: 1.7, fontSize: 14, paraSpaceAfter: 4 });
});
text(s, "The learner is picked on the same results it is reported on, so the best-learner numbers are slightly optimistic. The gap between learners is small next to the gap between configurations.",
  { x: 0.6, y: 6.0, w: 12.1, h: 0.7, fontSize: 13, color: "555555", italic: true });

// ---------------------------------------------------------------- 9 learners
s = content("Results");
s.addText("Tree models use the weather, Ridge cannot", { placeholder: "title" });
text(s, "An ERA5 value is the same for rows (i,j) and (j,i) while the label flips sign, so a linear term in it cancels: Ridge M3 = Ridge M2. Trees use weather through interactions with the site differences. CatBoost is best on M2 and M3.",
  { x: 0.6, y: 6.15, w: 12.1, h: 0.7, fontSize: 13, color: "555555" });
const lrs = J.N.learners_done;
s.addChart(pres.charts.BAR, lrs.map((l) => ({ name: LN[l], labels: ["B1 day", "M2 day", "M3 day", "B1 night", "M2 night", "M3 night"],
  values: [["Day", "B1"], ["Day", "M2"], ["Day", "M3"], ["Night", "B1"], ["Night", "M2"], ["Night", "M3"]].map(([sl, c]) => {
    const a = acc(sl, c, l); return a ? +a.RMSE.toFixed(3) : 0; }) })), {
  x: 0.6, y: 1.3, w: 12.1, h: 4.8, barDir: "col", barGapWidthPct: 50, chartColors: [DAY, NIGHT, SITE, GREY].slice(0, lrs.length),
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", showLegend: true, legendPos: "t",
  showTitle: true, title: "Pooled RMSE (°C) of every learner", valAxisLabelFormatCode: "0.0", ...AXIS, dataLabelFontSize: 10,
});

// ---------------------------------------------------------------- 10 features
s = content("Results");
s.addText("What drives the offset", { placeholder: "title" });
["day", "night"].forEach((r, k) => {
  const t = J.top_features[r].features.slice().reverse();
  const SHORT = { surface_solar_radiation_downwards_hourly: "solar radiation (hour)",
    surface_solar_radiation_downwards_accumulation: "solar radiation (day sum)",
    surface_net_thermal_radiation_hourly: "net long-wave (hour)",
    surface_thermal_radiation_downwards_hourly: "incoming long-wave (hour)" };
  s.addChart(pres.charts.BAR, [{ name: "importance", labels: t.map((f) => SHORT[f.feature] || f.feature), values: t.map((f) => +f.importance.toFixed(3)) }], {
    x: 0.6 + k * 6.2, y: 1.4, w: 5.9, h: 4.8, barDir: "bar", chartColors: t.map((f) => (f.group === "M3" ? (r === "day" ? DAY : NIGHT) : f.group === "M2" ? SITE : GREY)),
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", showLegend: false, showTitle: true,
    title: `${cap(r)}: top-10 M3 features (${LN[J.top_features[r].learner]})`, valAxisHidden: true, ...AXIS, catAxisLabelFontSize: 11,
  });
});
text(s, "Green: site features (M2). Grey: distance, bearing, hour (B1). Orange / navy: ERA5 weather (M3). Mean built-in importance over 39 folds (CatBoost: prediction-value change).",
  { x: 0.6, y: 6.35, w: 12.1, h: 0.4, fontSize: 12, color: "555555" });

// ---------------------------------------------------------------- 11 wind
s = content("Results");
s.addText("Wind lowers the error, not the model's advantage", { placeholder: "title" });
const wind = J.wind.filter((w) => w.scheme === "oren_bin");
const bins = ["low (<2 m/s)", "mid (2-4 m/s)", "high (>=4 m/s)"];
const wv = (r, b, k) => { const w = wind.find((x) => x.regime === r && x.bin === b); return w ? +w[k].toFixed(3) : 0; };
s.addChart(pres.charts.BAR, ["day", "night"].map((r) => ({ name: cap(r), labels: ["< 2 m/s", "2–4 m/s", "≥ 4 m/s"], values: bins.map((b) => wv(r, b, "RMSE_M3")) })), {
  x: 0.6, y: 1.4, w: 6.0, h: 4.6, barDir: "col", chartColors: [DAY, NIGHT], showValue: true, dataLabelPosition: "outEnd",
  dataLabelFormatCode: "0.00", showLegend: true, legendPos: "t", showTitle: true, title: "M3 RMSE (°C) by ERA5 wind speed", valAxisLabelFormatCode: "0.0", ...AXIS,
});
s.addChart(pres.charts.BAR, ["day", "night"].map((r) => ({ name: cap(r), labels: ["< 2 m/s", "2–4 m/s", "≥ 4 m/s"], values: bins.map((b) => wv(r, b, "skill_vs_B0")) })), {
  x: 6.8, y: 1.4, w: 5.9, h: 4.6, barDir: "col", chartColors: [DAY, NIGHT], showValue: true, dataLabelPosition: "outEnd",
  dataLabelFormatCode: "0.00", showLegend: true, legendPos: "t", showTitle: true, title: "Skill vs B0 (1 − RMSE_M3 / RMSE_B0)", valAxisLabelFormatCode: "0.0", ...AXIS,
});
const hiDay = wind.find((x) => x.regime === "day" && x.bin === bins[2]);
text(s, `Windy hours are rare (${hiDay ? hiDay.hours : "?"} day hours ≥ 4 m/s), so the high bin is noisy. Terciles of hours give the same picture (see notebook 16).`,
  { x: 0.6, y: 6.2, w: 12.1, h: 0.5, fontSize: 13, color: "555555" });

// ---------------------------------------------------------------- 12 selection + aggregation
s = content("Results");
s.addText("Fewer features, and the next stage", { placeholder: "title" });
card(s, 0.6, 1.4, 5.6, 5.3, "selection card");
text(s, "Feature selection on M3", { x: 0.85, y: 1.6, w: 5.1, h: 0.45, fontSize: 18, bold: true });
const selLines = ["day", "night"].map((r) => {
  const q = J.selection[r];
  if (!q.selected.length) return { text: `${cap(r)}: not finished`, options: { bullet: true, breakLine: true } };
  return { text: `${cap(r)}: ${q.selected.length} of ${q.n_full} features kept` + (q.RMSE_sel ? `; RMSE ${f3(q.RMSE_sel)} vs ${f3(q.RMSE_full)} with all` : ""), options: { bullet: true, breakLine: true } };
});
text(s, [...selLines,
  { text: "Correlated features grouped (|ρ| > 0.8), groups weaker than random probes dropped, then backward elimination with the 1-SE rule; kept if 2 of 3 seeds agree.", options: { bullet: true, breakLine: true } },
  { text: "Slightly worse than the full set, so Oren's full lists stay for the main result. Chosen on the same stations it is scored on.", options: { bullet: true, italic: true } },
], { x: 0.85, y: 2.15, w: 5.1, h: 2.9, fontSize: 14, paraSpaceAfter: 6 });
const kept = J.selection.night.selected, dropped = J.N.features.day.M3.filter((f) => !J.selection.day.selected.includes(f));
if (kept.length) {
  text(s, [
    { text: "Night keeps: ", options: { bold: true } }, { text: kept.join(", "), options: { breakLine: true } },
    { text: "Day drops: ", options: { bold: true } }, { text: dropped.join(", ") },
  ], { x: 0.85, y: 5.1, w: 5.1, h: 1.5, fontSize: 11, color: "333333", paraSpaceAfter: 4 });
}
const aggRows = J.aggregation.filter((a) => a.weights === "idw");
s.addChart(pres.charts.BAR, ["day", "night"].map((r) => ({ name: cap(r), labels: ["B0 (copy)", "best B1", "best M3"],
  values: ["B0 (copy neighbours)", "best B1", "best M3"].map((m) => +aggRows.find((a) => a.regime === r && a.model === m).RMSE.toFixed(3)) })), {
  x: 6.6, y: 1.4, w: 6.1, h: 4.4, barDir: "col", chartColors: [DAY, NIGHT], showValue: true, dataLabelPosition: "outEnd",
  dataLabelFormatCode: "0.00", showLegend: true, legendPos: "t", showTitle: true,
  title: "Station temperature from all neighbours (inverse-distance), RMSE °C", valAxisLabelFormatCode: "0.0", ...AXIS,
});
text(s, "T_q,pred = Σ_j w_qj (T_j + ΔT_qj,pred) over every other station reporting that hour. Equal weights give similar numbers.",
  { x: 6.6, y: 5.95, w: 6.1, h: 0.7, fontSize: 13, color: "555555" });

// ---------------------------------------------------------------- 13 takeaways
pres.addSection({ title: "Summary" });
s = pres.addSlide({ masterName: "DARK_LIST", sectionTitle: "Summary" });
s.addText("Takeaways", { placeholder: "title" });
const dD = J.decision.Day, dN = J.decision.Night;
s.addText([
  { text: `M3 beats B1 by ${f2(dD.gain)} °C (${Math.round(100 * dD.gain / dD.RMSE_B1)}%) by day and ${f2(dN.gain)} °C (${Math.round(100 * dN.gain / dN.RMSE_B1)}%) at night, on ${dD.stations_M3_better} and ${dN.stations_M3_better} of 39 stations${dD.significant && dN.significant ? "; both significant" : ""}.`, options: { bullet: true, breakLine: true } },
  { text: `Site features give the first cut; ERA5 weather adds ${f2(acc("Day", "M2").RMSE - acc("Day", "M3").RMSE)} °C by day and ${f2(acc("Night", "M2").RMSE - acc("Night", "M3").RMSE)} °C at night, through interactions only.`, options: { bullet: true, breakLine: true } },
  { text: "Distance and bearing alone carry no signal in Durham.", options: { bullet: true, breakLine: true } },
  { text: "The worst errors are single-station events (a sensor spike, a local storm), worth cleaning before the next stage.", options: { bullet: true, breakLine: true } },
  { text: "Next: compare equal / inverse-distance weights with Kriging and attention for combining the neighbours.", options: { bullet: true } },
], { placeholder: "body", fontSize: 18, color: "FFFFFF", paraSpaceAfter: 8 });

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (applyThemePath) {
    const { applyTheme } = require(applyThemePath);
    await applyTheme(OUT, THEME);
  }
  console.log("wrote", OUT);
})();
