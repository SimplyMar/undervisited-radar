// Undervisited Radar: rank the eligible games most likely to pass 100,000 visits within 30 days.
//
// Reads every snapshot in the input directory (<id>.in) and writes <id>.out beside it, or, when no input
// directory is mounted, reads one snapshot from stdin and writes the answer to stdout.
// The run is deterministic: no clock, no network, no randomness.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const VISIT_CAP = 25000;
const BREAKOUT_VISITS = 100000;
const MAX_PICKS = 10;
const DAYS = 14;

type Game = { id: string; d: number[]; visits: number; favorites: number; sess: number; dsr: number };
type Feats = Record<string, number>;
// A tree node is a leaf value, or [featureIndex, threshold, left, right].
type TreeNode = number | [number, number, TreeNode, TreeNode];

const sum = (a: number[]): number => a.reduce((x, y) => x + y, 0);
const mean = (a: number[]): number => (a.length ? sum(a) / a.length : 0);
const median = (a: number[]): number => {
  if (!a.length) return 0;
  const s = [...a].sort((x, y) => x - y);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const clamp = (v: number, lo: number, hi: number): number => (v < lo ? lo : v > hi ? hi : v);
const num = (v: unknown, fallback: number): number => {
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
};

function olsSlope(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n < 2) return 0;
  const mx = mean(xs), my = mean(ys);
  let num2 = 0, den = 0;
  for (let i = 0; i < n; i++) { num2 += (xs[i] - mx) * (ys[i] - my); den += (xs[i] - mx) ** 2; }
  return den === 0 ? 0 : num2 / den;
}

// Visits summed over `days` when the daily count grows by exp(slope) a day; the slope is clamped so a
// three-day-old launch cannot extrapolate to an absurd sum.
function projectSum(level: number, slope: number, days: number): number {
  const r = Math.exp(clamp(slope, -0.3, 0.4));
  if (Math.abs(r - 1) < 1e-6) return level * days;
  return (level * r * (Math.pow(r, days) - 1)) / (r - 1);
}

// The snapshot's daily counts are oldest first; a shorter series is right-aligned to the last 14 days.
function normalizeGame(g: Record<string, unknown>): Game {
  const raw = Array.isArray(g.daily_visits)
    ? g.daily_visits.map((v) => Math.max(0, num(v, 0)))
    : [];
  const d = new Array<number>(DAYS).fill(0);
  const n = Math.min(DAYS, raw.length);
  for (let i = 0; i < n; i++) d[DAYS - n + i] = raw[raw.length - n + i];
  return {
    id: String(g.id),
    d,
    visits: Math.max(0, num(g.visits, 0)),
    favorites: Math.max(0, num(g.favorites, 0)),
    sess: Math.max(0, num(g.avg_session_min, 0)),
    dsr: Math.max(1, num(g.days_since_release, 1)),
  };
}

// The platform's drift: the median, over games with a first week, of second-week visits over first-week
// visits. It separates a week where nothing breaks out from a quiet, normal or viral one.
function platformDrift(games: Game[]): number {
  const ratios: number[] = [];
  for (const g of games) {
    let first = 0, second = 0;
    for (let i = 0; i < 7; i++) { first += g.d[i]; second += g.d[i + 7]; }
    if (first > 0) ratios.push(second / first);
  }
  ratios.sort((a, b) => a - b);
  return ratios.length ? ratios[ratios.length >> 1] : 1;
}

function features(g: Game, drift: number): Feats {
  const d = g.d;
  const nz: number[] = [];
  for (let t = 0; t < DAYS; t++) if (d[t] > 0) nz.push(t);
  const l1 = d[13];
  const l2 = mean(d.slice(12));
  const l3 = mean(d.slice(11));
  const l5 = mean(d.slice(9));
  const l7 = mean(d.slice(7));
  const f7 = mean(d.slice(0, 7));
  const s14 = sum(d);
  const mx = Math.max(...d);
  const md = median(d.filter((x) => x > 0)) || 1;
  let rises = 0;
  for (let t = 8; t < DAYS; t++) if (d[t] > d[t - 1]) rises++;
  const up = rises / 6;
  const slopeAll = olsSlope(nz, nz.map((t) => Math.log(d[t] + 1)));
  const rec = nz.filter((t) => t >= 7);
  const slopeRec = olsSlope(rec, rec.map((t) => Math.log(d[t] + 1)));
  const rec5 = nz.filter((t) => t >= 9);
  const slope5 = olsSlope(rec5, rec5.map((t) => Math.log(d[t] + 1)));
  const need = Math.max(1, BREAKOUT_VISITS - g.visits);
  const favr = g.favorites / Math.max(1, g.visits);
  const ls = Math.log(g.sess + 1);
  const ld = Math.log(g.dsr);
  const lv = Math.log(g.visits + 1);
  const ll1 = Math.log(l1 + 1);
  const lnr = Math.log(need / (l1 + 1));
  const pAll = projectSum(l1, slopeAll, 30);
  const pRec = projectSum(l1, slopeRec, 30);
  const pDamp = projectSum(l1, slopeAll * 0.6, 30);
  const pre3 = median(d.slice(10, 13)) || 1;
  const spikeLast = Math.log((l1 + 1) / (pre3 + 1));
  const spike = Math.log((mx + 1) / md);
  return {
    logL1: ll1, logL1sq: ll1 * ll1,
    logL2: Math.log(l2 + 1), logL3: Math.log(l3 + 1), logL5: Math.log(l5 + 1), logL7: Math.log(l7 + 1),
    logS14: Math.log(s14 + 1),
    logVis: lv, logVissq: lv * lv,
    slopeAll, slopeAllsq: slopeAll * slopeAll, slopeRec, slope5, up,
    logR3: Math.log((l3 + 1) / (mean(d.slice(7, 11)) + 1)),
    logR7: Math.log((l7 + 1) / (f7 + 1)),
    logR1: Math.log((l1 + 1) / (l3 + 1)),
    spike, spikeLast,
    lastVsMed: Math.log((l1 + 1) / (md + 1)),
    favr, favrsq: favr * favr, logFav: Math.log(g.favorites + 1),
    logSess: ls, logSesssq: ls * ls,
    logDsr: ld, logDsrsq: ld * ld,
    nhist: nz.length / DAYS,
    logDrift: Math.log(drift),
    lastShare: l1 / Math.max(1, s14),
    logNeedRate: lnr, logNeedRatesq: lnr * lnr,
    logProjAll: Math.log(pAll + 1), logProjRec: Math.log(pRec + 1),
    logProjDamp: Math.log(pDamp + 1),
    logProjNeedAll: Math.log((pAll + 1) / need),
    logProjNeedRec: Math.log((pRec + 1) / need),
    logProjNeedDamp: Math.log((pDamp + 1) / need),
    xL1slope: ll1 * slopeAll,
    xL1favr: ll1 * favr,
    xSlopeFavr: slopeAll * favr,
    xL1sess: ll1 * ls,
    xNeedFavr: lnr * favr,
    xNeedSess: lnr * ls,
    xL1spike: ll1 * spike,
    xSlopeDsr: slopeAll * ld,
  };
}

function evalTree(node: TreeNode, names: string[], ff: Feats): number {
  let t = node;
  while (Array.isArray(t)) t = ff[names[t[0]]] <= t[1] ? t[2] : t[3];
  return t;
}

function logOdds(ff: Feats): number {
  let z = LIN_INTERCEPT;
  for (let i = 0; i < LIN_NAMES.length; i++) z += LIN_COEF[i] * ff[LIN_NAMES[i]];
  let t = 0;
  for (const tree of TREES) t += TREE_LR * evalTree(tree, TREE_NAMES, ff);
  return z + t;
}

const sigmoid = (z: number): number => 1 / (1 + Math.exp(-z));

// How many breakouts a week of this drift carries: none below the floor, then a power law in the drift.
function expectedBreakouts(drift: number): number {
  const x = drift - 0.92;
  return x <= 0 ? 0 : 46 * Math.pow(x, 0.9);
}

// Shift every game's log odds by one constant so the probabilities sum to the week's expected count.
function shiftToSum(zs: number[], target: number): number {
  let lo = -30, hi = 30;
  for (let it = 0; it < 80; it++) {
    const mid = (lo + hi) / 2;
    let s = 0;
    for (const z of zs) s += sigmoid(z + mid);
    if (s < target) lo = mid; else hi = mid;
  }
  return (lo + hi) / 2;
}

const RANK_WEIGHT = Array.from({ length: MAX_PICKS + 1 }, (_, i) => 1 / Math.log2(i + 2));

// Exact expected score of naming the top `k` games: the picks' hits and the other games' hits are
// independent, so the answer is the sum over the 2^k hit patterns of the picks.
function expectedScore(sorted: number[], others: number[], k: number): number {
  const othersHits = new Array<number>(MAX_PICKS + 1).fill(0);
  othersHits[0] = 1;
  for (const q of others) {
    for (let i = MAX_PICKS; i >= 1; i--) othersHits[i] = othersHits[i] * (1 - q) + othersHits[i - 1] * q;
    othersHits[0] *= 1 - q;
  }
  if (k === 0) return othersHits[0];
  let total = 0;
  for (let mask = 0; mask < 1 << k; mask++) {
    let prob = 1, gain = 0, hits = 0;
    for (let i = 0; i < k; i++) {
      if (mask & (1 << i)) { prob *= sorted[i]; gain += RANK_WEIGHT[i]; hits++; } else prob *= 1 - sorted[i];
    }
    if (prob < 1e-15) continue;
    let e = 0;
    for (let o = 0; o <= MAX_PICKS; o++) {
      if (othersHits[o] < 1e-15) continue;
      const slots = Math.max(k, Math.min(hits + o, MAX_PICKS));
      let ideal = 0;
      for (let i = 0; i < slots; i++) ideal += RANK_WEIGHT[i];
      e += othersHits[o] * (gain / ideal);
    }
    total += prob * e;
  }
  return total;
}

function choosePickCount(probs: number[]): number {
  const sorted = [...probs].sort((a, b) => b - a);
  let best = 0;
  let bestValue = expectedScore(sorted, sorted, 0);
  for (let k = 1; k <= Math.min(MAX_PICKS, sorted.length); k++) {
    const v = expectedScore(sorted, sorted.slice(k), k);
    if (v > bestValue + 1e-12) { bestValue = v; best = k; }
  }
  return best;
}

function rank(snapshotText: string): string[] {
  const parsed: unknown = JSON.parse(snapshotText.charCodeAt(0) === 0xfeff ? snapshotText.slice(1) : snapshotText);
  const list = parsed !== null && typeof parsed === 'object' && Array.isArray((parsed as { games?: unknown }).games)
    ? (parsed as { games: unknown[] }).games
    : [];
  const games = list
    .filter((g): g is Record<string, unknown> => g !== null && typeof g === 'object')
    .map(normalizeGame);
  const eligible = games.filter((g) => g.visits < VISIT_CAP);
  if (eligible.length === 0) return [];
  const drift = platformDrift(games);
  const target = expectedBreakouts(drift);
  if (target <= 0) return [];
  const scored = eligible.map((g) => ({ g, z: logOdds(features(g, drift)) }));
  const shift = shiftToSum(scored.map((x) => x.z), target);
  const ranked = scored
    .map((x) => ({ g: x.g, p: sigmoid(x.z + shift) }))
    .sort((a, b) => b.p - a.p || (a.g.id < b.g.id ? -1 : a.g.id > b.g.id ? 1 : 0));
  return ranked.slice(0, choosePickCount(ranked.map((x) => x.p))).map((x) => x.g.id);
}

function main(): void {
  let inputs: string[] = [];
  try {
    inputs = readdirSync(INPUT_DIR).filter((n) => n.endsWith('.in')).sort();
  } catch {
    inputs = [];
  }
  if (inputs.length > 0) {
    mkdirSync(OUTPUT_DIR, { recursive: true });
    for (const name of inputs) {
      const id = name.slice(0, -3);
      const text = readFileSync(join(INPUT_DIR, name), 'utf8');
      writeFileSync(join(OUTPUT_DIR, `${id}.out`), `${JSON.stringify({ ranked: rank(text) })}\n`);
    }
    return;
  }
  let stdin = '';
  try { stdin = readFileSync(0, 'utf8'); } catch { stdin = ''; }
  const ranked = stdin.trim() ? rank(stdin) : [];
  process.stdout.write(`${JSON.stringify({ ranked })}\n`);
}

// ---- fitted model ---------------------------------------------------------
// Fitted on the twelve practice snapshots: a ridge logistic regression on LIN_NAMES plus 40 boosted
// trees on TREE_NAMES, summed in log odds.

const LIN_NAMES = ["logL1","logL1sq","logL2","logL3","logL5","logL7","logS14","logVis","logVissq","slopeAll","slopeAllsq","slopeRec","slope5","up","logR3","logR7","logR1","spike","spikeLast","lastVsMed","favr","favrsq","logFav","logSess","logSesssq","logDsr","logDsrsq","nhist","lastShare","logNeedRate","logNeedRatesq","logProjAll","logProjRec","logProjDamp","logProjNeedAll","logProjNeedRec","logProjNeedDamp"];
const LIN_COEF = [0.47864,0.01392,0.18983,0.62439,-0.21927,-0.79266,-1.35422,0.47424,-0.06213,-5.83915,-5.73542,-2.7555,-6.21238,2.91957,-0.16597,-0.16876,-3.34669,-2.57719,-0.31771,1.98693,25.3002,-166.97333,0.89049,1.07158,-0.04799,-0.07279,-0.02655,4.19177,9.73917,-0.30289,-0.04231,0.56356,-0.15071,0.29471,0.50061,-0.18361,0.20075];
const LIN_INTERCEPT = -10.20267;
const TREE_NAMES = ["logL1","logL1sq","logL2","logL3","logL5","logL7","logS14","logVis","logVissq","slopeAll","slopeAllsq","slopeRec","slope5","up","logR3","logR7","logR1","spike","spikeLast","lastVsMed","favr","favrsq","logFav","logSess","logSesssq","logDsr","logDsrsq","nhist","lastShare","logNeedRate","logNeedRatesq","logProjAll","logProjRec","logProjDamp","logProjNeedAll","logProjNeedRec","logProjNeedDamp","xL1slope","xL1favr","xSlopeFavr","xL1sess","xNeedFavr","xNeedSess","xL1spike","xSlopeDsr"];
const TREE_LR = 0.1;
const TREES: TreeNode[] = [
  [31,11.94436,[16,0.39824,[38,0.56019,[22,7.0076,-1.97987,-1.81609],[14,0.25738,-1.82353,-1.31034]],[38,0.334,[2,4.80811,-1.72414,-1.73333],-1]],[13,0.5,[17,1.17499,[23,2.96011,-1.68627,-0.66667],[16,-0.0274,-1.9,-1.72414]],[22,4.83628,-1.64444,[39,0.00984,-0.7619,0.73171]]]],
  [36,-0.55634,[29,4.83534,[10,0.00013,-0.56803,[7,8.62927,-1.31148,-1.59688]],[15,5.4608,[38,0.45207,-1.65723,-1.5575],[5,5.78383,-1.29178,-1.47009]]],[43,14.10402,[44,0.5692,[22,5.51745,-1.35247,-0.34196],0.48475],[14,0.16705,-1.44433,[42,13.13378,-1.64875,-1.44752]]]],
  [34,0.47275,[14,4.84156,[23,3.054,[15,5.4608,-1.46904,-1.35095],[42,19.7662,-1.22579,-1.44501]],[38,0.334,[36,-2.87684,-1.26048,-1.38859],-0.74072]],[13,0.5,[17,1.17499,[23,2.96011,-1.25883,-0.33261],[23,2.17475,-1.27123,-1.43675]],[22,4.83628,-1.24142,[39,0.00984,-0.49918,0.64518]]]],
  [31,11.94436,[16,0.39824,[38,0.56019,[22,7.0076,-1.34102,-1.19176],[17,0.36181,-0.80762,-1.28076]],[38,0.334,[35,-2.1366,-1.14862,-1.19444],-0.46504]],[43,14.10402,[22,5.75257,[0,6.57088,-1.09974,-0.30663],0.74434],[12,0.14185,-1.15592,[28,0.13468,-1.15071,-1.3499]]]],
  [34,0.47275,[14,4.84156,[10,0.00024,[33,9.68346,-1.21284,-0.63876],[15,5.4608,-1.26241,-1.12764]],[38,0.334,[36,-2.87684,-1.04999,-1.16273],-0.50469]],[43,14.10402,[22,5.51745,[37,1.05058,-1.16393,-0.44951],[22,6.03069,0.08569,0.68404]],[14,-0.04852,-1.06825,[33,11.8151,-1.06728,-1.24011]]]],
  [36,-0.55634,[29,4.83534,[10,0.00013,0.00077,[16,-0.12928,-0.82217,-1.14228]],[2,6.20758,[38,0.45207,-1.19372,-1.03587],[23,2.17475,-0.57269,-1.13096]]],[13,0.5,[17,1.17499,[23,2.96011,-1.02238,-0.26393],[23,2.31254,-0.98809,-1.16669]],[39,0.00984,[18,0.31463,-0.07887,-0.84803],0.56511]]],
  [31,11.94436,[16,0.39824,[38,0.56019,[22,7.0076,-1.13802,-0.93266],[17,0.36181,-0.47607,-1.05388]],[38,0.334,[29,6.09967,-0.97992,-0.91004],-0.14348]],[43,14.10402,[22,4.83628,[23,2.71469,-1.07184,-0.34249],[13,0.5,-0.51453,0.52168]],[12,0.14185,-0.92852,[42,13.13378,-1.11555,-0.91676]]]],
  [29,4.83534,[13,0.5,[7,7.71691,-0.03202,[39,0.00595,-1.02061,-0.47627]],[10,0.01044,-0.59088,0.49374]],[39,0.00984,[23,2.8792,[3,6.20523,-1.12748,-0.88538],[25,1.38629,-0.57623,-1.02652]],[42,16.68187,-0.01033,[25,3.29584,-1.15343,-0.65025]]]],
  [31,11.94436,[14,4.84156,[10,0.00024,[22,7.0076,-0.99112,-0.25631],[23,3.054,-1.09247,-0.96063]],[38,0.334,[36,-2.87684,-0.793,-0.95848],-0.10086]],[43,14.10402,[29,4.83534,[25,2.19722,-0.37913,0.77366],[38,0.2616,-1.05669,-0.23628]],[38,0.21006,-0.8221,[28,0.1122,-0.83841,-1.05156]]]],
  [31,11.94436,[16,0.39824,[38,0.56019,[22,7.0076,-1.03292,-0.74386],[17,0.36181,-0.21808,-0.91639]],[38,0.334,[2,4.80811,-0.74958,-0.83952],0.07665]],[43,14.10402,[22,5.51745,[37,1.05058,-0.90261,-0.16023],[41,0.33565,0.68892,0.04911]],[38,0.21006,-0.77837,[28,0.1122,-0.79307,-0.99993]]]],
  [29,4.83534,[7,8.85609,[15,5.4608,0.66763,[43,0.7666,-0.78605,-0.06225]],[13,0.5,[39,0.00595,-0.97794,-0.55475],[18,0.31463,0.24163,-0.72099]]],[39,0.00984,[23,2.8792,[3,6.20523,-1.05431,-0.6921],[25,2.56495,-0.48381,-0.93037]],[0,5.5835,-1.01183,0.03094]]],
  [40,15.48208,[33,11.8151,[15,5.4608,[7,9.90618,-1.00334,-0.69106],-0.51512],-0.26449],[13,0.5,[10,0.00001,0.30922,[32,12.08103,-0.91466,-0.47002]],[44,0.5692,[6,8.44096,-0.49226,0.17521],0.63866]]],
  [40,15.48208,[3,6.20523,[10,0.00013,[39,-0.00043,-0.04223,-0.93149],[23,3.054,-1.0331,-0.79793]],[39,0.00242,[15,0.28474,-0.18591,-0.93875],0.1272]],[13,0.5,[10,0.00001,0.25308,[32,12.08103,-0.86949,-0.40749]],[44,0.5692,[19,0.40547,0.38469,-0.33701],0.53949]]],
  [40,15.48208,[2,6.20758,[10,0.00013,[39,-0.00043,-0.03679,-0.89704],[23,3.054,-1.01984,-0.7571]],[39,0.00242,[15,0.28474,-0.14581,-0.91111],0.17792]],[14,-0.00458,[33,8.25165,-0.54688,[39,-0.00559,-0.56136,-0.92287]],[43,14.10402,[4,5.06639,-0.77465,0.10204],[18,-0.25131,-0.66455,-0.90757]]]],
  [40,15.48208,[3,6.20523,[10,0.00013,[19,-0.18232,-0.00852,-0.87445],[23,3.054,-1.0065,-0.71554]],[41,0.13493,[44,0.3898,-0.8405,-0.29579],[13,0.33333,-0.58776,0.64075]]],[14,-0.00458,[33,8.25165,-0.51824,[39,-0.00559,-0.53186,-0.89011]],[43,14.10402,[34,0.47275,-0.32417,0.25253],[18,-0.25131,-0.62962,-0.86248]]]],
  [0,5.5835,[17,0.19189,[6,6.93342,[36,-2.87684,-0.78189,-0.10723],0.57092],[2,5.6058,[10,0.00001,-0.4234,-0.95936],-0.16896]],[39,0.00595,[10,0.00024,[16,0.05752,-0.71299,0.46755],[18,-0.08951,-0.32864,-0.88044]],[43,14.10402,[44,0.5692,0.01138,1.00572],[7,9.63809,-0.77876,-0.59988]]]],
  [29,4.83534,[43,14.10402,[44,0.17208,[10,0.00013,0.51127,-0.74005],[37,0.73523,-0.44222,0.77431]],[31,13.40378,-0.56861,-0.78129]],[38,0.2616,[15,5.4608,[7,9.90618,-0.97136,-0.26251],-0.09061],[36,-0.55634,[23,2.8792,-0.93228,-0.36869],[14,2.03001,0.21012,-0.51996]]]],
  [25,4.09434,[9,-0.01145,[38,0.56019,[5,3.18989,-0.3117,-0.95021],0.09055],[22,3.73767,[41,0.50792,-0.89832,-0.05325],[9,0.0338,0.45698,-0.14968]]],[22,2.56495,-0.34622,[44,-0.20595,-0.3904,[19,-0.35493,-0.32647,-0.97885]]]],
  [28,0.07171,[41,0.59003,[14,0.16705,[16,0.12405,-0.96215,-0.34852],-0.33725],[19,-0.35493,0.3158,[23,2.80336,-0.32534,-0.70186]]],[5,4.47082,[38,0.45207,[19,-0.06454,-0.29754,-0.92545],-0.29141],[43,14.10402,[41,0.13493,-0.591,0.13451],[42,14.00903,-0.79594,-0.49031]]]],
  [25,4.09434,[9,-0.01145,[38,0.56019,[37,-0.06625,-0.92254,-0.26169],0.09291],[23,2.96011,[44,-0.016,1.09686,-0.35017],[16,-0.06078,-0.56262,0.47383]]],[22,2.56495,-0.29221,[7,6.43133,-0.32855,[44,-0.20595,-0.34124,-0.95033]]]],
  [28,0.07171,[41,0.59003,[16,0.12405,[16,0.08561,-0.9343,-0.30252],-0.29936],[19,-0.35493,0.33114,[33,5.23105,-0.28183,-0.64106]]],[5,4.47082,[38,0.45207,[19,-0.06454,-0.25121,-0.89511],-0.26465],[10,0.00024,[14,0.10178,1.3049,-0.05869],[34,0.47275,-0.50117,0.06099]]]],
  [25,4.09434,[9,-0.01145,[14,4.84156,[40,6.15035,-0.21311,-0.89044],[43,0.91998,-0.48459,0.73243]],[22,3.73767,[41,0.50792,-0.81403,0.06804],[11,-0.01036,0.84276,-0.02205]]],[22,2.56495,-0.24509,[7,6.43133,-0.2859,[19,-0.35493,-0.29185,-0.92296]]]],
  [28,0.07171,[41,0.59003,[14,0.16705,[16,0.12405,-0.90733,-0.25232],-0.241],[17,0.32742,0.34527,[25,5.62402,-0.58723,-0.22837]]],[5,4.47082,[38,0.45207,[14,-0.09579,-0.21556,-0.85361],-0.23828],[43,14.10402,[18,-0.08951,0.82489,-0.04326],[38,0.2616,-0.39678,-0.70305]]]],
  [25,4.09434,[9,-0.01145,[38,0.56019,[25,3.68888,-0.86468,-0.16118],0.18226],[23,2.80336,[22,4.02535,-0.84799,-0.06794],[9,0.0338,0.71925,0.0036]]],[22,2.56495,-0.20772,[22,3.29584,-0.233,[22,3.73767,-0.2359,-0.89043]]]],
  [40,10.29512,[14,-0.49357,-0.18217,[28,0.03648,-0.11868,[14,-0.30191,-0.17157,-0.88296]]],[28,0.07171,[43,1.18996,0.25929,[25,5.62402,-0.84217,-0.16114]],[18,-0.08951,[18,-0.25131,-0.69685,1.30442],[44,0.5692,-0.22446,0.59012]]]],
  [25,4.09434,[9,-0.01145,[38,0.56019,[25,3.68888,-0.83109,-0.14011],0.17401],[20,0.10376,[20,0.04692,-0.24691,0.29141],[17,0.36181,0.13601,-0.91362]]],[22,2.56495,-0.17423,[11,-0.14273,-0.19024,[14,-0.49357,-0.14309,-0.857]]]],
  [40,10.29512,[37,-0.58417,-0.14299,[37,-0.39679,-0.12525,[15,-0.47603,-0.11002,-0.84397]]],[14,-0.15221,[33,6.85307,-0.13083,[25,5.25227,-0.74695,-0.12877]],[25,4.09434,[14,0.04406,0.61839,-0.03998],[15,-0.16683,-0.12412,-0.68171]]]],
  [29,4.83534,[2,6.97541,[14,0.39437,[36,-1.23121,0.33834,-0.55726],[15,5.4608,0.87677,0.05329]],[13,0.33333,[11,-0.06941,-0.30376,-0.82591],[23,2.80336,-0.30625,0.48696]]],[20,0.07651,[42,10.84087,[38,0.16359,-0.5362,0.89126],[10,0.02261,-0.76478,-0.16428]],[23,3.33577,[6,6.68586,-0.38632,0.37397],[25,3.46574,-0.69232,-0.21023]]]],
  [25,4.09434,[44,0.5692,[25,3.68888,[29,4.83534,0.06404,-0.41713],[31,10.04417,1.27183,-0.60401]],[40,16.58598,-0.11118,0.80005]],[22,2.56495,-0.12886,[22,3.29584,-0.13068,[38,0.05999,-0.12911,-0.7964]]]],
  [40,10.29512,[22,6.28972,[22,6.03069,[18,-0.51083,-0.10306,-0.79118],-0.11852],-0.11124],[28,0.07171,[43,1.18996,0.27462,[25,5.62402,-0.76741,-0.10299]],[18,-0.08951,[18,-0.25131,-0.618,1.03819],[44,0.5692,-0.14908,0.45891]]]],
  [40,10.29512,[37,-0.58417,-0.10785,[37,-0.39679,-0.09442,[15,-0.47603,-0.07816,-0.7643]]],[14,-0.15221,[12,-0.01823,[33,6.85307,-0.1001,-0.65985],-0.09469],[14,-0.09579,[40,13.59512,1.20497,-0.32913],[20,0.04692,-0.31253,0.09072]]]],
  [25,4.09434,[39,-0.0008,[16,-0.17474,[16,-0.23349,-0.37501,0.71829],[35,-5.73409,-0.08312,-0.78132]],[39,-0.00043,[23,2.43361,-0.11976,1.05527],[23,2.96011,-0.19626,0.31171]]],[22,2.56495,-0.09562,[44,-0.20595,-0.09645,[19,-0.35493,-0.07938,-0.74321]]]],
  [28,0.07171,[19,-0.35493,[43,1.18996,0.54997,[12,-0.04901,-0.40495,-0.06773]],[15,-0.47603,-0.07176,[20,0.01646,-0.08739,-0.75762]]],[5,4.47082,[7,5.82895,[2,4.56954,-0.42177,0.47033],[23,1.60944,-0.06116,-0.74795]],[31,8.54085,[44,-0.07363,-0.11064,1.31868],[13,0.33333,-0.33002,0.12049]]]],
  [40,10.29512,[22,6.28972,[20,0.10376,[20,0.08649,-0.70563,-0.05513],-0.08498],-0.07994],[43,14.10402,[36,0.41074,[17,0.4361,0.13018,-0.3787],[25,1.09861,-0.32516,0.69834]],[28,0.0461,-0.09673,[25,4.8828,-0.61047,-0.1572]]]],
  [25,4.09434,[38,0.14117,[25,3.46574,[2,3.27714,-0.05874,-0.7216],[16,0.05752,-0.20248,0.37499]],[20,0.10376,[9,-0.01145,-0.49886,0.18967],[16,0.05752,0.36917,-0.78971]]],[22,2.56495,-0.07413,[22,3.29584,-0.06717,[22,3.73767,-0.0654,-0.68476]]]],
  [25,4.09434,[29,4.83534,[4,6.85857,[41,0.37565,0.50806,-0.15131],[44,0.17208,-0.77346,0.14999]],[25,3.68888,[23,3.16548,-0.09521,-0.86072],[22,5.31321,-0.59754,1.02968]]],[11,-0.14273,-0.06729,[14,-0.49357,-0.05011,[12,-0.11809,-0.04764,-0.65908]]]],
  [23,2.80336,[2,5.89853,[10,0.00001,[17,0.32742,-0.30527,0.7756],[6,8.74942,-0.84104,-0.06194]],[4,6.85857,[41,0.13493,-0.43199,0.36113],[25,3.29584,-0.72001,-0.19663]]],[6,7.47307,[17,0.4361,[6,6.68586,-0.26653,1.15467],[23,2.8792,0.19539,-0.72275]],[13,0.33333,[38,0.23154,0.41184,-0.88588],[39,0.00084,-0.66098,0.31828]]]],
  [28,0.07171,[19,-0.35493,[43,1.18996,0.46139,[22,4.30407,-0.04306,-0.3233]],[15,-0.47603,-0.04964,[44,-0.20595,-0.05716,-0.68338]]],[43,1.18996,[13,0.16667,[38,0.2616,-0.53608,0.68275],[23,3.054,-0.87426,-0.09017]],[25,1.38629,[3,6.50976,1.09348,0.03962],[22,5.75257,-0.30604,0.26247]]]],
  [25,4.09434,[44,0.5692,[10,0.00024,[4,5.56682,0.53071,-0.15866],[18,-0.08951,0.3384,-0.29831]],[40,16.58598,-0.04189,0.61221]],[22,2.56495,-0.0501,[7,6.43133,-0.04708,[7,6.82437,-0.04216,-0.60604]]]],
  [28,0.07171,[41,0.59003,[16,0.12405,[25,5.97126,-0.65212,-0.05219],-0.04907],[20,0.08649,[37,-0.03654,-0.03779,0.456],[3,2.66259,-0.03965,-0.31381]]],[5,4.47082,[6,5.62762,[4,3.66356,-0.39834,0.60506],[40,7.29549,-0.03541,-0.67762]],[31,8.54085,[43,1.37416,-0.20749,1.07929],[13,0.33333,-0.30444,0.10171]]]],
];

main();
