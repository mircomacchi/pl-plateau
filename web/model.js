// Same formula as src/pl_plateau/model.py: design() and within().
const clip = (x, lo, hi) => Math.min(Math.max(x, lo), hi);

function dots(sex, bodyweight, total) {
  const c = sex === "M" ? [-307.75076, 24.0900756, -0.1918759221, 0.0007391293, -0.000001093]
                        : [-57.96288, 13.6175032, -0.1126655495, 0.0005158568, -0.0000010706];
  const b = clip(bodyweight, 40, sex === "M" ? 210 : 150);
  return 500 * total / c.reduce((sum, v, i) => sum + v * b ** i, 0);
}

function features(p) {
  const k = clip(p.stall, 0, 10), below = -p.lastVsBest, gap = Math.log(clip(p.gapMonths, 0.5, 60));
  const known = p.age !== null, age = clip(known ? p.age : 26, 13, 80);
  const d = (clip(p.bestDots, 100, 650) - 350) / 100, male = p.sex === "M" ? 1 : 0;
  const over = (x, y) => Math.max(x - y, 0);
  return {
    stall_1: +(k >= 1), stall_2: +(k >= 2), stall_3: +(k >= 3), stall_more: over(k, 3),
    log_stall_months: Math.log1p(clip(p.stallMonths, 0, 120)),
    below_5: clip(below, 0, 5), below_5_15: clip(below - 5, 0, 10), below_15: clip(below - 15, 0, 15),
    last_bomb: +p.lastBomb, log_gap: gap, log_gap_sq: gap ** 2, long_gap: over(gap, Math.log(12)),
    age_missing: +!known, age: age - 13, age_h18: over(age, 18), age_h23: over(age, 23), age_h30: over(age, 30),
    age_h40: over(age, 40), age_h55: over(age, 55),
    log_years: Math.log1p(clip(p.years, 0, 30)), log_meets: Math.log(clip(p.meets, 1, 60)),
    dots: d, dots_sq: d ** 2, male: male, male_dots: male * d,
  };
}

function within(models, p) {
  const x = features(p);
  let miss = 1;
  return models.map((m) => {
    const z = Object.entries(m.coef).reduce((sum, [name, c]) => sum + c * x[name], m.intercept);
    miss *= 1 - 1 / (1 + Math.exp(-z));
    return 1 - miss;
  });
}
