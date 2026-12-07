const percent = value => `${(100 * value).toFixed(1)}%`;
const count = new Intl.NumberFormat('en-US');
const number = new Intl.NumberFormat('en-US', {maximumFractionDigits: 2});
const colors = ['#1e5b99', '#a94718'];
const baseline = {value: 100 * 14 / 30, label: 'Frozen FMP · 30 episodes', color: '#5d6774', dashed: true};
const charts = {
  success: {title: 'Evaluation success rate', metrics: ['success_rate'], percent: true, baseline, height: 285},
  share: {title: 'FMP actions selected by Q2RL', metrics: ['bc_actions'], percent: true},
  length: {title: 'Mean episode length in steps', metrics: ['average_traj_length']},
  q: {title: 'Q scores during evaluation', metrics: ['rl_q', 'bc_q'], labels: ['RL Q', 'FMP value']},
  return: {title: 'Mean evaluation return', metrics: ['average_return']},
  warmup: {title: 'Q warmup critic loss, symmetric log scale', metrics: ['critic_loss'], warmup: true},
};

for (const host of document.querySelectorAll('[data-chart]')) {
  const config = charts[host.dataset.chart];
  const rows = config.warmup ? statistics.warmup : statistics.evaluations;
  const stepKey = config.warmup ? 'warmup_updates' : 'online_steps';
  const scale = config.percent ? 100 : 1;
  const lines = config.metrics.map((key, index) => ({
    color: colors[index], dashed: index > 0, band: true,
    label: config.labels ? `${config.labels[index]} mean ± 1 SD` : 'Mean ± 1 SD',
    points: rows.map(row => [row[stepKey], row[`${key}_mean`] * scale, row[`${key}_sample_sd`] * scale]),
  }));
  const legend = document.createElement('div');
  legend.className = 'legend';
  for (const entry of config.baseline ? [...lines, config.baseline] : lines) {
    const item = document.createElement('span');
    item.className = 'legend-item';
    const swatch = document.createElement('i');
    swatch.className = ['swatch', entry.dashed && 'dashed', entry.band && 'band'].filter(Boolean).join(' ');
    swatch.style.setProperty('--line-color', entry.color);
    if (entry.band) swatch.style.setProperty('--band-color', `${entry.color}33`);
    swatch.setAttribute('aria-hidden', 'true');
    item.append(swatch, entry.label);
    legend.append(item);
  }
  const canvas = document.createElement('canvas');
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', `${config.title}, mean and sample standard deviation across three seeds`);
  host.append(legend, canvas);
  drawChart(canvas, config, lines);
  new ResizeObserver(() => drawChart(canvas, config, lines)).observe(canvas);
}

function drawChart(canvas, config, lines) {
  const width = Math.floor(canvas.getBoundingClientRect().width);
  if (!width) return;
  const height = config.height ?? 217;
  const pixelRatio = window.devicePixelRatio || 1;
  canvas.style.height = `${height}px`;
  canvas.width = Math.round(width * pixelRatio);
  canvas.height = Math.round(height * pixelRatio);
  const ctx = canvas.getContext('2d');
  ctx.scale(pixelRatio, pixelRatio);

  const top = 13, left = 49, right = width - 21, bottom = height - 51;
  const values = lines.flatMap(line => line.points.flatMap(([, mean, sd]) => [mean - sd, mean + sd]));
  const low = Math.min(...values), high = Math.max(...values);
  const xMax = config.warmup ? 20000 : 500000;
  const paddedRange = (high - low) || 1;
  const magnitude = 10 ** Math.floor(Math.log10(paddedRange / 4));
  const increment = [1, 2, 2.5, 5, 10].find(value => value * magnitude >= paddedRange / 4) * magnitude;
  let yMin = config.percent ? Math.min(0, low) : Math.floor(low / increment) * increment;
  let yMax = config.percent ? Math.max(100, high) : Math.max(yMin + increment, Math.ceil(high / increment) * increment);
  if (config.warmup) {
    yMin = Math.min(-1, low);
    yMax = Math.max(10000, high);
  }
  const yTick = config.percent ? 25 : increment;
  const x = step => left + step / xMax * (right - left);
  const ordinate = value => config.warmup && Math.abs(value) > 1
    ? Math.sign(value) * (1 + Math.log10(Math.abs(value))) : value;
  const lowY = ordinate(yMin), highY = ordinate(yMax);
  const y = value => top + (highY - ordinate(value)) / (highY - lowY) * (bottom - top);

  ctx.font = '12px system-ui, sans-serif';
  ctx.fillStyle = '#4a5b6d';
  ctx.strokeStyle = '#dce4ec';
  ctx.textAlign = 'right';
  const firstTick = config.percent ? Math.ceil(yMin / yTick) * yTick : yMin;
  const yTickCount = Math.floor((yMax - firstTick) / yTick + 1e-9);
  const ticks = config.warmup ? [-1, 0, 1, 10, 100, 1000, 10000]
    : Array.from({length: yTickCount + 1}, (_, index) => firstTick + index * yTick);
  for (const value of ticks) {
    const position = y(value);
    ctx.beginPath();
    ctx.moveTo(left, position);
    ctx.lineTo(right, position);
    ctx.stroke();
    const label = number.format(Math.abs(value) < 1e-12 ? 0 : value);
    ctx.fillText(config.percent ? `${label}%` : label, left - 8, position + 4);
  }
  ctx.textAlign = 'center';
  const xTickCount = width < 340 ? 4 : 5;
  for (let i = 0; i <= xTickCount; i++) {
    const step = i * xMax / xTickCount;
    ctx.fillText(step ? `${step / 1000}k` : '0', x(step), bottom + 21);
  }
  ctx.fillText(config.warmup ? 'Q warmup updates' : 'Online environment steps', (left + right) / 2, height - 7);

  for (const line of lines) {
    const points = line.points;
    const [firstStep, firstMean, firstSD] = points[0];
    ctx.fillStyle = `${line.color}33`;
    ctx.beginPath();
    ctx.moveTo(x(firstStep), y(firstMean + firstSD));
    for (const [step, mean, sd] of points.slice(1)) ctx.lineTo(x(step), y(mean + sd));
    for (let i = points.length - 1; i >= 0; i--) {
      const [step, mean, sd] = points[i];
      ctx.lineTo(x(step), y(mean - sd));
    }
    ctx.closePath();
    ctx.fill();
  }
  if (config.baseline) {
    ctx.strokeStyle = config.baseline.color;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(left, y(config.baseline.value));
    ctx.lineTo(right, y(config.baseline.value));
    ctx.stroke();
    ctx.setLineDash([]);
  }
  for (const line of lines) {
    ctx.strokeStyle = ctx.fillStyle = line.color;
    ctx.lineWidth = 2;
    ctx.setLineDash(line.dashed ? [5, 4] : []);
    ctx.beginPath();
    const [firstStep, firstMean] = line.points[0];
    ctx.moveTo(x(firstStep), y(firstMean));
    for (const [step, mean] of line.points.slice(1)) ctx.lineTo(x(step), y(mean));
    ctx.stroke();
    ctx.setLineDash([]);
    for (const [step, value] of line.points) {
      if (line.dashed) {
        ctx.strokeRect(x(step) - 2.6, y(value) - 2.6, 5.2, 5.2);
      } else {
        ctx.beginPath();
        ctx.arc(x(step), y(value), 2.6, 0, 2 * Math.PI);
        ctx.fill();
      }
    }
  }
}

const filter = document.querySelector('#seed-filter');
const evaluations = series.flatMap(group => group.evaluations.map(point => ({...point, seed: group.seed.split(' ')[1]})));
evaluations.sort((a, b) => a.online_steps - b.online_steps || Number(a.seed) - Number(b.seed));
function renderTable() {
  const body = document.querySelector('#evaluation-rows');
  const rows = document.createDocumentFragment();
  for (const point of evaluations) {
    if (filter.value !== 'all' && filter.value !== point.seed) continue;
    const metrics = point.metrics;
    const successes = Math.round(point.episodes * metrics.success_rate);
    const values = [count.format(point.online_steps), point.seed,
      `${percent(metrics.success_rate)} (${successes}/${point.episodes})`,
      percent(metrics.bc_actions), number.format(metrics.average_return),
      number.format(metrics.average_traj_length), number.format(metrics.rl_q), number.format(metrics.bc_q)];
    const row = document.createElement('tr');
    for (const value of values) row.insertCell().textContent = value;
    rows.append(row);
  }
  body.replaceChildren(rows);
}
filter.addEventListener('change', renderTable);
renderTable();
