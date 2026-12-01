const percent = value => `${(100 * value).toFixed(1)}%`;
const count = new Intl.NumberFormat('en-US');
const number = new Intl.NumberFormat('en-US', {maximumFractionDigits: 2});
const seedColors = ['#1e5b99', '#a94718'];
const baseline = {value: 50, label: 'Frozen FMP · 100 episodes', color: '#5d6774', dashed: true};
const charts = {
  success: {title: 'Evaluation success rate', metrics: ['success_rate'], percent: true, baseline, height: 285},
  share: {title: 'FMP actions selected by Q2RL', metrics: ['bc_actions'], percent: true},
  length: {title: 'Mean episode length in steps', metrics: ['average_traj_length']},
  q: {title: 'Q scores during evaluation', metrics: ['rl_q', 'bc_q'], labels: ['RL Q', 'FMP value']},
  return: {title: 'Mean evaluation return', metrics: ['average_return']},
  warmup: {title: 'Q warmup critic loss', metrics: ['critic_loss'], warmup: true},
};

for (const host of document.querySelectorAll('[data-chart]')) {
  const config = charts[host.dataset.chart];
  const lines = series.flatMap((group, seedIndex) => config.metrics.map((key, metricIndex) => ({
    color: seedColors[seedIndex],
    dashed: config.labels ? metricIndex === 1 : seedIndex === 1,
    label: config.labels ? `${group.seed} · ${config.labels[metricIndex]}` : group.seed,
    points: (config.warmup ? group.warmup : group.evaluations).map(point => {
      const value = point.metrics[key];
      return [point[config.warmup ? 'warmup_updates' : 'online_steps'],
        Number.isFinite(value) ? value * (config.percent ? 100 : 1) : null];
    }),
  })));
  const legend = document.createElement('div');
  legend.className = 'legend';
  for (const entry of config.baseline ? [...lines, config.baseline] : lines) {
    const item = document.createElement('span');
    item.className = 'legend-item';
    const swatch = document.createElement('i');
    swatch.className = entry.dashed ? 'swatch dashed' : 'swatch';
    swatch.style.setProperty('--line-color', entry.color);
    swatch.setAttribute('aria-hidden', 'true');
    item.append(swatch, entry.label);
    legend.append(item);
  }
  const canvas = document.createElement('canvas');
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', config.title);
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
  const values = lines.flatMap(line => line.points.map(point => point[1])).filter(Number.isFinite);
  const low = Math.min(...values), high = Math.max(...values);
  const xMax = config.warmup ? 20000 : 500000;
  const paddedRange = (high - low) || 1;
  const magnitude = 10 ** Math.floor(Math.log10(paddedRange / 4));
  const increment = [1, 2, 2.5, 5, 10].find(value => value * magnitude >= paddedRange / 4) * magnitude;
  const yMin = config.percent ? 0 : Math.floor(low / increment) * increment;
  const yMax = config.percent ? 100 : Math.max(yMin + increment, Math.ceil(high / increment) * increment);
  const yTick = config.percent ? 25 : increment;
  const x = step => left + step / xMax * (right - left);
  const y = value => top + (yMax - value) / (yMax - yMin) * (bottom - top);

  ctx.font = '12px system-ui, sans-serif';
  ctx.fillStyle = '#4a5b6d';
  ctx.strokeStyle = '#dce4ec';
  ctx.textAlign = 'right';
  const yTickCount = Math.round((yMax - yMin) / yTick);
  for (let i = 0; i <= yTickCount; i++) {
    const value = yMin + i * yTick;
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

  if (config.baseline) {
    ctx.strokeStyle = config.baseline.color;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(left, y(config.baseline.value));
    ctx.lineTo(right, y(config.baseline.value));
    ctx.stroke();
  }
  for (const line of lines) {
    ctx.strokeStyle = ctx.fillStyle = line.color;
    ctx.lineWidth = 2;
    ctx.setLineDash(line.dashed ? [5, 4] : []);
    ctx.beginPath();
    let connected = false;
    for (const [step, value] of line.points) {
      if (value === null) { connected = false; continue; }
      if (connected) ctx.lineTo(x(step), y(value)); else ctx.moveTo(x(step), y(value));
      connected = true;
    }
    ctx.stroke();
    ctx.setLineDash([]);
    for (const [step, value] of line.points) {
      if (value === null) continue;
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
      percent(metrics.bc_actions), number.format(metrics.average_traj_length),
      number.format(metrics.average_return), number.format(metrics.rl_q), number.format(metrics.bc_q)];
    const row = document.createElement('tr');
    for (const value of values) row.insertCell().textContent = value;
    rows.append(row);
  }
  body.replaceChildren(rows);
}
filter.addEventListener('change', renderTable);
renderTable();
