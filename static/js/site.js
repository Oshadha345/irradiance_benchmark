const header = document.querySelector('.site-header');
const navToggle = document.querySelector('.nav-toggle');
const navLinks = document.querySelector('.nav-links');

window.addEventListener('scroll', () => {
  header.classList.toggle('scrolled', window.scrollY > 18);
}, { passive: true });

navToggle.addEventListener('click', () => {
  const open = navLinks.classList.toggle('open');
  navToggle.setAttribute('aria-expanded', String(open));
});

navLinks.addEventListener('click', (event) => {
  if (event.target.matches('a')) {
    navLinks.classList.remove('open');
    navToggle.setAttribute('aria-expanded', 'false');
  }
});

const observer = new IntersectionObserver((entries) => {
  entries.forEach((entry) => {
    if (entry.isIntersecting) {
      entry.target.classList.add('visible');
      observer.unobserve(entry.target);
    }
  });
}, { threshold: 0.08 });

document.querySelectorAll('.reveal').forEach((element) => observer.observe(element));

const table = document.querySelector('.results-table');
const updateRanks = (dataset) => {
  table.querySelectorAll('tbody tr').forEach((row) => {
    row.classList.remove('rank-1', 'rank-2', 'rank-3');
    const rank = row.dataset[`rank${dataset[0].toUpperCase()}${dataset.slice(1)}`];
    if (rank) row.classList.add(`rank-${rank}`);
  });
};

updateRanks('folsom');
document.querySelectorAll('[data-dataset]').forEach((button) => {
  button.addEventListener('click', () => {
    const dataset = button.dataset.dataset;
    document.querySelectorAll('[data-dataset]').forEach((item) => item.classList.toggle('active', item === button));
    table.dataset.dataset = dataset;
    table.querySelectorAll('[data-folsom]').forEach((cell) => {
      cell.textContent = cell.dataset[dataset];
    });
    updateRanks(dataset);
  });
});

const paretoData = [
  { family: 'ConvNeXt', color: '#245b9e', points: [['T', 561.5, 66.251], ['S', 338.7, 66.492], ['B', 220.9, 66.847], ['L', 125.3, 67.033]] },
  { family: 'Swin', color: '#0f7890', points: [['T', 471.5, 66.453], ['S', 258.7, 66.519], ['B', 195.5, 65.501]] },
  { family: 'VMamba', color: '#d98b12', points: [['T', 222.9, 66.913], ['S', 168.5, 65.388], ['B', 135.9, 66.206]] },
  { family: 'Spatial Mamba', color: '#c4573a', points: [['T', 187.5, 68.069], ['S', 89.3, 65.994], ['B', 39.6, 66.387]] },
  { family: 'MambaVision', color: '#747d89', points: [['T', 420.3, 67.264], ['T2', 236.3, 66.043], ['S', 395.8, 67.910], ['B', 256.5, 66.479], ['L', 127.8, 66.564]] },
];

const svg = document.getElementById('pareto-chart');
const tooltip = document.getElementById('chart-tooltip');
const legend = document.getElementById('chart-legend');
const ns = 'http://www.w3.org/2000/svg';
const bounds = { left: 72, right: 800, top: 24, bottom: 365 };
const xTicks = [40, 60, 100, 150, 200, 300, 450, 600];
const yTicks = [65.5, 66, 66.5, 67, 67.5, 68];
const xScale = (value) => bounds.left + ((Math.log10(value) - Math.log10(35)) / (Math.log10(680) - Math.log10(35))) * (bounds.right - bounds.left);
const yScale = (value) => bounds.top + ((value - 65.1) / (68.4 - 65.1)) * (bounds.bottom - bounds.top);
const addSvg = (name, attrs, text = '') => {
  const element = document.createElementNS(ns, name);
  Object.entries(attrs).forEach(([key, value]) => element.setAttribute(key, value));
  if (text) element.textContent = text;
  svg.appendChild(element);
  return element;
};

xTicks.forEach((tick) => {
  const x = xScale(tick);
  addSvg('line', { x1: x, x2: x, y1: bounds.top, y2: bounds.bottom, class: 'chart-grid' });
  addSvg('text', { x, y: bounds.bottom + 22, class: 'chart-label', 'text-anchor': 'middle' }, tick);
});
yTicks.forEach((tick) => {
  const y = yScale(tick);
  addSvg('line', { x1: bounds.left, x2: bounds.right, y1: y, y2: y, class: 'chart-grid' });
  addSvg('text', { x: bounds.left - 12, y: y + 4, class: 'chart-label', 'text-anchor': 'end' }, tick.toFixed(1));
});
addSvg('line', { x1: bounds.left, x2: bounds.right, y1: bounds.bottom, y2: bounds.bottom, class: 'chart-axis' });
addSvg('line', { x1: bounds.left, x2: bounds.left, y1: bounds.top, y2: bounds.bottom, class: 'chart-axis' });
addSvg('line', { x1: bounds.left, x2: bounds.right, y1: yScale(65.388), y2: yScale(65.388), class: 'chart-best-line' });
addSvg('text', { x: bounds.right, y: yScale(65.388) - 8, class: 'chart-label', 'text-anchor': 'end' }, 'best RMSE');
addSvg('text', { x: (bounds.left + bounds.right) / 2, y: 418, class: 'chart-axis-title', 'text-anchor': 'middle' }, 'Throughput · FPS · higher is better →');
addSvg('text', { x: 17, y: (bounds.top + bounds.bottom) / 2, class: 'chart-axis-title', 'text-anchor': 'middle', transform: `rotate(-90 17 ${(bounds.top + bounds.bottom) / 2})` }, 'RMSE · W/m² · lower is better ↑');

const showTooltip = (point, family, label, fps, rmse) => {
  tooltip.innerHTML = `<strong>${family} ${label}</strong><br>${fps.toFixed(1)} FPS · ${rmse.toFixed(3)} RMSE`;
  tooltip.style.left = `${(Number(point.dataset.chartX) / 820) * 100}%`;
  tooltip.style.top = `${(Number(point.dataset.chartY) / 430) * 100}%`;
  tooltip.classList.add('visible');
};

paretoData.forEach(({ family, color, points }) => {
  const marker = family === 'Swin' ? 'polygon' : 'circle';
  points.forEach(([label, fps, rmse]) => {
    const cx = xScale(fps);
    const cy = yScale(rmse);
    const point = marker === 'circle'
      ? addSvg('circle', { cx, cy, r: 6.5, fill: color, class: 'chart-point', tabindex: 0 })
      : addSvg('polygon', { points: `${cx},${cy - 8} ${cx - 7},${cy + 6} ${cx + 7},${cy + 6}`, fill: color, class: 'chart-point', tabindex: 0 });
    point.dataset.chartX = cx;
    point.dataset.chartY = cy;
    point.setAttribute('aria-label', `${family} ${label}: ${fps} FPS, ${rmse} RMSE`);
    point.addEventListener('mouseenter', () => showTooltip(point, family, label, fps, rmse));
    point.addEventListener('focus', () => showTooltip(point, family, label, fps, rmse));
    point.addEventListener('mouseleave', () => tooltip.classList.remove('visible'));
    point.addEventListener('blur', () => tooltip.classList.remove('visible'));
  });
  const item = document.createElement('span');
  item.innerHTML = `<i style="background:${color}"></i>${family}`;
  legend.appendChild(item);
});

document.querySelector('[data-copy-target]').addEventListener('click', async (event) => {
  const button = event.currentTarget;
  const text = document.getElementById(button.dataset.copyTarget).innerText;
  try {
    await navigator.clipboard.writeText(text);
    button.textContent = 'Copied';
  } catch {
    button.textContent = 'Select and copy';
  }
  window.setTimeout(() => { button.textContent = 'Copy BibTeX'; }, 1800);
});
