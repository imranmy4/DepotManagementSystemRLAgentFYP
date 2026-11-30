/** Operator UI: polls the API, draws the yard and the order in progress, and sends gate-in /
 *  gate-out orders, move confirmations and rejections. */
import { YardView, AGE_BANDS, NEXT_COLOR, TARGET_COLOR, blockName } from './yard3d.js';

const POLL_MS = 2000;
const $ = id => document.getElementById(id);

const esc = s => String(s ?? '').replace(/[&<>"']/g,
  c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

const posLabel = p => p ? `${blockName(p.block)} · bay ${p.bay + 1} · row ${p.row + 1} · tier ${p.tier + 1}` : 'gate';

function fmtTime(iso) {
  if (!iso) return '';
  const d = new Date(iso), today = new Date().toDateString() === d.toDateString();
  return today ? d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
               : d.toLocaleDateString([], { day: '2-digit', month: 'short' });
}

async function api(path, options = {}) {
  const res = await fetch(path, { headers: { 'Content-Type': 'application/json' }, ...options });
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    let detail = body?.detail;
    if (Array.isArray(detail)) detail = detail.map(e => e.msg).join('; ');
    throw new Error(detail || `${res.status} ${res.statusText}`);
  }
  return body;
}

let toastTimer;
function toast(msg, kind = 'ok') {
  const t = $('toast');
  t.textContent = msg;
  t.className = `toast ${kind}`;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, 4500);
}

// ---------------------------------------------------------------------------- yard

const tooltip = $('tooltip');
const view = new YardView($('yard3d'), {
  onHover(c, x, y) {
    if (!c) { tooltip.hidden = true; return; }
    tooltip.innerHTML = `<b>${esc(c.container_no)}</b><br>${posLabel(c.pos)}<br>`
      + `${c.dwell_ticks.toFixed(1)} days in the yard`;
    tooltip.style.left = `${x + 14}px`;
    tooltip.style.top = `${y + 14}px`;
    tooltip.hidden = false;
  },
});
$('view-3d').onclick = () => view.view3d();
$('view-top').onclick = () => view.viewTop();

$('legend').innerHTML = AGE_BANDS.map(b =>
  `<div><span class="swatch" style="background:${b.color}"></span>${b.label}</div>`).join('')
  + `<div><span class="swatch" style="background:${NEXT_COLOR}"></span>next move</div>`
  + `<div><span class="swatch" style="background:${TARGET_COLOR}"></span>destination</div>`;

function renderStats(yard) {
  const capacity = yard.blocks.reduce((s, b) => s + b.num_bays * b.num_rows * b.num_tiers, 0);
  const n = yard.containers.length;
  const crane = yard.crane;
  $('stats').innerHTML = [
    `Containers <b>${n} / ${capacity}</b> (${Math.round(100 * n / Math.max(capacity, 1))}%)`,
    `Queued <b>${yard.queued}</b>`,
    `Crane <b>${blockName(crane.block)} · bay ${crane.bay + 1} · row ${crane.row + 1}</b>`,
    `Time <b>${new Date(yard.now).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })}</b>`,
  ].map(s => `<span>${s}</span>`).join('');
}

// ---------------------------------------------------------------------------- current order

const MOVE_TEXT = { store: 'Store', relocate: 'Relocate', retrieve: 'Release' };
let rejecting = false, currentKey = null, current = null, lastQueued = 0;

function renderCurrent(order, queued) {
  const key = JSON.stringify([order, queued, rejecting]);
  if (key === currentKey) return;
  currentKey = key;
  current = order;
  lastQueued = queued;
  const el = $('current');
  if (!order) {
    rejecting = false;
    el.innerHTML = `<h2>Current order</h2><p class="muted">Crane idle. `
      + (queued ? `${queued} order(s) queued; the next one is being planned.` : 'No orders queued.')
      + `</p>`;
    return;
  }
  const next = order.moves.find(m => m.status !== 'done');
  const anyDone = order.moves.some(m => m.status === 'done');
  const container = order.container_no || order.moves.at(-1)?.container_no;
  const steps = order.moves.map(m => {
    const cls = m.status === 'done' ? 'done' : m === next ? 'next' : '';
    const travel = m.move_type === 'retrieve' ? ` · crane travel ${m.crane_travel}` : '';
    return `<li class="${cls}">
      <span class="num">${m.status === 'done' ? '✓' : m.seq + 1}</span>
      <span>${MOVE_TEXT[m.move_type] ?? m.move_type} <b class="mono">${esc(m.container_no)}</b></span>
      ${m === next ? `<button class="primary" data-confirm="${m.move_id}">Done</button>` : '<span></span>'}
      <span class="pos">${posLabel(m.from_pos)} → ${m.to_pos ? posLabel(m.to_pos) : 'truck'}${travel}</span>
    </li>`;
  }).join('');
  const reject = anyDone ? '' : rejecting
    ? `<form class="reject" id="reject-form"><input name="reason" required maxlength="200" placeholder="Reason" autofocus>
         <button class="danger">Reject</button><button type="button" id="reject-cancel">Cancel</button></form>`
    : `<button class="danger" id="reject-open">Reject order</button>`;
  el.innerHTML = `<h2>Current order</h2>
    <div class="order-head">
      <span class="badge ${order.type}">${order.type === 'inbound' ? 'Gate in' : 'Gate out'}</span>
      <b>#${order.order_id}</b>
      ${container ? `<span class="mono">${esc(container)}</span>` : ''}
      ${order.truck_no ? `<span class="muted">truck ${esc(order.truck_no)}</span>` : ''}
    </div>
    <ol class="steps">${steps}</ol>${reject}`;
}

$('current').addEventListener('click', async e => {
  const t = e.target;
  if (t.dataset.confirm) {
    t.disabled = true;
    try {
      const order = await api(`/moves/${t.dataset.confirm}/confirm`, { method: 'POST' });
      if (order.status === 'done') toast(`Order #${order.order_id} completed`);
    } catch (err) { toast(err.message, 'bad'); }
    refresh();
  } else if (t.id === 'reject-open') {
    rejecting = true; renderCurrent(current, lastQueued);
  } else if (t.id === 'reject-cancel') {
    rejecting = false; renderCurrent(current, lastQueued);
  }
});

$('current').addEventListener('submit', async e => {
  e.preventDefault();
  const reason = new FormData(e.target).get('reason');
  try {
    await api(`/orders/${current.order_id}/reject`, { method: 'POST', body: JSON.stringify({ reason }) });
    toast(`Order #${current.order_id} rejected`);
  } catch (err) { toast(err.message, 'bad'); }
  rejecting = false; currentKey = null;
  refresh();
});

// ---------------------------------------------------------------------------- new orders

document.querySelectorAll('.tabs button').forEach(b => b.onclick = () => {
  document.querySelectorAll('.tabs button').forEach(x => x.classList.toggle('active', x === b));
  $('form-inbound').hidden = b.dataset.tab !== 'inbound';
  $('form-outbound').hidden = b.dataset.tab !== 'outbound';
});

function bodyOf(form) {
  const data = {};
  for (const [k, v] of new FormData(form)) if (v.trim()) data[k] = v.trim();
  return data;
}

for (const type of ['inbound', 'outbound']) {
  $(`form-${type}`).addEventListener('submit', async e => {
    e.preventDefault();
    const form = e.target, body = bodyOf(form);
    if (body.container_no) body.container_no = body.container_no.toUpperCase();
    try {
      const order = await api(`/orders/${type}`, { method: 'POST', body: JSON.stringify(body) });
      toast(`Order #${order.order_id} queued`);
      form.reset();
    } catch (err) { toast(err.message, 'bad'); }
    refresh();
  });
}

// ---------------------------------------------------------------------------- recent orders

function renderOrders(orders) {
  $('orders').innerHTML = orders.map(o => `<tr>
      <td>#${o.order_id}</td>
      <td><span class="badge ${o.type}">${o.type === 'inbound' ? 'in' : 'out'}</span></td>
      <td><span class="badge ${o.status}">${o.status.replace('_', ' ')}</span></td>
      <td class="mono">${esc(o.container_no)}</td>
      <td class="muted">${fmtTime(o.created_at)}</td>
    </tr>${o.reject_reason ? `<tr><td></td><td colspan="4" class="reason">${esc(o.reject_reason)}</td></tr>` : ''}`)
    .join('') || '<tr><td class="muted">No orders yet.</td></tr>';
}

// ---------------------------------------------------------------------------- polling

let busy = false;
async function refresh() {
  if (busy) return;
  busy = true;
  try {
    const [yard, order, orders] = await Promise.all([
      api('/yard'), api('/orders/current'), api('/orders?limit=15')]);
    renderStats(yard);
    renderCurrent(order, yard.queued);
    renderOrders(orders);
    view.render(yard, order);
    $('conn').textContent = 'live';
    $('conn').className = 'conn ok';
  } catch (err) {
    $('conn').textContent = 'API unreachable';
    $('conn').className = 'conn bad';
    console.error(err);
  } finally {
    busy = false;
  }
}

refresh();
setInterval(refresh, POLL_MS);
