/** 3D yard view: blocks, containers coloured by time in the yard, the crane, and the moves of
 *  the order in progress (next move highlighted). A block can be focused: it is spread apart so
 *  the operator can look between its stacks and tiers, and the other blocks are greyed out.
 *  In pick mode a click on a container or stack is reported for an operator override. */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// 20 ft container in metres; bays run along x, rows along z, tiers up y.
const LEN = 6.06, WID = 2.44, HGT = 2.59;
const BAY = LEN + 0.5, ROW = WID + 0.3, AISLE = 9;
// Extra gaps inside a focused block (stays within the aisles around it).
const SPREAD = { bay: 3.2, row: 2.6, tier: 0.9 };

// Age bands follow the deployed model's dwell deadline (`max_age` from /yard): fresh, under half
// the deadline, before the deadline, overdue, long overdue (over twice the deadline).
export const AGE_BANDS = [
  { max: 7, color: '#4db6ac', label: 'under 7 days' },
  { max: 0, color: '#9ccc65', label: '' },
  { max: 0, color: '#ffd54f', label: '' },
  { max: 0, color: '#ff9800', label: '' },
  { max: Infinity, color: '#e53935', label: '' },
];

/** Set the band limits from the deadline (days); returns true when they changed. */
export function setDeadline(maxAge) {
  const d = Math.round(maxAge), half = Math.max(8, Math.round(d / 2));
  if (AGE_BANDS[3].max === 2 * d) return false;
  AGE_BANDS[1].max = half; AGE_BANDS[1].label = `7–${half} days`;
  AGE_BANDS[2].max = d; AGE_BANDS[2].label = `${half}–${d} days (deadline)`;
  AGE_BANDS[3].max = 2 * d; AGE_BANDS[3].label = `${d}–${2 * d} days, overdue`;
  AGE_BANDS[4].label = `${2 * d}+ days, long overdue`;
  return true;
}
export const NEXT_COLOR = '#ff4fd8', TARGET_COLOR = '#3fb950', PICK_COLOR = '#39d0ff';

export const bandOf = days => AGE_BANDS.findIndex(b => days < b.max);
export const blockName = i => String.fromCharCode(65 + i);

/** Text sprite that always faces the camera; `badge` draws a dark chip behind it so it stays
 *  readable when it overlaps containers. */
function label(text, color = '#e6edf3', size = 3, badge = false) {
  const c = document.createElement('canvas');
  c.width = 256; c.height = 128;
  const g = c.getContext('2d');
  if (badge) {
    g.fillStyle = 'rgba(13,17,23,.85)'; g.strokeStyle = color; g.lineWidth = 4;
    g.beginPath(); g.roundRect(78, 14, 100, 100, 20); g.fill(); g.stroke();
  }
  g.font = 'bold 80px system-ui, sans-serif';
  g.fillStyle = color; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillText(text, 128, 64);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false }));
  s.scale.set(size * 2, size, 1);
  s.renderOrder = 10;
  return s;
}

function clear(group) {
  for (const o of [...group.children]) {
    group.remove(o);
    o.traverse(x => {
      if (x.userData.owned) { x.geometry?.dispose(); x.material?.map?.dispose(); x.material?.dispose(); }
    });
  }
}

function owned(obj) { obj.userData.owned = true; return obj; }

const stackKey = p => `${p.block},${p.bay},${p.row}`;

export class YardView {
  /** Callbacks: onHover(container|null, x, y), onPick({container}|{stack}), onBlock(blockId).
   *  setPick(mode, picked) shows `picked` = {container?, stack?}. */
  constructor(el, { onHover, onPick, onBlock }) {
    this.el = el;
    Object.assign(this, { onHover, onPick, onBlock });
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(window.devicePixelRatio);
    el.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#0d1117');
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.5, 3000);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.maxPolarAngle = Math.PI / 2 - 0.05;
    this.controls.enableDamping = true;

    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 1.8));
    const sun = new THREE.DirectionalLight(0xffffff, 1.6);
    sun.position.set(60, 140, 80);
    this.scene.add(sun);

    this.layout = new THREE.Group();
    this.boxes = new THREE.Group();
    this.overlay = new THREE.Group();
    this.selection = new THREE.Group();
    this.scene.add(this.layout, this.boxes, this.overlay, this.selection);

    this.boxGeo = new THREE.BoxGeometry(LEN * 0.97, HGT * 0.95, WID * 0.92);
    this.edgeGeo = new THREE.EdgesGeometry(this.boxGeo);
    this.materials = AGE_BANDS.map(b => new THREE.MeshLambertMaterial({ color: b.color }));
    this.edgeMat = new THREE.LineBasicMaterial({ color: 0x0b0f14 });
    this.nextMat = new THREE.MeshLambertMaterial({ color: NEXT_COLOR, emissive: NEXT_COLOR, emissiveIntensity: .45 });
    this.greyMat = new THREE.MeshLambertMaterial({ color: '#5a6573', transparent: true, opacity: .14, depthWrite: false });

    this.focus = null;          // focused block id
    this.pickMode = null;       // 'container' | 'stack' | null
    this.picked = null;         // {container} | {stack}
    this.blockLabels = [];
    this.pads = [];
    this.heights = {};

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();
    el.addEventListener('pointermove', e => this.hover(e));
    el.addEventListener('pointerleave', () => this.onHover(null));
    // A click is a press and release without dragging, so rotating the view never picks.
    el.addEventListener('pointerdown', e => { this.down = [e.clientX, e.clientY]; });
    el.addEventListener('pointerup', e => {
      if (this.down && Math.hypot(e.clientX - this.down[0], e.clientY - this.down[1]) < 5) this.click(e);
      this.down = null;
    });

    this.layoutKey = this.contentKey = null;
    new ResizeObserver(() => this.resize()).observe(el);
    this.renderer.setAnimationLoop(() => {
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    });
  }

  resize() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  // ─── Geometry ───────────────────────────────────────────────────────────────

  /** Corner of a block at normal spacing. */
  origin(block) {
    return { x: block.grid_col * (block.num_bays * BAY + AISLE),
             z: block.grid_row * (block.num_rows * ROW + AISLE) };
  }

  /** Bay / row / tier spacing of a block (wider when focused). */
  pitch(blockId) {
    const f = blockId === this.focus;
    return { bay: BAY + (f ? SPREAD.bay : 0), row: ROW + (f ? SPREAD.row : 0),
             tier: HGT + (f ? SPREAD.tier : 0) };
  }

  /** Corner of a block as drawn: a focused block is spread around its normal centre. */
  corner(block) {
    const o = this.origin(block), p = this.pitch(block.block_id);
    return { x: o.x + block.num_bays * (BAY - p.bay) / 2, z: o.z + block.num_rows * (ROW - p.row) / 2 };
  }

  /** Centre of a slot in world coordinates. */
  point(p) {
    const b = this.blocks[p.block], o = this.corner(b), s = this.pitch(p.block);
    return new THREE.Vector3(o.x + p.bay * s.bay + LEN / 2, p.tier * s.tier + HGT / 2,
                             o.z + p.row * s.row + WID / 2);
  }

  /** Height above which overlays (crane, pins, labels) are drawn. */
  top() {
    return Math.max(...Object.values(this.blocks).map(b => b.num_tiers * this.pitch(b.block_id).tier));
  }

  // ─── Drawing ────────────────────────────────────────────────────────────────

  /** Redraw what changed: the layout when blocks or focus change, containers/crane/moves when
   *  the data differs. */
  render(yard, order) {
    this.last = [yard, order];
    const first = !this.bounds;
    const layoutKey = JSON.stringify([yard.blocks, this.focus]);
    if (layoutKey !== this.layoutKey) {
      this.layoutKey = layoutKey;
      this.buildLayout(yard.blocks);
      this.contentKey = null;
      if (first) this.view3d();
    }
    const contentKey = JSON.stringify([
      yard.containers.map(c => [c.container_no, c.pos, Math.floor(c.dwell_ticks)]),
      yard.crane, order && order.moves.map(m => [m.move_id, m.status])]);
    if (contentKey !== this.contentKey) {
      this.contentKey = contentKey;
      this.buildBoxes(yard.containers, order);
      this.buildOverlay(yard.crane, order);
      this.buildSelection();
    }
  }

  buildLayout(blocks) {
    clear(this.layout);
    this.blocks = Object.fromEntries(blocks.map(b => [b.block_id, b]));
    this.blockLabels = [];
    this.pads = [];
    const box = new THREE.Box3();
    for (const b of blocks) {
      const o = this.corner(b), p = this.pitch(b.block_id);
      const w = b.num_bays * p.bay, d = b.num_rows * p.row, dim = this.focus !== null && b.block_id !== this.focus;
      const pad = owned(new THREE.Mesh(new THREE.PlaneGeometry(w + 1.5, d + 1.5),
                                       new THREE.MeshLambertMaterial({ color: dim ? '#151a21' : '#1b2330' })));
      pad.rotation.x = -Math.PI / 2;
      pad.position.set(o.x + w / 2 - 0.25, 0.01, o.z + d / 2 - 0.15);
      this.layout.add(pad);
      for (let ba = 0; ba < b.num_bays; ba++) for (let r = 0; r < b.num_rows; r++) {
        const s = owned(new THREE.Mesh(new THREE.PlaneGeometry(LEN, WID),
                                       new THREE.MeshLambertMaterial({ color: dim ? '#1d242d' : '#2a3442' })));
        s.rotation.x = -Math.PI / 2;
        s.position.set(o.x + ba * p.bay + LEN / 2, 0.02, o.z + r * p.row + WID / 2);
        s.userData.stack = { block: b.block_id, bay: ba, row: r };
        this.layout.add(s);
        this.pads.push(s);
      }
      const focused = b.block_id === this.focus;
      if (this.focus === null || focused) {      // other letters would crowd the close-up
        const name = owned(label(blockName(b.block_id), focused ? PICK_COLOR : '#c9d1d9', 4, true));
        name.position.set(o.x + w / 2, b.num_tiers * p.tier + 5, o.z + d / 2);
        name.userData.block = b.block_id;
        this.layout.add(name);
        this.blockLabels.push(name);
      }
      if (focused) {
        for (let ba = 0; ba < b.num_bays; ba++) {
          const t = owned(label(`bay ${ba + 1}`, '#8b949e', 1.6));
          t.position.set(o.x + ba * p.bay + LEN / 2, 0.3, o.z + d + 1.6);
          this.layout.add(t);
        }
        for (let r = 0; r < b.num_rows; r++) {
          const t = owned(label(`row ${r + 1}`, '#8b949e', 1.6));
          t.position.set(o.x - 5, 0.3, o.z + r * p.row + WID / 2);
          this.layout.add(t);
        }
      }
      const n = this.origin(b);       // bounds use normal spacing, so they never move
      box.expandByPoint(new THREE.Vector3(n.x, 0, n.z));
      box.expandByPoint(new THREE.Vector3(n.x + b.num_bays * BAY, b.num_tiers * HGT, n.z + b.num_rows * ROW));
    }
    this.bounds = box;
  }

  /** Containers coloured by age; the one the next move picks up is drawn in the highlight
   *  colour; outside a focused block they are grey ghosts. */
  buildBoxes(containers, order) {
    clear(this.boxes);
    const next = order?.moves.find(m => m.status !== 'done');
    const picked = next?.from_pos && next.container_no;
    this.heights = {};
    for (const c of containers) {
      const k = stackKey(c.pos);
      this.heights[k] = Math.max(this.heights[k] ?? 0, c.pos.tier + 1);
      const dim = this.focus !== null && c.pos.block !== this.focus;
      const mat = dim ? this.greyMat
        : c.container_no === picked ? this.nextMat : this.materials[bandOf(c.dwell_ticks)];
      const m = new THREE.Mesh(this.boxGeo, mat);
      m.position.copy(this.point(c.pos));
      m.userData.container = c;
      m.userData.dim = dim;
      if (!dim) m.add(new THREE.LineSegments(this.edgeGeo, this.edgeMat));
      this.boxes.add(m);
    }
  }

  buildOverlay(crane, order) {
    clear(this.overlay);
    // Crane: a beam and a pointer above the stack it is over.
    const top = this.top();
    const at = this.point({ ...crane, tier: 0 });
    const beam = owned(new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.15, top + 4),
                                      new THREE.MeshBasicMaterial({ color: '#58a6ff', transparent: true, opacity: .35 })));
    beam.position.set(at.x, (top + 4) / 2, at.z);
    const tip = owned(new THREE.Mesh(new THREE.ConeGeometry(1.2, 2.4, 16),
                                     new THREE.MeshLambertMaterial({ color: '#58a6ff' })));
    tip.rotation.x = Math.PI;
    tip.position.set(at.x, top + 5, at.z);
    const cl = owned(label('CRANE', '#58a6ff', this.focus === null ? 2.2 : 1.2));
    cl.position.set(at.x, top + 8, at.z);
    this.overlay.add(beam, tip, cl);

    if (!order) return;
    const planned = order.moves.filter(m => m.status !== 'done');
    planned.forEach((m, i) => {
      const next = i === 0, color = next ? NEXT_COLOR : '#8b949e';
      const slot = m.to_pos ?? m.from_pos;          // where the step's number is shown
      // Relocations get an arc between the two stacks; stores and releases only mark their stack.
      if (m.from_pos && m.to_pos) {
        const a = this.point(m.from_pos), b = this.point(m.to_pos);
        const lift = Math.max(a.y, b.y) + HGT * 2 + a.distanceTo(b) * 0.08;
        const curve = new THREE.QuadraticBezierCurve3(a, new THREE.Vector3((a.x + b.x) / 2, lift, (a.z + b.z) / 2), b);
        this.overlay.add(owned(new THREE.Mesh(new THREE.TubeGeometry(curve, 48, next ? 0.28 : 0.12, 8),
          new THREE.MeshBasicMaterial({ color, transparent: !next, opacity: next ? 1 : .5 }))));
      }
      if (next) for (const p of [m.from_pos, m.to_pos]) if (p) this.pin(p, color, top);
      const n = owned(label(String(m.seq + 1), color, next ? 3 : 2.2));
      n.position.copy(this.point(slot)).setY(top + 5);
      this.overlay.add(n);
      if (!next) return;
      if (m.from_pos) {
        const src = owned(new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(LEN * 1.06, HGT * 1.06, WID * 1.1)),
                                                 new THREE.LineBasicMaterial({ color: NEXT_COLOR })));
        src.position.copy(this.point(m.from_pos));
        this.overlay.add(src);
      }
      if (m.to_pos) {
        const dst = owned(new THREE.Mesh(new THREE.BoxGeometry(LEN * 0.97, HGT * 0.95, WID * 0.92),
          new THREE.MeshLambertMaterial({ color: TARGET_COLOR, transparent: true, opacity: .45 })));
        dst.position.copy(this.point(m.to_pos));
        this.overlay.add(dst);
      }
    });
  }

  /** A thin vertical pin above a stack so a slot hidden behind taller stacks can be found. */
  pin(pos, color, top, group = this.overlay) {
    const at = this.point(pos), h = top + 4 - at.y;
    const stick = owned(new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.12, h),
                                       new THREE.MeshBasicMaterial({ color })));
    stick.position.set(at.x, at.y + h / 2, at.z);
    group.add(stick);
  }

  /** Outline of the operator's pick: the chosen container and/or the chosen stack, with a ghost
   *  where a container would go on it. */
  buildSelection() {
    clear(this.selection);
    if (!this.picked || !this.blocks) return;
    const mat = () => new THREE.LineBasicMaterial({ color: PICK_COLOR });
    if (this.picked.container) {
      const box = owned(new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(LEN * 1.1, HGT * 1.1, WID * 1.2)), mat()));
      box.position.copy(this.point(this.picked.container.pos));
      this.selection.add(box);
      this.pin(this.picked.container.pos, PICK_COLOR, this.top(), this.selection);
    }
    if (this.picked.stack) {
      const s = this.picked.stack, tier = this.heights[stackKey(s)] ?? 0;
      const ghost = owned(new THREE.Mesh(new THREE.BoxGeometry(LEN * 0.97, HGT * 0.95, WID * 0.92),
        new THREE.MeshLambertMaterial({ color: PICK_COLOR, transparent: true, opacity: .5 })));
      ghost.position.copy(this.point({ ...s, tier }));
      const edge = owned(new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(LEN * 1.06, HGT * 1.06, WID * 1.1)), mat()));
      edge.position.copy(ghost.position);
      this.selection.add(ghost, edge);
    }
  }

  // ─── Interaction ────────────────────────────────────────────────────────────

  ray(e) {
    const r = this.el.getBoundingClientRect();
    this.pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    return r;
  }

  /** Containers that can be hovered or picked: all of them, or only the focused block's. */
  targets() {
    return this.boxes.children.filter(m => !m.userData.dim);
  }

  hover(e) {
    const r = this.ray(e);
    const hit = this.raycaster.intersectObjects(this.targets(), false)[0];
    this.onHover(hit ? hit.object.userData.container : null, e.clientX - r.left, e.clientY - r.top);
  }

  click(e) {
    this.ray(e);
    const label = this.raycaster.intersectObjects(this.blockLabels, false)[0];
    if (label) { this.onBlock(label.object.userData.block); return; }
    if (!this.pickMode) return;
    const pads = this.focus === null ? this.pads : this.pads.filter(p => p.userData.stack.block === this.focus);
    const hit = this.raycaster.intersectObjects([...this.targets(), ...pads], false)[0];
    if (!hit) return;
    const { container, stack } = hit.object.userData;
    if (this.pickMode === 'container' && container) this.onPick({ container });
    if (this.pickMode === 'stack') {
      const p = container ? container.pos : stack;
      this.onPick({ stack: { block: p.block, bay: p.bay, row: p.row } });
    }
  }

  /** Enter or leave pick mode ('container' | 'stack' | null) and show the current pick. */
  setPick(mode, picked) {
    this.pickMode = mode;
    this.picked = picked;
    this.el.style.cursor = mode ? 'crosshair' : '';
    this.buildSelection();
  }

  /** Focus a block (spread out, others greyed) or the whole yard (null). */
  setFocus(blockId) {
    this.focus = blockId;
    if (this.last) this.render(...this.last);
    if (blockId === null) this.view3d(); else this.viewBlock();
  }

  view3d() {
    if (!this.bounds) return;
    const c = this.bounds.getCenter(new THREE.Vector3()), s = this.bounds.getSize(new THREE.Vector3()).length();
    this.controls.target.copy(c);
    this.camera.position.set(c.x - s * 0.1, s * 0.75, c.z + s * 0.95);
  }

  /** Camera on the focused block, from the front and above. */
  viewBlock() {
    const b = this.blocks?.[this.focus];
    if (!b) return;
    const o = this.corner(b), p = this.pitch(b.block_id);
    const size = new THREE.Vector3(b.num_bays * p.bay, b.num_tiers * p.tier, b.num_rows * p.row);
    const c = new THREE.Vector3(o.x + size.x / 2, size.y / 3, o.z + size.z / 2), s = size.length();
    this.controls.target.copy(c);
    this.camera.position.set(c.x - s * 0.2, c.y + s * 0.8, c.z + s * 1.3);
  }

  viewTop() {
    if (this.focus !== null) {
      this.viewBlock();
      const t = this.controls.target, s = this.camera.position.distanceTo(t);
      this.camera.position.set(t.x, t.y + s, t.z + 0.01);
      return;
    }
    if (!this.bounds) return;
    const c = this.bounds.getCenter(new THREE.Vector3()), s = this.bounds.getSize(new THREE.Vector3()).length();
    this.controls.target.copy(c);
    this.camera.position.set(c.x, s * 1.25, c.z + 0.01);
  }
}
