/** 3D yard view: blocks, containers coloured by time in the yard, the crane, and the moves of
 *  the order in progress (next move highlighted). */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// 20 ft container in metres; bays run along x, rows along z, tiers up y.
const LEN = 6.06, WID = 2.44, HGT = 2.59;
const BAY = LEN + 0.5, ROW = WID + 0.3, AISLE = 9;

export const AGE_BANDS = [
  { max: 7, color: '#4db6ac', label: 'under 7 days' },
  { max: 30, color: '#9ccc65', label: '7–30 days' },
  { max: 90, color: '#ffd54f', label: '30–90 days' },
  { max: 150, color: '#ff9800', label: '90–150 days' },
  { max: Infinity, color: '#e53935', label: '150+ days' },
];
export const NEXT_COLOR = '#ff4fd8', TARGET_COLOR = '#3fb950';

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

export class YardView {
  constructor(el, { onHover }) {
    this.el = el;
    this.onHover = onHover;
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
    this.scene.add(this.layout, this.boxes, this.overlay);

    this.boxGeo = new THREE.BoxGeometry(LEN * 0.97, HGT * 0.95, WID * 0.92);
    this.edgeGeo = new THREE.EdgesGeometry(this.boxGeo);
    this.materials = AGE_BANDS.map(b => new THREE.MeshLambertMaterial({ color: b.color }));
    this.edgeMat = new THREE.LineBasicMaterial({ color: 0x0b0f14 });
    this.nextMat = new THREE.MeshLambertMaterial({ color: NEXT_COLOR, emissive: NEXT_COLOR, emissiveIntensity: .45 });

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();
    el.addEventListener('pointermove', e => this.hover(e));
    el.addEventListener('pointerleave', () => this.onHover(null));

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

  origin(block) {
    return { x: block.grid_col * (block.num_bays * BAY + AISLE),
             z: block.grid_row * (block.num_rows * ROW + AISLE) };
  }

  /** Centre of a slot in world coordinates; a missing position is the gate. */
  point(p) {
    if (!p) return this.gate.clone();
    const b = this.blocks[p.block], o = this.origin(b);
    return new THREE.Vector3(o.x + p.bay * BAY + LEN / 2, p.tier * HGT + HGT / 2,
                             o.z + p.row * ROW + WID / 2);
  }

  /** Redraw what changed: the layout once, containers/crane/moves when the data differs. */
  render(yard, order) {
    const layoutKey = JSON.stringify(yard.blocks);
    if (layoutKey !== this.layoutKey) {
      this.layoutKey = layoutKey;
      this.buildLayout(yard.blocks);
      this.view3d();
    }
    const contentKey = JSON.stringify([
      yard.containers.map(c => [c.container_no, c.pos, Math.floor(c.dwell_ticks)]),
      yard.crane, order && order.moves.map(m => [m.move_id, m.status])]);
    if (contentKey !== this.contentKey) {
      this.contentKey = contentKey;
      this.buildBoxes(yard.containers, order);
      this.buildOverlay(yard.crane, order);
    }
  }

  buildLayout(blocks) {
    clear(this.layout);
    this.blocks = Object.fromEntries(blocks.map(b => [b.block_id, b]));
    const box = new THREE.Box3();
    for (const b of blocks) {
      const o = this.origin(b), w = b.num_bays * BAY, d = b.num_rows * ROW;
      const pad = owned(new THREE.Mesh(new THREE.PlaneGeometry(w + 1.5, d + 1.5),
                                       new THREE.MeshLambertMaterial({ color: '#1b2330' })));
      pad.rotation.x = -Math.PI / 2;
      pad.position.set(o.x + w / 2 - 0.25, 0.01, o.z + d / 2 - 0.15);
      this.layout.add(pad);
      for (let ba = 0; ba < b.num_bays; ba++) for (let r = 0; r < b.num_rows; r++) {
        const s = owned(new THREE.Mesh(new THREE.PlaneGeometry(LEN, WID),
                                       new THREE.MeshLambertMaterial({ color: '#2a3442' })));
        s.rotation.x = -Math.PI / 2;
        s.position.set(o.x + ba * BAY + LEN / 2, 0.02, o.z + r * ROW + WID / 2);
        this.layout.add(s);
      }
      const name = owned(label(blockName(b.block_id), '#c9d1d9', 4, true));
      name.position.set(o.x + w / 2, b.num_tiers * HGT + 5, o.z + d / 2);
      this.layout.add(name);
      box.expandByPoint(new THREE.Vector3(o.x, 0, o.z));
      box.expandByPoint(new THREE.Vector3(o.x + w, Math.max(...blocks.map(x => x.num_tiers)) * HGT, o.z + d));
    }
    this.bounds = box;
    const c = box.getCenter(new THREE.Vector3());
    this.gate = new THREE.Vector3(box.min.x - 16, HGT / 2, c.z);
    const gate = owned(new THREE.Mesh(new THREE.BoxGeometry(2, 0.2, 10),
                                      new THREE.MeshLambertMaterial({ color: '#58a6ff' })));
    gate.position.set(this.gate.x, 0.1, this.gate.z);
    const gl = owned(label('GATE', '#58a6ff', 3));
    gl.position.set(this.gate.x, 3, this.gate.z);
    this.layout.add(gate, gl);
    box.expandByPoint(this.gate);
  }

  /** Containers coloured by age; the one the next move picks up is drawn in the highlight colour. */
  buildBoxes(containers, order) {
    clear(this.boxes);
    const next = order?.moves.find(m => m.status !== 'done');
    const picked = next?.from_pos && next.container_no;
    for (const c of containers) {
      const mat = c.container_no === picked ? this.nextMat : this.materials[bandOf(c.dwell_ticks)];
      const m = new THREE.Mesh(this.boxGeo, mat);
      m.position.copy(this.point(c.pos));
      m.userData.container = c;
      m.add(new THREE.LineSegments(this.edgeGeo, this.edgeMat));
      this.boxes.add(m);
    }
  }

  buildOverlay(crane, order) {
    clear(this.overlay);
    // Crane: a beam and a pointer above the stack it is over.
    const top = Math.max(...Object.values(this.blocks).map(b => b.num_tiers)) * HGT;
    const at = this.point({ ...crane, tier: 0 });
    const beam = owned(new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.15, top + 4),
                                      new THREE.MeshBasicMaterial({ color: '#58a6ff', transparent: true, opacity: .35 })));
    beam.position.set(at.x, (top + 4) / 2, at.z);
    const tip = owned(new THREE.Mesh(new THREE.ConeGeometry(1.2, 2.4, 16),
                                     new THREE.MeshLambertMaterial({ color: '#58a6ff' })));
    tip.rotation.x = Math.PI;
    tip.position.set(at.x, top + 5, at.z);
    const cl = owned(label('CRANE', '#58a6ff', 2.2));
    cl.position.set(at.x, top + 8, at.z);
    this.overlay.add(beam, tip, cl);

    if (!order) return;
    const planned = order.moves.filter(m => m.status !== 'done');
    planned.forEach((m, i) => {
      const next = i === 0, a = this.point(m.from_pos), b = this.point(m.to_pos);
      const lift = Math.max(a.y, b.y) + HGT * 2 + a.distanceTo(b) * 0.08;
      const curve = new THREE.QuadraticBezierCurve3(a, new THREE.Vector3((a.x + b.x) / 2, lift, (a.z + b.z) / 2), b);
      const path = owned(new THREE.Mesh(new THREE.TubeGeometry(curve, 48, next ? 0.28 : 0.12, 8),
        new THREE.MeshBasicMaterial({ color: next ? NEXT_COLOR : '#8b949e', transparent: !next, opacity: next ? 1 : .5 })));
      this.overlay.add(path);
      const color = next ? NEXT_COLOR : '#8b949e';
      if (next) for (const p of [m.from_pos, m.to_pos]) if (p) this.pin(p, color, top);
      const n = owned(label(String(m.seq + 1), color, next ? 3 : 2.2));
      n.position.copy(m.to_pos ? this.point(m.to_pos) : b).setY((m.to_pos ? top + 5 : HGT * 3));
      this.overlay.add(n);
      if (!next) return;
      if (m.from_pos) {
        const src = owned(new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(LEN * 1.06, HGT * 1.06, WID * 1.1)),
                                                 new THREE.LineBasicMaterial({ color: NEXT_COLOR })));
        src.position.copy(a);
        this.overlay.add(src);
      }
      if (m.to_pos) {
        const dst = owned(new THREE.Mesh(new THREE.BoxGeometry(LEN * 0.97, HGT * 0.95, WID * 0.92),
          new THREE.MeshLambertMaterial({ color: TARGET_COLOR, transparent: true, opacity: .45 })));
        dst.position.copy(b);
        this.overlay.add(dst);
      }
    });
  }

  /** A thin vertical pin above a stack so a slot hidden behind taller stacks can be found. */
  pin(pos, color, top) {
    const at = this.point(pos), h = top + 4 - at.y;
    const stick = owned(new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.12, h),
                                       new THREE.MeshBasicMaterial({ color })));
    stick.position.set(at.x, at.y + h / 2, at.z);
    this.overlay.add(stick);
  }

  hover(e) {
    const r = this.el.getBoundingClientRect();
    this.pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hit = this.raycaster.intersectObjects(this.boxes.children, false)[0];
    this.onHover(hit ? hit.object.userData.container : null, e.clientX - r.left, e.clientY - r.top);
  }

  view3d() {
    if (!this.bounds) return;
    const c = this.bounds.getCenter(new THREE.Vector3()), s = this.bounds.getSize(new THREE.Vector3()).length();
    this.controls.target.copy(c);
    this.camera.position.set(c.x - s * 0.1, s * 0.75, c.z + s * 0.95);
  }

  viewTop() {
    if (!this.bounds) return;
    const c = this.bounds.getCenter(new THREE.Vector3()), s = this.bounds.getSize(new THREE.Vector3()).length();
    this.controls.target.copy(c);
    this.camera.position.set(c.x, s * 1.25, c.z + 0.01);
  }
}
