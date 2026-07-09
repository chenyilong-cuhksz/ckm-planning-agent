import * as THREE from "./vendor/three.module.js";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { PLYLoader } from "./vendor/PLYLoader.js";

let activeViewer = null;

function worldPoint(point) {
  return new THREE.Vector3(Number(point[0]), Number(point[2]), -Number(point[1]));
}

function materialColor(material = "") {
  const value = String(material).toLowerCase();
  const colors = {
    concrete: 0x9aa7b4,
    brick: 0xa85f52,
    plasterboard: 0xd8d1c2,
    wood: 0x9a7148,
    glass: 0x70b7d5,
    ceiling_board: 0xc8c4ad,
    chipboard: 0x9b8d55,
    plywood: 0xb99362,
    marble: 0xd9dde0,
    metal: 0x5f6b78,
    very_dry_ground: 0xc1a46d,
    medium_dry_ground: 0x8b7c55,
    wet_ground: 0x556f64
  };
  return colors[value] ?? 0x8793a0;
}

function valueColor(value, minimum, maximum) {
  const t = THREE.MathUtils.clamp((value - minimum) / Math.max(maximum - minimum, 1e-9), 0, 1);
  const color = new THREE.Color();
  if (t < 0.25) return color.lerpColors(new THREE.Color(0x3157b7), new THREE.Color(0x38a7d0), t / 0.25);
  if (t < 0.5) return color.lerpColors(new THREE.Color(0x38a7d0), new THREE.Color(0x7bcf8e), (t - 0.25) / 0.25);
  if (t < 0.75) return color.lerpColors(new THREE.Color(0x7bcf8e), new THREE.Color(0xf0cf62), (t - 0.5) / 0.25);
  return color.lerpColors(new THREE.Color(0xf0cf62), new THREE.Color(0xc74b42), (t - 0.75) / 0.25);
}

function inferredGridSpacing(points, axis, fallback) {
  const values = Array.from(new Set(points.map((point) => Number(point[axis]).toFixed(6))))
    .map(Number)
    .filter(Number.isFinite)
    .sort((left, right) => left - right);
  const deltas = [];
  for (let index = 1; index < values.length; index += 1) {
    const delta = values[index] - values[index - 1];
    if (delta > 1e-6) deltas.push(delta);
  }
  if (!deltas.length) return fallback;
  deltas.sort((left, right) => left - right);
  return deltas[Math.min(Math.floor(deltas.length * 0.15), deltas.length - 1)];
}

function addPrimitive(group, item, bounds) {
  let x0;
  let x1;
  let y0;
  let y1;
  if (item.kind === "bbox") {
    [x0, x1] = item.x.map(Number);
    [y0, y1] = item.y.map(Number);
  } else {
    const points = item.points || [];
    if (!points.length) return;
    const xs = points.map((point) => Number(point[0]));
    const ys = points.map((point) => Number(point[1]));
    x0 = Math.min(...xs);
    x1 = Math.max(...xs);
    y0 = Math.min(...ys);
    y1 = Math.max(...ys);
  }
  const zExtent = item.z || bounds.z;
  const z0 = Number(zExtent[0]);
  const z1 = Math.max(Number(zExtent[1]), z0 + 0.1);
  const geometry = new THREE.BoxGeometry(Math.max(x1 - x0, 0.05), z1 - z0, Math.max(y1 - y0, 0.05));
  const material = new THREE.MeshStandardMaterial({
    color: materialColor(item.material),
    roughness: 0.88,
    metalness: String(item.material || "").toLowerCase().includes("metal") ? 0.35 : 0.02,
    transparent: item.category === "glass",
    opacity: item.category === "glass" ? 0.48 : 0.92
  });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.position.set((x0 + x1) / 2, (z0 + z1) / 2, -(y0 + y1) / 2);
  group.add(mesh);
}

async function addMeshes(group, meshes) {
  const loader = new PLYLoader();
  const transform = new THREE.Matrix4().set(
    1, 0, 0, 0,
    0, 0, 1, 0,
    0, -1, 0, 0,
    0, 0, 0, 1
  );
  await Promise.all(meshes.map((item) => new Promise((resolve) => {
    loader.load(
      item.url,
      (geometry) => {
        geometry.applyMatrix4(transform);
        geometry.computeVertexNormals();
        const mesh = new THREE.Mesh(
          geometry,
          new THREE.MeshStandardMaterial({
            color: materialColor(item.material),
            roughness: 0.86,
            metalness: String(item.material || "").toLowerCase().includes("metal") ? 0.38 : 0.03,
            side: THREE.DoubleSide
          })
        );
        mesh.name = item.label || item.component_id;
        group.add(mesh);
        resolve();
      },
      undefined,
      () => resolve()
    );
  })));
}

async function addTexturePlane(group, payload, verticalOffset = 0.035) {
  if (!payload?.texture_data_uri || !Array.isArray(payload.extent) || payload.extent.length < 4) return false;
    const [xMin, xMax, yMin, yMax] = payload.extent.map(Number);
    const width = Math.max(xMax - xMin, 1e-6);
    const depth = Math.max(yMax - yMin, 1e-6);
    const texture = await new Promise((resolve) => {
      new THREE.TextureLoader().load(payload.texture_data_uri, resolve, undefined, () => resolve(null));
    });
    if (!texture) return false;
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.minFilter = THREE.NearestFilter;
    texture.magFilter = THREE.NearestFilter;
    texture.generateMipmaps = false;
    const material = new THREE.MeshBasicMaterial({
      map: texture,
      transparent: true,
      alphaTest: 0.015,
      depthWrite: false,
      side: THREE.DoubleSide,
      toneMapped: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1
    });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(width, depth), material);
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.set(
      (xMin + xMax) / 2,
      Number(payload.altitude_m || 0) + Math.max(Math.min(width, depth) / 8000, verticalOffset),
      -(yMin + yMax) / 2
    );
    mesh.renderOrder = 3;
    group.add(mesh);
    return true;
}

async function addCoverage(group, coverage, sceneSpan) {
  if (await addTexturePlane(group, coverage)) {
    return;
  }
  const points = coverage?.points || [];
  if (!points.length) return;
  const [minimum, maximum] = coverage.value_range || [0, 1];
  const suppliedCell = coverage.cell_size || [];
  const fallback = sceneSpan / 120;
  const inferredX = inferredGridSpacing(points, 0, fallback);
  const inferredY = inferredGridSpacing(points, 1, fallback);
  const rawCellX = Number(suppliedCell[0]) > 0 ? Number(suppliedCell[0]) : inferredX;
  const rawCellY = Number(suppliedCell[1]) > 0 ? Number(suppliedCell[1]) : inferredY;
  const cellX = Math.max(rawCellX * 1.035, sceneSpan / 1600);
  const cellY = Math.max(rawCellY * 1.035, sceneSpan / 1600);
  const geometry = new THREE.PlaneGeometry(cellX, cellY);
  const material = new THREE.MeshBasicMaterial({
    color: 0xffffff,
    transparent: false,
    opacity: 1.0,
    depthWrite: false,
    side: THREE.DoubleSide,
    toneMapped: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1
  });
  const tiles = new THREE.InstancedMesh(geometry, material, points.length);
  const rotation = new THREE.Quaternion().setFromEuler(new THREE.Euler(-Math.PI / 2, 0, 0));
  const scale = new THREE.Vector3(1, 1, 1);
  const matrix = new THREE.Matrix4();
  points.forEach((point, index) => {
    const world = worldPoint(point);
    world.y += Math.max(Math.min(cellX, cellY) * 0.025, 0.035);
    matrix.compose(world, rotation, scale);
    tiles.setMatrixAt(index, matrix);
    tiles.setColorAt(index, valueColor(Number(point[3]), minimum, maximum));
  });
  tiles.instanceMatrix.needsUpdate = true;
  if (tiles.instanceColor) tiles.instanceColor.needsUpdate = true;
  tiles.renderOrder = 3;
  group.add(tiles);
}

function addCorridor(group, pathPoints, width) {
  if (!Array.isArray(pathPoints) || pathPoints.length < 2 || width <= 0) return;
  const vertices = [];
  const indices = [];
  const half = width / 2;
  const worlds = pathPoints.map(worldPoint);
  worlds.forEach((point, index) => {
    const previous = worlds[Math.max(0, index - 1)];
    const next = worlds[Math.min(worlds.length - 1, index + 1)];
    const tangent = next.clone().sub(previous);
    tangent.y = 0;
    if (tangent.lengthSq() < 1e-9) tangent.set(1, 0, 0);
    tangent.normalize();
    const side = new THREE.Vector3(-tangent.z, 0, tangent.x).multiplyScalar(half);
    const lifted = point.clone();
    lifted.y += Math.max(width * 0.015, 0.04);
    const left = lifted.clone().add(side);
    const right = lifted.clone().sub(side);
    vertices.push(left.x, left.y, left.z, right.x, right.y, right.z);
    if (index < worlds.length - 1) {
      const base = index * 2;
      indices.push(base, base + 2, base + 1, base + 1, base + 2, base + 3);
    }
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  const mesh = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
    color: 0x22c55e,
    transparent: true,
    opacity: 0.42,
    side: THREE.DoubleSide,
    depthWrite: false,
    depthTest: false,
    toneMapped: false
  }));
  mesh.renderOrder = 6;
  group.add(mesh);
}

function addPath(group, pathPoints, sceneSpan, labels) {
  if (!Array.isArray(pathPoints) || pathPoints.length < 2) return;
  const worlds = pathPoints.map(worldPoint);
  const radius = Math.max(sceneSpan / 520, 0.08);
  const pathMaterial = new THREE.MeshStandardMaterial({ color: 0xe94747, roughness: 0.55 });
  const up = new THREE.Vector3(0, 1, 0);
  for (let index = 0; index < worlds.length - 1; index += 1) {
    const startPoint = worlds[index];
    const endPoint = worlds[index + 1];
    const direction = endPoint.clone().sub(startPoint);
    const length = direction.length();
    if (length < 1e-9) continue;
    const segment = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, length, 8), pathMaterial);
    segment.position.copy(startPoint).add(endPoint).multiplyScalar(0.5);
    segment.quaternion.setFromUnitVectors(up, direction.normalize());
    group.add(segment);
  }
  const markerRadius = Math.max(sceneSpan / 120, 0.35);
  const start = new THREE.Mesh(new THREE.SphereGeometry(markerRadius, 20, 14), new THREE.MeshStandardMaterial({ color: 0x20a562 }));
  start.position.copy(worlds[0]);
  group.add(start);
  labels.push({ text: "Start", kind: "start", position: worlds[0].clone().add(new THREE.Vector3(0, markerRadius * 1.8, 0)) });
  const goal = new THREE.Mesh(new THREE.OctahedronGeometry(markerRadius * 1.1), new THREE.MeshStandardMaterial({ color: 0xd83d3d }));
  goal.position.copy(worlds[worlds.length - 1]);
  group.add(goal);
  labels.push({ text: "Goal", kind: "goal", position: worlds[worlds.length - 1].clone().add(new THREE.Vector3(0, markerRadius * 1.8, 0)) });
}

function addDevices(group, devices, sceneSpan, labels) {
  const scale = Math.max(sceneSpan / 70, 0.6);
  for (const device of devices || []) {
    let geometry;
    let color;
    if (device.kind === "irs") {
      geometry = new THREE.BoxGeometry(scale * 0.85, scale * 0.85, scale * 0.22);
      color = 0xf2a72f;
    } else if (device.kind === "focus") {
      geometry = new THREE.TorusGeometry(scale * 0.45, scale * 0.10, 8, 28);
      color = 0x22b86d;
    } else if (device.kind === "waypoint") {
      geometry = new THREE.OctahedronGeometry(scale * 0.48);
      color = 0xf59e0b;
    } else {
      geometry = new THREE.ConeGeometry(scale * 0.5, scale * 1.4, 16);
      color = 0x3567d6;
    }
    const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color, roughness: 0.5, metalness: 0.08 }));
    mesh.position.copy(worldPoint(device.position));
    if (device.kind === "irs") {
      mesh.material.depthTest = false;
      mesh.renderOrder = 8;
    }
    if (device.kind === "irs" && Array.isArray(device.orientation_normal_xy)) {
      const normal = new THREE.Vector3(
        Number(device.orientation_normal_xy[0] || 0),
        0,
        -Number(device.orientation_normal_xy[1] || 0)
      );
      if (normal.lengthSq() > 1e-9) {
        normal.normalize();
        mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), normal);
        const arrow = new THREE.ArrowHelper(normal, mesh.position, scale * 1.45, 0x0f766e, scale * 0.38, scale * 0.22);
        arrow.line.material.depthTest = false;
        arrow.cone.material.depthTest = false;
        arrow.line.renderOrder = 9;
        arrow.cone.renderOrder = 9;
        arrow.name = `${device.label || "IRS"} normal`;
        group.add(arrow);
      }
    }
    if (device.kind === "bs") mesh.position.y += scale * 0.7;
    mesh.name = device.label || device.kind || "device";
    group.add(mesh);
    labels.push({
      text: device.label || ({ bs: "BS", irs: "IRS", focus: "Phase focus", waypoint: "Waypoint" }[device.kind] || "Node"),
      kind: device.kind || "device",
      position: mesh.position.clone().add(new THREE.Vector3(0, scale * 1.05, 0))
    });
  }
}

function addWorldLabels(container, labelItems) {
  if (!labelItems.length) return [];
  const layer = document.createElement("div");
  layer.className = "three-label-layer";
  const labels = labelItems.map((item) => {
    const element = document.createElement("span");
    element.className = `three-world-label label-${item.kind}`;
    element.textContent = item.text;
    layer.appendChild(element);
    return { ...item, element };
  });
  container.appendChild(layer);
  return labels;
}

function updateWorldLabels(labels, camera, renderer) {
  const width = renderer.domElement.clientWidth;
  const height = renderer.domElement.clientHeight;
  for (const label of labels) {
    const projected = label.position.clone().project(camera);
    const visible = projected.z >= -1 && projected.z <= 1;
    label.element.hidden = !visible;
    if (!visible) continue;
    label.element.style.transform = `translate(-50%, -100%) translate(${(projected.x * 0.5 + 0.5) * width}px, ${(-projected.y * 0.5 + 0.5) * height}px)`;
  }
}

function addLegend(container, coverage) {
  if (!coverage?.points?.length && !coverage?.texture_data_uri) return;
  const legend = document.createElement("div");
  legend.className = "three-legend";
  const [minimum, maximum] = coverage.value_range || [0, 1];
  legend.innerHTML = `<strong>${coverage.label || "Coverage"}</strong><span>${maximum.toFixed(1)}</span><i></i><span>${minimum.toFixed(1)}</span>`;
  container.appendChild(legend);
}

function addMaterialLegend(container, sceneData) {
  const materials = Array.from(new Set([
    ...(sceneData.meshes || []).map((item) => String(item.material || "unknown")),
    ...(sceneData.primitives || []).map((item) => String(item.material || "unknown"))
  ])).filter(Boolean);
  if (!materials.length) return;
  const legend = document.createElement("div");
  legend.className = "material-legend";
  const title = document.createElement("strong");
  title.textContent = "Materials";
  legend.appendChild(title);
  materials.slice(0, 10).forEach((material) => {
    const row = document.createElement("span");
    const swatch = document.createElement("i");
    swatch.style.backgroundColor = `#${materialColor(material).toString(16).padStart(6, "0")}`;
    const label = document.createElement("em");
    label.textContent = material;
    row.append(swatch, label);
    legend.appendChild(row);
  });
  container.appendChild(legend);
}

function addElementLegend(container, overlay) {
  const kinds = new Set((overlay.devices || []).map((item) => item.kind || "device"));
  const items = [];
  if (kinds.has("bs")) items.push(["bs", "Base station"]);
  if (kinds.has("irs")) items.push(["irs", "IRS node"]);
  if ((overlay.devices || []).some((item) => item.kind === "irs" && Array.isArray(item.orientation_normal_xy))) {
    items.push(["irs-normal", "IRS normal"]);
  }
  if (kinds.has("focus")) items.push(["focus", "Phase focus"]);
  if (kinds.has("waypoint")) items.push(["waypoint", "Required waypoint"]);
  if ((overlay.path_points || []).length >= 2) {
    items.push(["path", "UAV path"], ["corridor", "Feasible corridor"], ["start", "Start"], ["goal", "Goal"]);
  }
  if (!items.length) return;
  const legend = document.createElement("div");
  legend.className = "element-legend";
  const title = document.createElement("strong");
  title.textContent = "Key elements";
  legend.appendChild(title);
  for (const [kind, label] of items) {
    const row = document.createElement("span");
    const swatch = document.createElement("i");
    swatch.className = `element-${kind}`;
    const text = document.createElement("em");
    text.textContent = label;
    row.append(swatch, text);
    legend.appendChild(row);
  }
  container.appendChild(legend);
}

function makeToolbar(container, controls, camera, resetCamera, coverageGroup) {
  const toolbar = document.createElement("div");
  toolbar.className = "three-toolbar";
  const resetButton = document.createElement("button");
  resetButton.type = "button";
  resetButton.textContent = "R";
  resetButton.title = "Reset view";
  resetButton.addEventListener("click", resetCamera);
  const topButton = document.createElement("button");
  topButton.type = "button";
  topButton.textContent = "T";
  topButton.title = "Top view";
  topButton.addEventListener("click", () => {
    const target = controls.target.clone();
    const distance = camera.position.distanceTo(target);
    camera.position.set(target.x, target.y + distance, target.z + 0.001);
    camera.up.set(0, 0, -1);
    controls.update();
  });
  const coverageButton = document.createElement("button");
  coverageButton.type = "button";
  coverageButton.textContent = "C";
  coverageButton.title = "Toggle coverage";
  coverageButton.classList.toggle("active", coverageGroup.visible);
  coverageButton.addEventListener("click", () => {
    coverageGroup.visible = !coverageGroup.visible;
    coverageButton.classList.toggle("active", coverageGroup.visible);
  });
  toolbar.append(resetButton, topButton, coverageButton);
  container.appendChild(toolbar);
}

async function show(container, config) {
  if (activeViewer) activeViewer.dispose();
  container.replaceChildren();
  container.classList.add("three-active");
  const sceneData = await fetch(`/api/scenes/${encodeURIComponent(config.sceneId)}/viewer`).then((response) => {
    if (!response.ok) throw new Error("3D scene data failed to load");
    return response.json();
  });
  const bounds = sceneData.bounds;
  const width = Math.max(bounds.x[1] - bounds.x[0], 1);
  const depth = Math.max(bounds.y[1] - bounds.y[0], 1);
  const height = Math.max(bounds.z[1] - bounds.z[0], 1);
  const span = Math.max(width, depth, height);
  const center = new THREE.Vector3((bounds.x[0] + bounds.x[1]) / 2, (bounds.z[0] + bounds.z[1]) / 2, -(bounds.y[0] + bounds.y[1]) / 2);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xf5f7fa);
  scene.fog = new THREE.Fog(0xf5f7fa, span * 2.6, span * 7.0);
  const camera = new THREE.PerspectiveCamera(44, 1, Math.max(span / 5000, 0.01), span * 20);
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  container.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.screenSpacePanning = true;
  controls.target.copy(center);
  controls.minDistance = span * 0.08;
  controls.maxDistance = span * 10;

  scene.add(new THREE.HemisphereLight(0xffffff, 0x5f6b78, 2.0));
  const keyLight = new THREE.DirectionalLight(0xffffff, 2.2);
  keyLight.position.set(center.x + span, center.y + span * 1.6, center.z + span * 0.8);
  scene.add(keyLight);

  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(width * 1.08, depth * 1.08),
    new THREE.MeshStandardMaterial({ color: 0xe7ebef, roughness: 1.0, metalness: 0.0 })
  );
  ground.rotation.x = -Math.PI / 2;
  ground.position.set(center.x, bounds.z[0] - 0.03, center.z);
  scene.add(ground);
  const grid = new THREE.GridHelper(span * 1.08, Math.min(40, Math.max(10, Math.round(span / 5))), 0x8a98a8, 0xc9d1da);
  grid.position.set(center.x, bounds.z[0], center.z);
  grid.scale.set(width / span, 1, depth / span);
  scene.add(grid);

  const structureGroup = new THREE.Group();
  scene.add(structureGroup);
  if (sceneData.meshes?.length) await addMeshes(structureGroup, sceneData.meshes);
  else for (const primitive of sceneData.primitives || []) addPrimitive(structureGroup, primitive, bounds);

  const overlay = config.overlay || {};
  const labelItems = [];
  const coverageGroup = new THREE.Group();
  await addCoverage(coverageGroup, overlay.coverage, span);
  scene.add(coverageGroup);
  const routeGroup = new THREE.Group();
  const corridorTextured = await addTexturePlane(routeGroup, overlay.corridor, 0.065);
  addCorridor(routeGroup, overlay.path_points || [], Number(overlay.corridor_width_m || 0));
  addPath(routeGroup, overlay.path_points || [], span, labelItems);
  addDevices(routeGroup, overlay.devices || [], span, labelItems);
  scene.add(routeGroup);

  const initialPosition = new THREE.Vector3(center.x + span * 1.25, center.y + span * 0.95, center.z + span * 1.35);
  const resetCamera = () => {
    camera.up.set(0, 1, 0);
    camera.position.copy(initialPosition);
    controls.target.copy(center);
    controls.update();
  };
  resetCamera();
  makeToolbar(container, controls, camera, resetCamera, coverageGroup);
  addLegend(container, overlay.coverage);
  addMaterialLegend(container, sceneData);
  addElementLegend(container, overlay);
  const worldLabels = addWorldLabels(container, labelItems);

  const resize = () => {
    const rect = container.getBoundingClientRect();
    const nextWidth = Math.max(Math.round(rect.width), 320);
    const nextHeight = Math.max(Math.round(rect.height), 320);
    renderer.setSize(nextWidth, nextHeight, false);
    camera.aspect = nextWidth / nextHeight;
    camera.updateProjectionMatrix();
  };
  const observer = new ResizeObserver(resize);
  observer.observe(container);
  resize();
  let frame = 0;
  const animate = () => {
    controls.update();
    renderer.render(scene, camera);
    updateWorldLabels(worldLabels, camera, renderer);
    frame = requestAnimationFrame(animate);
  };
  animate();

  activeViewer = {
    container,
    dispose() {
      cancelAnimationFrame(frame);
      observer.disconnect();
      controls.dispose();
      renderer.dispose();
      scene.traverse((object) => {
        object.geometry?.dispose?.();
        if (Array.isArray(object.material)) object.material.forEach((material) => material.dispose?.());
        else object.material?.dispose?.();
      });
      container.classList.remove("three-active");
      container.replaceChildren();
    }
  };
}

function hide(container) {
  if (activeViewer?.container === container) activeViewer.dispose();
}

window.ckmThreeViewer = { show, hide };
window.dispatchEvent(new Event("ckm-three-ready"));
