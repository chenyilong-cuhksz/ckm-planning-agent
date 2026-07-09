const map = L.map("map", { zoomControl: true }).setView([31.2304, 121.4737], 15);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19,
  attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>'
}).addTo(map);

const drawButton = document.querySelector("#drawBoundsButton");
const drawHint = document.querySelector("#drawHint");
const importButton = document.querySelector("#importOsmButton");
const downloadLink = document.querySelector("#downloadOsmLink");
const status = document.querySelector("#importStatus");
const areaSummary = document.querySelector("#areaSummary");
const descriptionInput = document.querySelector("#descriptionInput");
const osmFileInput = document.querySelector("#osmFileInput");
const uploadOsmButton = document.querySelector("#uploadOsmButton");
const inputs = {
  west: document.querySelector("#westInput"),
  south: document.querySelector("#southInput"),
  east: document.querySelector("#eastInput"),
  north: document.querySelector("#northInput")
};

let drawing = false;
let startPoint = null;
let selection = null;

function bboxFromInputs() {
  const bbox = Object.fromEntries(Object.entries(inputs).map(([key, element]) => [key, Number(element.value)]));
  if (!Object.values(bbox).every(Number.isFinite) || bbox.west >= bbox.east || bbox.south >= bbox.north) {
    throw new Error("Draw a valid area or enter complete coordinates first.");
  }
  return bbox;
}

function bboxSize(bbox) {
  const latitude = (bbox.south + bbox.north) / 2;
  const width = (bbox.east - bbox.west) * 111320 * Math.max(Math.cos(latitude * Math.PI / 180), 0.05);
  const height = (bbox.north - bbox.south) * 110540;
  return { width, height, area: width * height };
}

function osmApiUrl(bbox) {
  return `https://api.openstreetmap.org/api/0.6/map?bbox=${bbox.west},${bbox.south},${bbox.east},${bbox.north}`;
}

function osmFilenameForBbox(bbox) {
  return `osm_${bbox.south.toFixed(5)}_${bbox.west.toFixed(5)}_${bbox.north.toFixed(5)}_${bbox.east.toFixed(5)}.osm`
    .replace(/-/g, "m");
}

async function fetchOsmBlob(bbox) {
  const response = await fetch(osmApiUrl(bbox), { mode: "cors" });
  if (!response.ok) throw new Error(`OpenStreetMap export failed (HTTP ${response.status})`);
  const blob = await response.blob();
  if (!blob.size) throw new Error("OpenStreetMap returned an empty file.");
  if (blob.size > 50 * 1024 * 1024) throw new Error("The OSM file exceeds 50 MB. Select a smaller area.");
  return blob;
}

async function uploadOsmFile(blob, filename) {
  const formData = new FormData();
  formData.append("file", new File([blob], filename || "openstreetmap_extract.osm", { type: "application/xml" }));
  formData.append("description", descriptionInput.value.trim());
  formData.append("unit", "m");
  formData.append("up_axis", "z");
  const response = await fetch("/api/scene-imports", { method: "POST", body: formData });
  const data = await response.json();
  if (!response.ok) {
    const detail = data.details ? ` ${typeof data.details === "string" ? data.details : JSON.stringify(data.details)}` : "";
    throw new Error(`${data.error || "OSM import failed"}${detail}`);
  }
  return data;
}

async function importOsmViaBackend(bbox) {
  const response = await fetch("/api/osm/import", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...bbox, description: descriptionInput.value.trim() })
  });
  const data = await response.json();
  if (!response.ok) {
    const detail = data.details ? ` ${typeof data.details === "string" ? data.details : JSON.stringify(data.details)}` : "";
    throw new Error(`${data.error || "OSM import failed"}${detail}`);
  }
  return data;
}

function heightSourceSummary(data) {
  const sources = data.geometry?.source_info?.height_sources || {};
  const parts = [];
  if (sources.height) parts.push(`${sources.height} height tag${sources.height === 1 ? "" : "s"}`);
  if (sources["building:levels"]) parts.push(`${sources["building:levels"]} level tag${sources["building:levels"] === 1 ? "" : "s"}`);
  if (sources.estimated_by_building_type) parts.push(`${sources.estimated_by_building_type} estimated`);
  return parts.length ? ` Heights: ${parts.join(", ")}.` : "";
}

function returnImportToMain(data) {
  const buildingCount = data.geometry?.source_info?.building_count || 0;
  const heightSummary = heightSourceSummary(data);
  if (window.opener && !window.opener.closed) {
    status.textContent = `Converted ${buildingCount} buildings and sent them back to the CKM Planning Agent page.${heightSummary}`;
    window.opener.postMessage({ type: "ckm-osm-import-ready", payload: data }, window.location.origin);
    window.opener.focus();
  } else {
    status.textContent = `Converted ${buildingCount} buildings.${heightSummary} No CKM Planning Agent main page was detected; upload the downloaded OSM file from the main page.`;
  }
  status.className = "status-line success";
}

function updateLinksAndSummary() {
  try {
    const bbox = bboxFromInputs();
    const size = bboxSize(bbox);
    areaSummary.textContent = `${size.width.toFixed(0)} m x ${size.height.toFixed(0)} m, approx. ${(size.area / 1e6).toFixed(3)} km2`;
    downloadLink.href = osmApiUrl(bbox);
    const tooLarge = size.width > 2500 || size.height > 2500 || size.area > 4e6;
    areaSummary.classList.toggle("error", tooLarge);
    importButton.disabled = tooLarge;
    if (tooLarge) areaSummary.textContent += ", area too large; zoom in";
  } catch {
    areaSummary.textContent = "No area selected";
    downloadLink.href = "#";
    importButton.disabled = true;
  }
}

function applyBounds(bounds, fit = false) {
  const west = bounds.getWest();
  const south = bounds.getSouth();
  const east = bounds.getEast();
  const north = bounds.getNorth();
  for (const [key, value] of Object.entries({ west, south, east, north })) {
    inputs[key].value = value.toFixed(6);
  }
  if (selection) selection.remove();
  selection = L.rectangle(bounds, {
    color: "#167c6c",
    weight: 2,
    fillColor: "#42b89f",
    fillOpacity: 0.14
  }).addTo(map);
  if (fit) map.fitBounds(bounds, { padding: [28, 28] });
  updateLinksAndSummary();
}

function setDrawing(active) {
  drawing = active;
  startPoint = null;
  drawButton.textContent = active ? "Cancel drawing" : "Draw bounds";
  drawButton.classList.toggle("secondary", active);
  drawHint.hidden = !active;
  map.getContainer().style.cursor = active ? "crosshair" : "";
  if (!active) map.dragging.enable();
}

drawButton.addEventListener("click", () => setDrawing(!drawing));
map.on("mousedown", (event) => {
  if (!drawing) return;
  startPoint = event.latlng;
  map.dragging.disable();
  if (selection) selection.remove();
  selection = L.rectangle(L.latLngBounds(startPoint, startPoint), {
    color: "#167c6c", weight: 2, fillColor: "#42b89f", fillOpacity: 0.14
  }).addTo(map);
});
map.on("mousemove", (event) => {
  if (drawing && startPoint && selection) selection.setBounds(L.latLngBounds(startPoint, event.latlng));
});
map.on("mouseup", (event) => {
  if (!drawing || !startPoint) return;
  applyBounds(L.latLngBounds(startPoint, event.latlng));
  setDrawing(false);
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && drawing) setDrawing(false);
});

Object.values(inputs).forEach((element) => element.addEventListener("change", () => {
  try {
    const bbox = bboxFromInputs();
    applyBounds(L.latLngBounds([bbox.south, bbox.west], [bbox.north, bbox.east]), true);
  } catch {
    updateLinksAndSummary();
  }
}));

downloadLink.addEventListener("click", async (event) => {
  event.preventDefault();
  if (downloadLink.getAttribute("href") === "#") {
    status.textContent = "Draw a valid area first.";
    status.className = "status-line error";
    return;
  }
  status.textContent = "Downloading OSM from OpenStreetMap.";
  status.className = "status-line";
  try {
    const bbox = bboxFromInputs();
    const blob = await fetchOsmBlob(bbox);
    const objectUrl = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = objectUrl;
    anchor.download = osmFilenameForBbox(bbox);
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
    status.textContent = `OSM file generated (${(blob.size / 1024).toFixed(1)} KB).`;
    status.className = "status-line success";
  } catch (error) {
    window.open(osmApiUrl(bboxFromInputs()), "_blank", "noopener");
    status.textContent = `${error.message} The raw OSM export was opened in a new tab; save it and load it below.`;
    status.className = "status-line error";
  }
});

importButton.addEventListener("click", async () => {
  let bbox;
  try {
    bbox = bboxFromInputs();
  } catch (error) {
    status.textContent = error.message;
    status.className = "status-line error";
    return;
  }
  importButton.disabled = true;
  importButton.textContent = "Downloading and converting...";
  status.textContent = "Fetching OpenStreetMap buildings and generating local 3D meshes.";
  status.className = "status-line";
  try {
    const data = await importOsmViaBackend(bbox);
    returnImportToMain(data);
  } catch (error) {
    status.textContent = error.message;
    status.className = "status-line error";
  } finally {
  importButton.textContent = "Load into CKM Planning Agent";
    updateLinksAndSummary();
  }
});

uploadOsmButton.addEventListener("click", async () => {
  const file = osmFileInput.files?.[0];
  if (!file) {
    status.textContent = "Select an .osm file first.";
    status.className = "status-line error";
    return;
  }
  uploadOsmButton.disabled = true;
  uploadOsmButton.textContent = "Converting...";
  status.textContent = "Converting local OSM buildings into a scene draft.";
  status.className = "status-line";
  try {
    returnImportToMain(await uploadOsmFile(file, file.name));
  } catch (error) {
    status.textContent = error.message;
    status.className = "status-line error";
  } finally {
    uploadOsmButton.disabled = false;
    uploadOsmButton.textContent = "Load selected OSM";
  }
});

applyBounds(L.latLngBounds([31.2268, 121.4685], [31.2335, 121.4785]), true);
