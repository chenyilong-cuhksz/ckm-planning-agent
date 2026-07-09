const form = document.querySelector("#ckmForm");
const sceneSelect = document.querySelector("#sceneSelect");
const boundsStrip = document.querySelector("#boundsStrip");
const engineBadge = document.querySelector("#engineBadge");
const apiConnectButton = document.querySelector("#apiConnectButton");
const apiDisconnectButton = document.querySelector("#apiDisconnectButton");
const apiStatus = document.querySelector("#apiStatus");
const sceneFileInput = document.querySelector("#sceneFileInput");
const mapSourceButton = document.querySelector("#mapSourceButton");
const sceneAnalyzeButton = document.querySelector("#sceneAnalyzeButton");
const sceneBuildButton = document.querySelector("#sceneBuildButton");
const sceneAddObjectButton = document.querySelector("#sceneAddObjectButton");
const sceneEditPlanButton = document.querySelector("#sceneEditPlanButton");
const sceneObjectToggleButton = document.querySelector("#sceneObjectToggleButton");
const sceneImportStatus = document.querySelector("#sceneImportStatus");
const sceneEditStatus = document.querySelector("#sceneEditStatus");
const sceneProposal = document.querySelector("#sceneProposal");
const scenePreview = document.querySelector("#scenePreview");
const sceneProposalSummary = document.querySelector("#sceneProposalSummary");
const sceneAgentPanel = document.querySelector("#sceneAgentPanel");
const sceneAgentStatusBadge = document.querySelector("#sceneAgentStatusBadge");
const sceneAgentCheckButton = document.querySelector("#sceneAgentCheckButton");
const sceneAgentApplyButton = document.querySelector("#sceneAgentApplyButton");
const sceneAgentStatus = document.querySelector("#sceneAgentStatus");
const sceneAgentReport = document.querySelector("#sceneAgentReport");
const sceneObjectEditor = document.querySelector("#sceneObjectEditor");
const structureButton = document.querySelector("#structureButton");
const wallIndexButton = document.querySelector("#wallIndexButton");
const blindspotScanButton = document.querySelector("#blindspotScanButton");
const taskButtons = document.querySelectorAll("[data-task]");
const taskStepDot = document.querySelector("#taskStepDot");
const agentPanel = document.querySelector("#agentPanel");
const agentStepButton = document.querySelector("#agentStepButton");
const agentStatus = document.querySelector("#agentStatus");
const agentStatusBadge = document.querySelector("#agentStatusBadge");
const agentTrace = document.querySelector("#agentTrace");
const agentSelfCheckOptions = document.querySelector("#agentSelfCheckOptions");
const workflowPanel = document.querySelector("#workflowPanel");
const workflowTitle = document.querySelector("#workflowTitle");
const workflowPlanButton = document.querySelector("#workflowPlanButton");
const workflowResetButton = document.querySelector("#workflowResetButton");
const workflowSolveButton = document.querySelector("#workflowSolveButton");
const workflowStatus = document.querySelector("#workflowStatus");
const moduleChain = document.querySelector("#moduleChain");
const sharedConfig = document.querySelector(".shared-config");
const candidateConfig = document.querySelector(".candidate-config");
const optimizerConfig = document.querySelector("#optimizerConfig");
const bsConfig = document.querySelector("#bsConfig");
const irsConfig = document.querySelector("#irsConfig");
const uavConfig = document.querySelector("#uavConfig");
const uavCandidateConfig = document.querySelector("#uavCandidateConfig");
const uavOptimizerConfig = document.querySelector("#uavOptimizerConfig");
const irsCkmExtras = document.querySelector("#irsCkmExtras");
const uavCkmExtras = document.querySelector("#uavCkmExtras");
const candidateRegionConfig = document.querySelector("#candidateRegionConfig");
const candidateWallConfig = document.querySelector("#candidateWallConfig");
const candidateExplicitConfig = document.querySelector("#candidateExplicitConfig");
const explicitTargetConfig = document.querySelector("#explicitTargetConfig");
const bsRectangularTargetConfig = document.querySelector("#bsRectangularTargetConfig");
const irsRectangularTargetConfig = document.querySelector("#irsRectangularTargetConfig");
const optimizerConfigHint = document.querySelector("#optimizerConfigHint");
const statusText = document.querySelector("#statusText");
const resultTitle = document.querySelector("#resultTitle");
const statGrid = document.querySelector("#statGrid");
const mapFrame = document.querySelector(".map-frame");
const mapImage = document.querySelector("#mapImage");
const threeViewport = document.querySelector("#threeViewport");
const emptyState = document.querySelector("#emptyState");
const messageLog = document.querySelector("#messageLog");
const sceneReproPanel = document.querySelector("#sceneReproPanel");
const sceneReproText = document.querySelector("#sceneReproText");
const saveSceneReproButton = document.querySelector("#saveSceneReproButton");
const copySceneReproButton = document.querySelector("#copySceneReproButton");
const deploymentReproPanel = document.querySelector("#deploymentReproPanel");
const deploymentReproText = document.querySelector("#deploymentReproText");
const saveDeploymentReproButton = document.querySelector("#saveDeploymentReproButton");
const copyDeploymentReproButton = document.querySelector("#copyDeploymentReproButton");
const irsWallMountOption = document.querySelector("#irsWallMountOption");
const candidateWallReferenceField = document.querySelector("#candidateWallReferenceField");
const qualityThresholdLabel = document.querySelector("#qualityThresholdLabel");
const displayFloorLabel = document.querySelector("#displayFloorLabel");
const receiverHeightField = document.querySelector("#receiverHeightField");
const receiverGridLabel = document.querySelector("#receiverGridLabel");
const viewButtons = document.querySelectorAll(".view-toggle button");

function orderModuleConfigSections() {
  const ordered = [
    explicitTargetConfig,
    bsConfig,
    irsConfig,
    uavConfig,
    candidateConfig,
    uavCandidateConfig,
    sharedConfig,
    optimizerConfig,
    uavOptimizerConfig,
    agentPanel
  ];
  let reference = moduleChain.nextSibling;
  ordered.forEach((section) => {
    if (!section) return;
    workflowPanel.insertBefore(section, reference);
    reference = section.nextSibling;
  });
}

orderModuleConfigSections();

sceneImportStatus.textContent = "Import STL / PLY / OSM files, edit materials, or select an online map area for scene preparation.";

const stageControls = {
  target: {
    select: document.querySelector("#targetModule"),
    description: document.querySelector("#targetModuleDescription")
  },
  candidate: {
    select: document.querySelector("#candidateModule"),
    description: document.querySelector("#candidateModuleDescription")
  },
  ckm: {
    select: document.querySelector("#ckmModule"),
    description: document.querySelector("#ckmModuleDescription")
  },
  optimizer: {
    select: document.querySelector("#optimizerModule"),
    description: document.querySelector("#optimizerModuleDescription")
  }
};

let scenes = [];
let activeScene = null;
let activeTask = "";
let moduleCatalog = null;
let apiConnected = false;
let currentSceneImportId = "";
let currentSceneProposal = null;
let currentSceneGeometry = null;
let currentImages = { structure: "", material: "", structure3d: "", blind: "", deployment: "", deployment3d: "" };
let current3DData = { structure3d: null, deployment3d: null };
let currentView = "structure";
let pendingSceneReproConfig = null;
let pendingDeploymentReproConfig = null;
let currentAgentSessionId = "";
const SOLVE_TIMEOUT_MS = 15 * 60 * 1000;
const SCENE_OBJECT_COLLAPSE_LIMIT = 6;
let sceneObjectEditorExpanded = false;
let latestSceneAgentReport = null;
let latestSceneEditInstruction = "";
let lastQualityMetric = "rx_power";
let latestAgentSession = null;
let selfCheckUserOverride = false;

function resetAgentSessionState(message = "Configure the four modules, then run direct optimization or enable self-check planning.") {
  currentAgentSessionId = "";
  latestAgentSession = null;
  if (agentTrace) {
    agentTrace.hidden = true;
    agentTrace.innerHTML = "";
  }
  if (agentStatusBadge) {
    agentStatusBadge.textContent = "idle";
    agentStatusBadge.classList.remove("connected", "error");
  }
  if (agentStatus) {
    agentStatus.textContent = message;
    agentStatus.classList.remove("error");
  }
}

function selfCheckEnabled() {
  return Boolean(input("optimizer_self_check")?.checked);
}

function requirementRequestsSelfCheck() {
  return Boolean(parseRequirementHints(input("deployment_requirement").value).selfCheck);
}

function numberFromToken(token) {
  const text = String(token || "").trim().toLowerCase();
  const words = {
    one: 1,
    two: 2,
    three: 3,
    four: 4,
    five: 5,
    six: 6,
    seven: 7,
    eight: 8,
    "\u4e00": 1,
    "\u4e8c": 2,
    "\u4e24": 2,
    "\u4e09": 3,
    "\u56db": 4,
    "\u4e94": 5,
    "\u516d": 6,
    "\u4e03": 7,
    "\u516b": 8
  };
  if (Object.prototype.hasOwnProperty.call(words, text)) return words[text];
  const value = Number(text);
  return Number.isFinite(value) ? value : null;
}

function parseRequirementHints(rawText = "") {
  const text = String(rawText || "").toLowerCase().replace(/[，；。]/g, ",").replace(/[～–—]/g, "~");
  const hints = {};
  hints.selfCheck = /\b(agent|self[-\s]?check|auto[-\s]?check|revise|retry|iterate|iterative)\b/.test(text)
    || /(\u81ea\u68c0|\u81ea\u52a8\u68c0\u6d4b|\u81ea\u52a8\u68c0\u67e5|\u81ea\u52a8\u4f18\u5316|\u81ea\u6211\u66f4\u65b0|\u591a\u8f6e|\u8fed\u4ee3|\u91cd\u8bd5)/.test(text);
  hints.objective = inferRequirementObjective(text);

  const coverageMatch = text.match(/(?:coverage|covered|\u8986\u76d6\u7387|\u8986\u76d6).{0,24}?(\d{1,3}(?:\.\d+)?)\s*%/)
    || text.match(/(?<![\d.])(\d{1,3}(?:\.\d+)?)\s*%/);
  if (coverageMatch) {
    const coverage = Number(coverageMatch[1]);
    if (Number.isFinite(coverage) && coverage > 0 && coverage <= 100) hints.targetCoverage = coverage;
  }

  const meanQualityMatch = text.match(/(?:target\s+mean|mean|average|avg|\u5e73\u5747(?:\u529f\u7387|\u8d28\u91cf|snr|sinr)?).{0,28}?(-?\d+(?:\.\d+)?)/);
  if (meanQualityMatch) {
    const meanQuality = Number(meanQualityMatch[1]);
    if (Number.isFinite(meanQuality)) hints.targetMeanQuality = meanQuality;
  }

  const worstQualityMatch = text.match(/(?:target\s+worst|worst|minimum|min|cell[-\s]?edge|\u6700\u5dee|\u6700\u4f4e|\u6700\u5c0f).{0,28}?(-?\d+(?:\.\d+)?)/);
  if (worstQualityMatch) {
    const worstQuality = Number(worstQualityMatch[1]);
    if (Number.isFinite(worstQuality)) hints.targetWorstQuality = worstQuality;
  }

  const thresholdMatch = text.match(/(-?\d+(?:\.\d+)?)\s*d\s*b\s*m/);
  if (thresholdMatch) hints.thresholdDbm = Number(thresholdMatch[1]);

  const axisPattern = (axis) => new RegExp(`\\b${axis}\\s*=\\s*(-?\\d+(?:\\.\\d+)?)\\s*(?:~|to|\\u81f3|\\u5230)\\s*(-?\\d+(?:\\.\\d+)?)`, "i");
  const xMatch = text.match(axisPattern("x"));
  const yMatch = text.match(axisPattern("y"));
  if (xMatch && yMatch) {
    hints.region = {
      xMin: Number(xMatch[1]),
      xMax: Number(xMatch[2]),
      yMin: Number(yMatch[1]),
      yMax: Number(yMatch[2])
    };
  }

  const receiverHeightMatch = text.match(/(?:sampling height|receiver height|\u91c7\u6837\u9ad8\u5ea6).{0,16}?(-?\d+(?:\.\d+)?)\s*m?/);
  if (receiverHeightMatch) hints.receiverHeight = Number(receiverHeightMatch[1]);

  const gridMatch = text.match(/(?:sampling resolution|receiver grid|sampling grid|grid|\u91c7\u6837\u5206\u8fa8\u7387|\u91c7\u6837\u95f4\u8ddd).{0,20}?(\d+(?:\.\d+)?)\s*(?:\*|x|\u00d7|by)\s*(\d+(?:\.\d+)?)\s*m?/)
    || text.match(/(?:receiver grid|planning grid|grid|\u91c7\u6837\u5206\u8fa8\u7387|\u91c7\u6837\u95f4\u8ddd).{0,20}?(\d+(?:\.\d+)?)\s*m/);
  if (gridMatch) {
    const first = Number(gridMatch[1]);
    const second = Number(gridMatch[2] || gridMatch[1]);
    if (Number.isFinite(first) && Number.isFinite(second)) hints.grid = Math.min(first, second);
  }

  const candidateHeightMatch = text.match(/(\d+(?:\.\d+)?)\s*m\s*(?:\u7684)?\s*(?:\u9ad8\u5ea6)?\s*(?:\u90e8\u7f72|\u653e\u7f6e|\u5b89\u88c5|deploy|mount)/)
    || text.match(/(?:deploy|mount|\u90e8\u7f72|\u653e\u7f6e|\u5b89\u88c5).{0,24}?(?:height|\u9ad8\u5ea6).{0,12}?(\d+(?:\.\d+)?)\s*m/);
  if (candidateHeightMatch) hints.candidateHeight = Number(candidateHeightMatch[1]);

  const spacingMatch = text.match(/(?:candidate spacing|candidate interval|\u5019\u9009\u95f4\u9694|\u5019\u9009\u70b9\u95f4\u9694).{0,16}?(\d+(?:\.\d+)?)\s*m?/);
  if (spacingMatch) hints.candidateSpacing = Number(spacingMatch[1]);

  const countToken = "(\\d+|one|two|three|four|five|six|seven|eight|\\u4e00|\\u4e8c|\\u4e24|\\u4e09|\\u56db|\\u4e94|\\u516d|\\u4e03|\\u516b)";
  const nodeWords = "(?:bs|base stations?|irs|nodes?|\\u57fa\\u7ad9|\\u53cd\\u5c04\\u9762|\\u9762\\u677f|\\u8282\\u70b9)";
  const limitMatch = text.match(new RegExp(`(?:at\\s+most|up\\s+to|no\\s+more\\s+than|max(?:imum)?|\\u6700\\u591a|\\u81f3\\u591a|\\u4e0d\\u8d85\\u8fc7|\\u4e0a\\u9650)\\s*${countToken}\\s*(?:\\u4e2a|\\u53f0|\\u5ea7|\\u9762)?\\s*${nodeWords}`, "i"))
    || text.match(new RegExp(`${countToken}\\s*(?:\\u4e2a|\\u53f0|\\u5ea7|\\u9762)?\\s*${nodeWords}`, "i"));
  if (limitMatch) {
    const value = numberFromToken(limitMatch[1]);
    if (Number.isFinite(value)) hints.maxNodes = Math.min(Math.max(Number(value), 1), 8);
  }

  return hints;
}

function inferRequirementObjective(text) {
  const objective = "(?:maximi[sz]e|optimi[sz]e|improve|increase|boost|enhance|raise|best|highest|\\u6700\\u5927\\u5316|\\u4f18\\u5316|\\u63d0\\u9ad8|\\u63d0\\u5347|\\u589e\\u5f3a|\\u5c3d\\u91cf|\\u6700\\u4f18|\\u6700\\u597d|\\u66f4\\u9ad8|\\u6700\\u9ad8|objective|primary\\s+goal|as\\s+the\\s+goal|\\u4f18\\u5148|\\u4f5c\\u4e3a\\u76ee\\u6807|\\u4e3a\\u76ee\\u6807)";
  const quality = "(?:power|quality|snr|sinr|rx|received|signal|dbm|db|\\u529f\\u7387|\\u8d28\\u91cf|\\u63a5\\u6536|\\u4fe1\\u53f7|\\u4fe1\\u566a|\\u4fe1\\u5e72\\u566a)";
  const worst = "(?:worst(?:[-\\s]?cell)?|minimum|min(?:imum)?|lowest|cell[-\\s]?edge|edge|weakest|\\u6700\\u5dee|\\u6700\\u4f4e|\\u6700\\u5c0f|\\u8fb9\\u7f18|\\u6700\\u5f31|\\u5f31\\u70b9)";
  const mean = "(?:mean|average|avg|\\u5e73\\u5747)";
  const coverage = "(?:coverage|covered|cover(?:age)?[-\\s]?rate|\\u8986\\u76d6\\u7387|\\u8986\\u76d6)";
  const objectiveSpans = Array.from(text.matchAll(new RegExp(objective, "gi")));
  if (!objectiveSpans.length) return null;
  const score = (pattern, window = 42) => {
    let best = -1;
    for (const metric of text.matchAll(new RegExp(pattern, "gi"))) {
      const metricStart = metric.index || 0;
      const metricEnd = metricStart + metric[0].length;
      for (const item of objectiveSpans) {
        const objectiveStart = item.index || 0;
        const objectiveEnd = objectiveStart + item[0].length;
        const gap = Math.max(metricStart - objectiveEnd, objectiveStart - metricEnd, 0);
        if (gap > window) continue;
        let value = 100 - gap;
        if (objectiveStart <= metricStart) value += 5;
        best = Math.max(best, value);
      }
    }
    return best;
  };
  const scores = {
    maximize_coverage: score(coverage),
    maximize_mean_power: Math.max(score(`${mean}.{0,24}${quality}`), score(mean) - 15),
    maximize_worst_power: Math.max(score(`${worst}.{0,24}${quality}`), score(worst) - 15)
  };
  const best = Object.entries(scores).sort((a, b) => b[1] - a[1])[0];
  return best && best[1] >= 0 ? best[0] : null;
}

function applyObjectiveHint(objective) {
  if (!objective || activeTask === "uav") return false;
  const name = activeTask === "irs" ? "irs_deploy_objective" : "bs_objective";
  const select = input(name);
  if (!select || select.value === objective) return false;
  select.value = objective;
  return true;
}

function chooseMultiNodeOptimizer() {
  if (activeTask === "uav") return;
  const select = stageControls.optimizer.select;
  if (!select) return;
  const options = Array.from(select.options).map((option) => option.value);
  const preferred = options.includes("optimizer.greedy_swap")
    ? "optimizer.greedy_swap"
    : options.includes("optimizer.greedy_multi_node")
      ? "optimizer.greedy_multi_node"
      : "";
  if (preferred && (select.value === "optimizer.exhaustive_single_bs" || select.value === "optimizer.exhaustive_single_irs")) {
    select.value = preferred;
  }
}

function applyRequirementHints({ allowSelfCheckAuto = true } = {}) {
  if (!activeTask) return {};
  const hints = parseRequirementHints(input("deployment_requirement").value);
  let changed = false;

  if (hints.selfCheck && allowSelfCheckAuto && !selfCheckUserOverride && !input("optimizer_self_check").checked) {
    input("optimizer_self_check").checked = true;
    changed = true;
  }
  if (applyObjectiveHint(hints.objective)) {
    changed = true;
  }
  if (Number.isFinite(hints.targetCoverage)) {
    setNumber("agent_target_coverage", hints.targetCoverage);
    changed = true;
  }
  if (Number.isFinite(hints.targetMeanQuality)) {
    setNumber("agent_target_mean_quality", hints.targetMeanQuality);
    changed = true;
  }
  if (Number.isFinite(hints.targetWorstQuality)) {
    setNumber("agent_target_worst_quality", hints.targetWorstQuality);
    changed = true;
  }
  if (Number.isFinite(hints.thresholdDbm)) {
    setNumber("coverage_threshold_dbm", hints.thresholdDbm);
    changed = true;
  }
  if (Number.isFinite(hints.receiverHeight) && activeTask !== "uav") {
    setNumber("receiver_height_m", hints.receiverHeight);
    changed = true;
  }
  if (Number.isFinite(hints.grid)) {
    setNumber("receiver_grid_m", hints.grid);
    changed = true;
  }
  if (hints.region && Object.values(hints.region).every(Number.isFinite)) {
    if (activeTask === "bs") {
      setNumber("bs_target_x_min", hints.region.xMin);
      setNumber("bs_target_x_max", hints.region.xMax);
      setNumber("bs_target_y_min", hints.region.yMin);
      setNumber("bs_target_y_max", hints.region.yMax);
    } else if (activeTask === "irs") {
      setNumber("irs_deploy_target_x_min", hints.region.xMin);
      setNumber("irs_deploy_target_x_max", hints.region.xMax);
      setNumber("irs_deploy_target_y_min", hints.region.yMin);
      setNumber("irs_deploy_target_y_max", hints.region.yMax);
    } else if (activeTask === "uav") {
      setNumber("uav_region_x_min", hints.region.xMin);
      setNumber("uav_region_x_max", hints.region.xMax);
      setNumber("uav_region_y_min", hints.region.yMin);
      setNumber("uav_region_y_max", hints.region.yMax);
    }
    if (activeTask !== "uav") {
      setNumber("candidate_region_x_min", hints.region.xMin);
      setNumber("candidate_region_x_max", hints.region.xMax);
      setNumber("candidate_region_y_min", hints.region.yMin);
      setNumber("candidate_region_y_max", hints.region.yMax);
      setNumber("candidate_wall_x_min", hints.region.xMin);
      setNumber("candidate_wall_x_max", hints.region.xMax);
      setNumber("candidate_wall_y_min", hints.region.yMin);
      setNumber("candidate_wall_y_max", hints.region.yMax);
    }
    changed = true;
  }
  if (Number.isFinite(hints.candidateHeight) && activeTask !== "uav") {
    setNumber("candidate_region_height", hints.candidateHeight);
    setNumber("candidate_wall_height", hints.candidateHeight);
    changed = true;
  }
  if (Number.isFinite(hints.candidateSpacing) && activeTask !== "uav") {
    setNumber("candidate_region_spacing", hints.candidateSpacing);
    setNumber("candidate_wall_spacing", hints.candidateSpacing);
    changed = true;
  }
  if (Number.isFinite(hints.maxNodes) && activeTask !== "uav") {
    if (hints.maxNodes > 1) chooseMultiNodeOptimizer();
    setNumber("optimizer_node_count", hints.maxNodes);
    changed = true;
  }

  if (changed) {
    updateSelfCheckControls();
    updateOptimizerConfigVisibility();
  }
  return hints;
}

function updateSelfCheckControls() {
  const enabled = selfCheckEnabled();
  const isUav = activeTask === "uav";
  ["agentCoverageTargetField", "agentMeanTargetField", "agentWorstTargetField"].forEach((id) => {
    const element = document.querySelector(`#${id}`);
    if (element) element.hidden = isUav;
  });
  ["uavRefineGridField", "uavPathSmoothingField"].forEach((id) => {
    const element = document.querySelector(`#${id}`);
    if (element) element.hidden = !isUav;
  });
  const maxGridField = document.querySelector("#uavMaxGridCellsField");
  if (maxGridField) maxGridField.hidden = true;
  agentSelfCheckOptions.hidden = !enabled;
  agentStepButton.disabled = !enabled;
  workflowSolveButton.dataset.label = enabled
    ? (isUav ? "Run trajectory self-check" : "Run self-check optimization")
    : (activeTask === "uav" ? "Run trajectory optimization" : "Run optimization");
  workflowSolveButton.textContent = workflowSolveButton.dataset.label;
  agentStatusBadge.textContent = currentAgentSessionId ? agentStatusBadge.textContent : "idle";
  if (!currentAgentSessionId) {
    const hasTargetText = hasSelfCheckTargets();
    agentStatus.textContent = enabled
      ? (hasTargetText
        ? (isUav
          ? "UAV self-check can spend more compute on grid refinement and path smoothing while preserving feasibility constraints."
          : "Self-check planning will observe optimization metrics and revise the optimizer if targets are not met.")
        : "No self-check targets are set; direct optimization will run.")
      : "Direct optimization will run the configured four-module workflow once.";
    agentStatus.classList.remove("error");
  }
}

const QUALITY_METRICS = {
  rx_power: { label: "Received power dBm", thresholdLabel: "Coverage threshold dBm", displayLabel: "Display floor dBm", threshold: -90, display: -120 },
  snr: { label: "SNR dB", thresholdLabel: "SNR threshold dB", displayLabel: "SNR display floor dB", threshold: 10, display: -20 },
  sinr: { label: "SINR dB", thresholdLabel: "SINR threshold dB", displayLabel: "SINR display floor dB", threshold: 5, display: -20 }
};

const ituMaterials = [
  "concrete", "brick", "plasterboard", "wood", "glass", "ceiling_board",
  "chipboard", "plywood", "marble", "metal", "very_dry_ground",
  "medium_dry_ground", "wet_ground"
];

function input(name) {
  return form.elements[name];
}

function readNumber(name) {
  return Number(input(name).value);
}

function requireNumber(name) {
  const value = readNumber(name);
  if (!Number.isFinite(value)) throw new Error(`Invalid parameter: ${name}`);
  return value;
}

function setNumber(name, value) {
  const number = Number(value);
  input(name).value = Number.isInteger(number) ? String(number) : number.toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
}

function setBusy(button, busy, text) {
  if (!button.dataset.label) button.dataset.label = button.textContent;
  button.disabled = busy;
  button.textContent = busy ? text : button.dataset.label;
}

function writeMessage(message, isError = false) {
  messageLog.textContent = message || "";
  messageLog.classList.toggle("error", isError);
}

function formatMultipartApiError(data, fallback) {
  const message = data?.error || fallback;
  if (data?.details === undefined || data.details === null || data.details === "") return message;
  const details = typeof data.details === "string" ? data.details : JSON.stringify(data.details, null, 2);
  return `${message}: ${details}`;
}

function reproPlaceholder(summary, label) {
  return `Configuration generated but not saved yet.\n${summary || ""}\nClick "Save ${label} config" to generate a reusable prompt.`;
}

function renderReproPanel(kind, reproducibility) {
  const isScene = kind === "scene";
  const panel = isScene ? sceneReproPanel : deploymentReproPanel;
  const text = isScene ? sceneReproText : deploymentReproText;
  const saveButton = isScene ? saveSceneReproButton : saveDeploymentReproButton;
  const copyButton = isScene ? copySceneReproButton : copyDeploymentReproButton;
  const label = isScene ? "scene" : "deployment";
  const config = reproducibility?.config || null;
  const prompt = reproducibility?.prompt || "";
  if (isScene) pendingSceneReproConfig = config;
  else pendingDeploymentReproConfig = config;
  panel.hidden = !config && !prompt;
  text.value = prompt || (config ? reproPlaceholder(reproducibility?.summary, label) : "");
  saveButton.hidden = !config || Boolean(prompt);
  copyButton.hidden = !prompt;
}

function showDeploymentReproducibility(data) {
  renderReproPanel("deployment", data?.reproducibility || null);
}

function showSceneReproducibility(data) {
  renderReproPanel("scene", data?.reproducibility || null);
}

async function postJson(url, payload, { timeoutMs = 0 } = {}) {
  const controller = timeoutMs > 0 ? new AbortController() : null;
  const timeoutId = controller ? window.setTimeout(() => controller.abort(), timeoutMs) : null;
  try {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller?.signal
    });
    const data = await response.json();
    if (!response.ok) {
      const error = new Error(data.error || "Request failed");
      error.details = data.details;
      throw error;
    }
    return data;
  } catch (error) {
    if (error.name === "AbortError") {
      throw new Error("The solve exceeded 15 minutes. Increase candidate spacing, reduce the candidate region, or use fewer explicit candidates, then try again.");
    }
    throw error;
  } finally {
    if (timeoutId !== null) window.clearTimeout(timeoutId);
  }
}

function renderBounds(scene) {
  boundsStrip.innerHTML = ["x", "y", "z"]
    .map((axis) => `<span>${axis.toUpperCase()} ${scene.bounds[axis][0].toFixed(1)} ... ${scene.bounds[axis][1].toFixed(1)} m</span>`)
    .join("");
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function sceneOptionLabel(scene) {
  const parts = [scene.label || scene.id];
  if (scene.source_filename) parts.push(scene.source_filename);
  if (scene.id && scene.source !== "built-in") parts.push(scene.id);
  return parts.filter(Boolean).join(" - ");
}

function showImage(view) {
  currentView = view;
  const image = currentImages[view];
  const isThreeView = view === "structure3d" || view === "deployment3d";
  viewButtons.forEach((button) => button.classList.toggle("active", button.dataset.view === view));
  const taskLabel = activeTask === "irs" ? "IRS" : activeTask === "uav" ? "UAV" : "BS";
  resultTitle.textContent = view === "structure"
    ? "Scene Structure Map"
    : view === "material"
      ? "Scene Material Map"
      : view === "structure3d"
        ? "Scene Structure 3D"
        : view === "blind"
          ? "Global Blind-Spot Map"
          : view === "deployment3d"
            ? `${taskLabel} Result 3D`
            : `${taskLabel} Deployment Result`;
  if (isThreeView) {
    const viewerData = current3DData[view];
    if (viewerData && window.ckmThreeViewer) {
      mapImage.removeAttribute("src");
      mapFrame.classList.remove("has-image");
      mapFrame.classList.add("has-three");
      threeViewport.hidden = false;
      emptyState.textContent = "Loading 3D scene";
      window.ckmThreeViewer.show(threeViewport, viewerData).catch((error) => {
        mapFrame.classList.remove("has-three");
        threeViewport.hidden = true;
        if (image) {
          mapImage.src = image;
          mapFrame.classList.add("has-image");
        } else {
          emptyState.textContent = error.message || "3D scene failed to load";
        }
      });
      return;
    }
  }
  window.ckmThreeViewer?.hide(threeViewport);
  threeViewport.hidden = true;
  mapFrame.classList.remove("has-three");
  if (image) {
    mapImage.src = image;
    mapFrame.classList.add("has-image");
  } else {
    mapImage.removeAttribute("src");
    mapFrame.classList.remove("has-image");
    emptyState.textContent = view === "structure" || view === "material" || view === "structure3d"
      ? "Generate a structure map to begin."
      : view === "blind"
        ? "Run the IRS baseline blind-spot scan to begin."
        : activeTask === "uav"
          ? "Run the UAV trajectory workflow to begin."
          : "Run the deployment workflow to begin.";
  }
}

function applyScene(scene) {
  activeScene = scene;
  setNumber("plane_height", scene.defaults.map_center[2]);
  renderBounds(scene);
  engineBadge.textContent = scene.sionna_available ? "sionna-rt" : "mock";
  currentImages = { structure: "", material: "", structure3d: "", blind: "", deployment: "", deployment3d: "" };
  current3DData = {
    structure3d: { sceneId: scene.id, overlay: null },
    deployment3d: null
  };
  statGrid.innerHTML = "";
  showDeploymentReproducibility(null);
  statusText.textContent = "Scene ready";
  writeMessage(scene.warning || "");
  showImage("structure");
}

function applyApiStatus(data, message = "") {
  apiConnected = Boolean(data.configured);
  apiDisconnectButton.disabled = !apiConnected;
  sceneAnalyzeButton.disabled = false;
  sceneEditPlanButton.disabled = !currentSceneImportId;
  workflowPlanButton.disabled = !activeTask;
  apiStatus.classList.toggle("connected", apiConnected);
  apiStatus.classList.remove("error");
  if (apiConnected) {
    input("llm_base_url").value = data.base_url || input("llm_base_url").value;
    input("llm_model").value = data.model || input("llm_model").value;
    input("llm_api_key").value = "";
    apiStatus.textContent = message || `Connected to ${data.model}`;
    sceneImportStatus.textContent = "API can analyze STL, triangle-mesh PLY, and OSM scene files.";
    if (activeTask) workflowStatus.textContent = "Describe a requirement to let the API select modules, or paste a saved deployment config.";
  } else {
    if (data.default_model) input("llm_model").value = data.default_model;
    apiStatus.textContent = message || "No model API connected";
    sceneImportStatus.textContent = "Import STL / PLY / OSM and edit default materials; connect an API for semantic material analysis.";
    if (activeTask) workflowStatus.textContent = "Manual module mode. Paste a saved deployment config here to load it without an API.";
  }
}

async function loadApiStatus() {
  const response = await fetch("/api/llm/status");
  if (!response.ok) throw new Error("Failed to load model API status");
  applyApiStatus(await response.json());
}

async function connectApi() {
  setBusy(apiConnectButton, true, "Testing...");
  apiStatus.classList.remove("error");
  apiStatus.textContent = "Validating model API";
  try {
    const data = await postJson("/api/llm/config", {
      base_url: input("llm_base_url").value.trim(),
      model: input("llm_model").value.trim(),
      api_key: input("llm_api_key").value.trim()
    });
    applyApiStatus(data, `Connected: ${data.model} (${data.protocol})`);
  } catch (error) {
    applyApiStatus({ configured: false });
    apiStatus.textContent = error.message;
    apiStatus.classList.add("error");
  } finally {
    setBusy(apiConnectButton, false);
  }
}

async function disconnectApi() {
  setBusy(apiDisconnectButton, true, "Disconnecting...");
  try {
    const response = await fetch("/api/llm/config", { method: "DELETE" });
    if (!response.ok) throw new Error("Failed to disconnect model API");
    applyApiStatus(await response.json(), "Model API disconnected");
  } catch (error) {
    apiStatus.textContent = error.message;
    apiStatus.classList.add("error");
  } finally {
    setBusy(apiDisconnectButton, false);
    apiDisconnectButton.disabled = !apiConnected;
  }
}

function objectCenterSize(object) {
  if (Array.isArray(object.center_m) && Array.isArray(object.size_m)) {
    return { center: object.center_m, size: object.size_m };
  }
  const component = currentSceneGeometry?.components?.find((item) => item.component_id === object.component_id);
  if (!component?.bounds_m) return { center: [0, 0, 0], size: [1, 1, 1] };
  const axes = ["x", "y", "z"];
  return {
    center: axes.map((axis) => (Number(component.bounds_m[axis][0]) + Number(component.bounds_m[axis][1])) / 2),
    size: axes.map((axis) => Math.max(Number(component.bounds_m[axis][1]) - Number(component.bounds_m[axis][0]), 0.001))
  };
}

function vectorEditor(className, values, labels) {
  const wrapper = document.createElement("span");
  wrapper.className = `vector-fields ${className}`;
  values.forEach((value, index) => {
    const field = document.createElement("input");
    field.type = "number";
    field.step = "any";
    field.value = String(Number(value));
    field.setAttribute("aria-label", labels[index]);
    wrapper.appendChild(field);
  });
  return wrapper;
}

function createSceneObjectRow(object) {
  const row = document.createElement("div");
  row.className = "material-row";
  row.dataset.componentId = object.component_id;
  row.dataset.confidence = String(object.confidence ?? 1);
  row.dataset.reasoning = object.reasoning || "User confirmed";
  row.dataset.primitive = object.primitive || (object.component_id.startsWith("custom_") ? "cuboid" : "source_mesh");

  const semanticLabel = document.createElement("label");
  semanticLabel.textContent = object.component_id;
  const semanticInput = document.createElement("input");
  semanticInput.className = "semantic-label";
  semanticInput.value = object.semantic_label || object.component_id;
  semanticLabel.appendChild(semanticInput);

  const materialLabel = document.createElement("label");
  materialLabel.textContent = "ITU material";
  const materialSelect = document.createElement("select");
  materialSelect.className = "material-type";
  ituMaterials.forEach((material) => {
    const option = document.createElement("option");
    option.value = material;
    option.textContent = material;
    option.selected = material === object.material_type;
    materialSelect.appendChild(option);
  });
  materialLabel.appendChild(materialSelect);

  const thicknessLabel = document.createElement("label");
  thicknessLabel.textContent = "Electromagnetic thickness m";
  thicknessLabel.title = "Used for Sionna radio-material reflection/transmission coefficients. This does not change mesh geometry."; 
  const thicknessInput = document.createElement("input");
  thicknessInput.className = "material-thickness";
  thicknessInput.type = "number";
  thicknessInput.min = "0.001";
  thicknessInput.max = "10";
  thicknessInput.step = "any";
  thicknessInput.value = String(object.thickness_m ?? 0.2);
  thicknessLabel.appendChild(thicknessInput);

  const deleteButton = document.createElement("button");
  deleteButton.type = "button";
  deleteButton.className = "secondary object-delete";
  deleteButton.textContent = "Delete";
  deleteButton.addEventListener("click", () => {
    row.remove();
    updateSceneObjectToggle();
    markSceneAgentStale("Scene object list changed since the last self-check.");
  });

  const { center, size } = objectCenterSize(object);
  const transform = document.createElement("div");
  transform.className = "object-transform";
  const centerLabel = document.createElement("label");
  centerLabel.textContent = "Center x / y / z (m)";
  centerLabel.appendChild(vectorEditor("object-center", center, ["Center X", "Center Y", "Center Z"]));
  const sizeLabel = document.createElement("label");
  sizeLabel.textContent = "Size x / y / z (m)";
  sizeLabel.appendChild(vectorEditor("object-size", size, ["Size X", "Size Y", "Size Z"]));
  transform.append(centerLabel, sizeLabel);

  const meta = document.createElement("div");
  meta.className = "material-meta";
  meta.textContent = object.component_id.startsWith("custom_")
    ? "User-added closed cuboid structure"
    : `Confidence ${(Number(object.confidence ?? 1) * 100).toFixed(0)}%: ${object.reasoning || ""}`;
  row.append(semanticLabel, materialLabel, thicknessLabel, deleteButton, transform, meta);
  return row;
}

function updateSceneObjectToggle() {
  const rows = Array.from(sceneObjectEditor.querySelectorAll(".material-row"));
  const total = rows.length;
  if (total <= SCENE_OBJECT_COLLAPSE_LIMIT) {
    sceneObjectEditor.classList.remove("is-collapsed");
    sceneObjectToggleButton.hidden = true;
    sceneObjectToggleButton.setAttribute("aria-expanded", "true");
    return;
  }
  sceneObjectToggleButton.hidden = false;
  sceneObjectToggleButton.setAttribute("aria-expanded", String(sceneObjectEditorExpanded));
  sceneObjectEditor.classList.toggle("is-collapsed", !sceneObjectEditorExpanded);
  sceneObjectToggleButton.textContent = sceneObjectEditorExpanded
    ? `Collapse component list (${total} total)`
    : `Show all components (${total} total, ${SCENE_OBJECT_COLLAPSE_LIMIT} shown)`;
}

function renderSceneObjects(objects, { resetExpanded = false } = {}) {
  if (resetExpanded) sceneObjectEditorExpanded = false;
  sceneObjectEditor.replaceChildren(...objects.map(createSceneObjectRow));
  updateSceneObjectToggle();
}

function sceneSelfCheckEnabled() {
  return Boolean(input("scene_self_check")?.checked);
}

function updateSceneAgentControls() {
  const enabled = sceneSelfCheckEnabled();
  sceneAgentPanel.hidden = !enabled;
  sceneAgentCheckButton.disabled = !enabled || !currentSceneImportId;
  if (!enabled) {
    renderSceneAgentReport(null);
    sceneAgentStatus.classList.remove("error");
    sceneAgentStatusBadge.textContent = "idle";
    sceneAgentStatusBadge.classList.add("neutral");
    sceneAgentStatusBadge.classList.remove("connected", "error", "warning");
  }
}

function sceneAgentStatusLabel(status) {
  if (status === "clean") return "clean";
  if (status === "needs_review") return "needs review";
  if (status === "warnings") return "warnings";
  if (status === "stale") return "changed";
  return "idle";
}

function renderSceneAgentReport(report) {
  latestSceneAgentReport = report;
  const status = report?.status || "idle";
  sceneAgentStatusBadge.textContent = sceneAgentStatusLabel(status);
  sceneAgentStatusBadge.classList.toggle("connected", status === "clean");
  sceneAgentStatusBadge.classList.toggle("error", status === "needs_review");
  sceneAgentStatusBadge.classList.toggle("warning", status === "stale" || status === "warnings");
  sceneAgentStatusBadge.classList.toggle("neutral", !["clean", "needs_review", "stale", "warnings"].includes(status));
  sceneAgentStatus.textContent = report?.summary || "Scene agent checks the current scene proposal before build.";
  sceneAgentStatus.classList.toggle("error", status === "needs_review");
  const actions = (report?.actions || []).filter((action) => action.auto_apply && action.type === "patch_object_fields");
  sceneAgentApplyButton.disabled = status === "stale" || actions.length === 0;
  const issues = report?.issues || [];
  const checks = report?.checks || [];
  sceneAgentReport.hidden = !report;
  if (!report) {
    sceneAgentReport.innerHTML = "";
    return;
  }
  const checkCards = checks.map((check, index) => `
    <article class="agent-event agent-event-${escapeHtml(check.status || "step")}">
      <strong>${index + 1}. ${escapeHtml((check.id || "check").replaceAll("_", " "))}</strong>
      <p>${escapeHtml(check.summary || "")}</p>
    </article>
  `);
  const issueCards = issues.map((issue) => `
    <article class="agent-event agent-event-${escapeHtml(issue.severity || "warning")}">
      <strong>${escapeHtml(issue.title || issue.id || "Scene issue")}</strong>
      <p>${escapeHtml([issue.component_id ? `Component ${issue.component_id}.` : "", issue.impact, issue.suggestion].filter(Boolean).join(" "))}</p>
    </article>
  `);
  const actionCards = actions.map((action) => `
    <article class="agent-event agent-event-revision">
      <strong>${escapeHtml(action.summary || "Low-risk fix")}</strong>
      <p>${escapeHtml(`${action.component_id}: ${Object.entries(action.fields || {}).map(([key, value]) => `${key} -> ${value}`).join(", ")}. ${action.rationale || ""}`)}</p>
    </article>
  `);
  sceneAgentReport.innerHTML = [...checkCards, ...issueCards, ...actionCards].join("");
}

function markSceneAgentStale(reason = "Scene changed since the last self-check.") {
  if (!sceneSelfCheckEnabled() || !currentSceneImportId || !currentSceneProposal) return;
  sceneAgentStatusBadge.textContent = "changed";
  sceneAgentStatusBadge.classList.add("warning");
  sceneAgentStatusBadge.classList.remove("connected", "error", "neutral");
  sceneAgentStatus.classList.remove("error");
  sceneAgentStatus.textContent = `${reason} Run scene self-check when you finish editing.`;
  sceneAgentApplyButton.disabled = true;
}

async function runSceneAgentCheck(stage = "manual", previousObjects = null) {
  if (!sceneSelfCheckEnabled() || !currentSceneImportId || !currentSceneProposal) return null;
  setBusy(sceneAgentCheckButton, true, "Checking...");
  sceneAgentStatus.classList.remove("error");
  sceneAgentStatus.textContent = "Scene agent is checking description, geometry, and obstruction semantics.";
  try {
    const report = await postJson(`/api/scene-imports/${encodeURIComponent(currentSceneImportId)}/agent-check`, {
      stage,
      description: input("scene_import_description").value.trim(),
      edit_instruction: latestSceneEditInstruction,
      previous_objects: previousObjects,
      objects: selectedSceneObjects()
    });
    renderSceneAgentReport(report);
    return report;
  } catch (error) {
    sceneAgentStatus.textContent = error.details ? `${error.message}: ${JSON.stringify(error.details)}` : error.message;
    sceneAgentStatus.classList.add("error");
    renderSceneAgentReport({ status: "needs_review", summary: error.message, checks: [], issues: [], actions: [] });
    return null;
  } finally {
    setBusy(sceneAgentCheckButton, false);
  }
}

function applySceneAgentFixes() {
  const actions = (latestSceneAgentReport?.actions || []).filter((action) => action.auto_apply && action.type === "patch_object_fields");
  let applied = 0;
  actions.forEach((action) => {
    const row = sceneObjectEditor.querySelector(`.material-row[data-component-id="${CSS.escape(String(action.component_id || ""))}"]`);
    if (!row) return;
    const fields = action.fields || {};
    if (fields.semantic_label !== undefined) row.querySelector(".semantic-label").value = String(fields.semantic_label);
    if (fields.material_type !== undefined) row.querySelector(".material-type").value = String(fields.material_type);
    if (fields.thickness_m !== undefined) row.querySelector(".material-thickness").value = String(fields.thickness_m);
    applied += 1;
  });
  sceneAgentStatus.textContent = applied
    ? `Applied ${applied} low-risk scene fix(es). Re-running self-check.`
    : "No low-risk fixes are available.";
  if (applied) runSceneAgentCheck("after_agent_fix");
}

function renderSceneProposal(data) {
  currentSceneImportId = data.import_id;
  currentSceneProposal = data.proposal;
  currentSceneGeometry = data.geometry;
  latestSceneEditInstruction = "";
  renderSceneAgentReport(null);
  updateSceneAgentControls();
  scenePreview.src = data.preview_image;
  const conciseSummary = data.proposal.summary.length > 180
    ? `${data.proposal.summary.slice(0, 177)}...`
    : data.proposal.summary;
  sceneProposalSummary.textContent = `${conciseSummary}; ${data.geometry.component_count} components, ${data.geometry.triangle_count} triangles.`;
  input("scene_import_label").value = data.geometry.source_filename.replace(/\.[^.]+$/, "") || "Imported scene";
  renderSceneObjects(data.proposal.objects, { resetExpanded: true });
  sceneEditPlanButton.disabled = !currentSceneImportId;
  sceneEditStatus.hidden = true;
  sceneEditStatus.textContent = "";
  sceneEditStatus.classList.remove("error");
  sceneProposal.hidden = false;
}

function osmHeightSourceSummary(data) {
  const sources = data?.geometry?.source_info?.height_sources || {};
  const parts = [];
  if (sources.height) parts.push(`${sources.height} height tag${sources.height === 1 ? "" : "s"}`);
  if (sources["building:levels"]) parts.push(`${sources["building:levels"]} level tag${sources["building:levels"] === 1 ? "" : "s"}`);
  if (sources.estimated_by_building_type) parts.push(`${sources.estimated_by_building_type} estimated`);
  return parts.length ? ` Height sources: ${parts.join(", ")}.` : "";
}

function parseMarkedJsonBlock(text, begin, end) {
  const source = String(text || "");
  const start = source.indexOf(begin);
  if (start < 0) return null;
  const jsonStart = start + begin.length;
  const finish = source.indexOf(end, jsonStart);
  if (finish < 0) throw new Error(`Reuse marker ${begin} is missing its closing marker.`);
  try {
    return JSON.parse(source.slice(jsonStart, finish).trim());
  } catch (error) {
    throw new Error(`Reuse JSON could not be parsed: ${error.message}`);
  }
}

function parseOsmFilenameBounds(sourceFilename) {
  const match = String(sourceFilename || "").match(/^osm_([m-]?\d+(?:\.\d+)?)_([m-]?\d+(?:\.\d+)?)_([m-]?\d+(?:\.\d+)?)_([m-]?\d+(?:\.\d+)?)\.osm$/i);
  if (!match) return null;
  const parseToken = (token) => {
    const value = token.toLowerCase().startsWith("m") ? -Number(token.slice(1)) : Number(token);
    if (!Number.isFinite(value)) throw new Error(`Invalid OSM coordinate token: ${token}`);
    return value;
  };
  const [south, west, north, east] = match.slice(1).map(parseToken);
  return { west, south, east, north };
}

function osmReuseBoundsFromDescription(description) {
  const envelope = parseMarkedJsonBlock(description, "CKM_REUSE_CONFIG_BEGIN", "CKM_REUSE_CONFIG_END")
    || parseMarkedJsonBlock(description, "CKM_REUSE_REF_BEGIN", "CKM_REUSE_REF_END");
  if (!envelope || envelope.kind !== "scene") return null;
  const sourceFilename = String(envelope.source_filename || "");
  if (!sourceFilename.toLowerCase().endsWith(".osm")) return null;
  const bounds = parseOsmFilenameBounds(sourceFilename);
  if (!bounds) {
    throw new Error("This OSM reuse prompt does not encode a map bounding box in its source filename. Select the original .osm file instead.");
  }
  return bounds;
}

async function importOsmReuseScene(bounds, description) {
  const response = await fetch("/api/osm/import", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...bounds, description })
  });
  const data = await response.json();
  if (!response.ok) throw new Error(formatMultipartApiError(data, "OSM reuse import failed"));
  return data;
}

async function analyzeSceneFile() {
  const file = sceneFileInput.files[0];
  const description = input("scene_import_description").value.trim();
  let osmReuseBounds = null;
  try {
    if (!file) osmReuseBounds = osmReuseBoundsFromDescription(description);
  } catch (error) {
    sceneImportStatus.textContent = error.message;
    sceneImportStatus.classList.add("error");
    return;
  }
  if (!file && !osmReuseBounds) {
    sceneImportStatus.textContent = "Select an STL, PLY, or OSM file first, or paste a saved OSM scene reuse prompt.";
    sceneImportStatus.classList.add("error");
    return;
  }
  const formData = file ? new FormData() : null;
  if (formData) {
    formData.append("file", file);
    formData.append("description", description);
    formData.append("unit", input("scene_import_unit").value);
    formData.append("up_axis", input("scene_import_up_axis").value);
  }
  setBusy(sceneAnalyzeButton, true, "Analyzing...");
  sceneImportStatus.classList.remove("error");
  sceneImportStatus.textContent = osmReuseBounds
    ? "Re-downloading the saved OSM area and applying the reusable scene configuration."
    : apiConnected
    ? "Parsing geometry, generating preview, and requesting material analysis."
    : "Parsing geometry and generating preview; editable default materials will be used.";
  sceneProposal.hidden = true;
  sceneObjectToggleButton.hidden = true;
  sceneObjectEditor.classList.remove("is-collapsed");
  try {
    let data;
    if (osmReuseBounds) {
      data = await importOsmReuseScene(osmReuseBounds, description);
    } else {
      const response = await fetch("/api/scene-imports", { method: "POST", body: formData });
      data = await response.json();
      if (!response.ok) throw new Error(formatMultipartApiError(data, "Scene import failed"));
    }
    renderSceneProposal(data);
    if (data.proposal.analysis_warning) {
      sceneImportStatus.textContent = osmReuseBounds
        ? `${data.proposal.analysis_warning} Reusable scene configuration was loaded.`
        : apiConnected
        ? data.proposal.analysis_warning
        : "Geometry parsed. Default semantics and materials are editable below before build.";
      sceneImportStatus.classList.toggle("error", apiConnected && !osmReuseBounds);
    } else {
      sceneImportStatus.textContent = osmReuseBounds
        ? `OSM reuse configuration loaded from the saved map area.${osmHeightSourceSummary(data)} Review materials and build the scene.`
        : "Analysis complete. Review component semantics, materials, and thickness.";
    }
    if (sceneSelfCheckEnabled()) await runSceneAgentCheck("proposal");
  } catch (error) {
    currentSceneImportId = "";
    currentSceneProposal = null;
    renderSceneAgentReport(null);
    updateSceneAgentControls();
    sceneImportStatus.textContent = error.message;
    sceneImportStatus.classList.add("error");
  } finally {
    setBusy(sceneAnalyzeButton, false);
    sceneAnalyzeButton.disabled = false;
  }
}

function selectedSceneObjects() {
  return Array.from(sceneObjectEditor.querySelectorAll(".material-row")).map((row) => ({
    component_id: row.dataset.componentId,
    semantic_label: row.querySelector(".semantic-label").value.trim(),
    material_type: row.querySelector(".material-type").value,
    thickness_m: Number(row.querySelector(".material-thickness").value),
    confidence: Number(row.dataset.confidence),
    reasoning: row.dataset.reasoning,
    primitive: row.dataset.primitive,
    center_m: Array.from(row.querySelectorAll(".object-center input")).map((field) => Number(field.value)),
    size_m: Array.from(row.querySelectorAll(".object-size input")).map((field) => Number(field.value))
  }));
}

function objectSignature(item) {
  return JSON.stringify({
    semantic_label: item.semantic_label || "",
    material_type: item.material_type || "",
    thickness_m: Number(item.thickness_m || 0),
    primitive: item.primitive || "",
    center_m: Array.isArray(item.center_m) ? item.center_m.map((value) => Number(value).toFixed(4)) : [],
    size_m: Array.isArray(item.size_m) ? item.size_m.map((value) => Number(value).toFixed(4)) : []
  });
}

function sceneObjectBrief(item) {
  const label = item.semantic_label || item.component_id || "structure";
  if (Array.isArray(item.size_m) && item.size_m.length >= 3) {
    const size = item.size_m.map((value) => Number(value).toFixed(2).replace(/\.?0+$/, "")).join(" x ");
    return `${label} (${size} m)`;
  }
  return label;
}

function sceneEditSummary(beforeObjects, afterObjects, explanation = "") {
  const before = new Map(beforeObjects.map((item) => [item.component_id, item]));
  const after = new Map(afterObjects.map((item) => [item.component_id, item]));
  const added = afterObjects.filter((item) => !before.has(item.component_id));
  const removed = beforeObjects.filter((item) => !after.has(item.component_id));
  const updated = afterObjects.filter((item) => before.has(item.component_id) && objectSignature(before.get(item.component_id)) !== objectSignature(item));
  const parts = [];
  if (added.length) parts.push(`added ${added.length}: ${added.slice(0, 4).map(sceneObjectBrief).join("; ")}`);
  if (updated.length) parts.push(`updated ${updated.length}: ${updated.slice(0, 4).map((item) => item.component_id).join(", ")}`);
  if (removed.length) parts.push(`removed ${removed.length}: ${removed.slice(0, 4).map((item) => item.component_id).join(", ")}`);
  const changeText = parts.length ? parts.join("; ") : "no component changes detected";
  return `Applied scene edit: ${changeText}. Current total: ${afterObjects.length} components.${explanation ? `\n${explanation}` : ""}`;
}

function addCustomSceneObject() {
  const bounds = currentSceneGeometry?.bounds_m;
  const center = bounds
    ? ["x", "y", "z"].map((axis) => (Number(bounds[axis][0]) + Number(bounds[axis][1])) / 2)
    : [0, 0, 0];
  const row = createSceneObjectRow({
    component_id: `custom_${Date.now().toString(36)}`,
    primitive: "cuboid",
    semantic_label: "custom_structure",
    material_type: "concrete",
    thickness_m: 0.2,
    center_m: center,
    size_m: [1, 1, 1],
    confidence: 1,
    reasoning: "User added"
  });
  sceneObjectEditorExpanded = true;
  sceneObjectEditor.appendChild(row);
  updateSceneObjectToggle();
  markSceneAgentStale("Added a cuboid structure since the last self-check.");
  row.scrollIntoView({ behavior: "smooth", block: "center" });
}

async function applySceneEditInstruction() {
  const instruction = input("scene_edit_instruction").value.trim();
  if (!instruction) {
    sceneEditStatus.hidden = false;
    sceneEditStatus.textContent = "Enter a scene edit instruction first";
    sceneEditStatus.classList.add("error");
    return;
  }
  setBusy(sceneEditPlanButton, true, "Parsing edit...");
  sceneEditStatus.hidden = false;
  sceneEditStatus.textContent = "Parsing and applying scene edit...";
  sceneEditStatus.classList.remove("error");
  try {
    const beforeObjects = selectedSceneObjects();
    const data = await postJson(`/api/scene-imports/${currentSceneImportId}/edit-plan`, {
      instruction,
      objects: beforeObjects
    });
    latestSceneEditInstruction = instruction;
    if (data.geometry) {
      currentSceneGeometry = data.geometry;
      input("scene_import_label").value = data.geometry.source_filename.replace(/\.[^.]+$/, "") || input("scene_import_label").value;
    }
    if (currentSceneProposal && Array.isArray(data.objects)) currentSceneProposal.objects = data.objects;
    renderSceneObjects(data.objects);
    const summary = sceneEditSummary(beforeObjects, data.objects || [], data.explanation || "");
    sceneEditStatus.textContent = summary;
    if (sceneSelfCheckEnabled()) await runSceneAgentCheck("after_edit", beforeObjects);
  } catch (error) {
    sceneEditStatus.textContent = error.message;
    sceneEditStatus.classList.add("error");
  } finally {
    setBusy(sceneEditPlanButton, false);
    sceneEditPlanButton.disabled = !currentSceneImportId;
  }
}

async function buildImportedScene() {
  if (!currentSceneImportId || !currentSceneProposal) {
    sceneImportStatus.textContent = "Analyze a scene model first";
    sceneImportStatus.classList.add("error");
    return;
  }
  setBusy(sceneBuildButton, true, "Building and validating...");
  sceneImportStatus.classList.remove("error");
    sceneImportStatus.textContent = "Generating XML, meshes, and radio materials, then validating the scene";
  try {
    const data = await postJson(`/api/scene-imports/${currentSceneImportId}/build`, {
      label: input("scene_import_label").value.trim(),
      objects: selectedSceneObjects()
    });
    await loadScenes(data.scene_id);
    showSceneReproducibility(data);
    sceneImportStatus.textContent = `Build complete: ${data.scene.label}; validated ${data.validation.object_count} objects.`;
    writeMessage(`Generated ${data.scene_id}/scene.xml and meshes, and passed scene validation.`);
  } catch (error) {
    sceneImportStatus.textContent = error.message;
    sceneImportStatus.classList.add("error");
  } finally {
    setBusy(sceneBuildButton, false);
  }
}

function populateModuleControls(catalog) {
  catalog.stages.forEach((stage) => {
    const control = stageControls[stage.id];
    control.select.innerHTML = stage.modules
      .map((module) => `<option value="${module.id}">${module.label}</option>`)
      .join("");
  });
  const structureSelect = input("candidate_wall_structure");
  const structures = catalog.spatial_context?.structures || [];
  structureSelect.innerHTML = [
    '<option value="">All mountable structures</option>',
    ...structures.map((item) => `<option value="${item.structure_id}">${item.display_name || item.structure_id}</option>`)
  ].join("");
}

function moduleById(stage, id) {
  const stageData = moduleCatalog?.stages.find((item) => item.id === stage);
  return stageData?.modules.find((module) => module.id === id);
}

function updateModuleDescriptions() {
  Object.entries(stageControls).forEach(([stage, control]) => {
    control.description.textContent = moduleById(stage, control.select.value)?.description || "";
  });
}

function updateCandidateConfigVisibility() {
  const moduleId = stageControls.candidate.select.value;
  candidateRegionConfig.hidden = moduleId !== "candidate.region_grid";
  candidateWallConfig.hidden = moduleId !== "candidate.wall_grid";
  candidateExplicitConfig.hidden = moduleId !== "candidate.explicit_points";
  irsWallMountOption.hidden = activeTask !== "irs" || moduleId !== "candidate.wall_grid";
  candidateWallReferenceField.hidden = activeTask !== "irs" || moduleId !== "candidate.wall_grid";
}

function updateTargetConfigVisibility() {
  const explicitTarget = stageControls.target.select.value === "target.explicit_receivers";
  explicitTargetConfig.hidden = activeTask === "uav" || !explicitTarget;
  bsRectangularTargetConfig.hidden = activeTask !== "bs" || explicitTarget;
  irsRectangularTargetConfig.hidden = activeTask !== "irs" || explicitTarget;
}

function updateOptimizerConfigVisibility() {
  const moduleId = stageControls.optimizer.select.value;
  const singleNode = moduleId === "optimizer.exhaustive_single_bs" || moduleId === "optimizer.exhaustive_single_irs";
  input("optimizer_node_count").disabled = singleNode;
  if (singleNode) input("optimizer_node_count").value = "1";
  input("optimizer_swap_rounds").disabled = moduleId !== "optimizer.greedy_swap";
  input("optimizer_swap_rounds").title = moduleId === "optimizer.greedy_swap"
    ? "Used by the quality optimizer after greedy initialization"
    : "Only available for greedy plus local swap quality modules";
  if (moduleId === "optimizer.greedy_swap") {
    optimizerConfigHint.textContent = activeTask === "irs"
      ? "Multi-IRS quality mode: greedy initialization followed by local swaps and joint regional focus assignment."
      : "Multi-BS quality mode: greedy initialization followed by local replacement."; 
  } else if (moduleId === "optimizer.greedy_multi_node") {
    optimizerConfigHint.textContent = activeTask === "irs"
      ? "Multi-IRS fast mode: add the IRS with the largest marginal coverage gain at each step and jointly assign regional foci."
      : "Multi-BS fast mode: add the BS with the largest marginal coverage gain at each step."; 
  } else {
    optimizerConfigHint.textContent = activeTask === "irs"
      ? "Single-IRS mode evaluates all candidate locations and selects among regional focus points."
      : "Single-BS mode evaluates all candidates and locks node count to 1."; 
  }
  if (!singleNode && selfCheckEnabled()) {
    optimizerConfigHint.textContent += " In self-check mode, node count is treated as the maximum allowed deployment budget.";
  }
}

function updatePhaseModeControls() {
  const continuous = input("phase_mode").value === "continuous";
  input("phase_levels").disabled = continuous;
  input("phase_levels").title = continuous ? "Continuous phase mode does not use discrete phase levels" : "";
}

function allowedQualityMetrics() {
  if (activeTask === "uav") return ["sinr", "snr"];
  if (activeTask === "irs") return ["rx_power"];
  return ["rx_power", "snr", "sinr"];
}

function defaultQualityMetric() {
  if (activeTask === "uav") return "sinr";
  return "rx_power";
}

function updateQualityMetricControls({ preferredMetric = "", resetValues = false } = {}) {
  const select = input("quality_metric");
  const allowed = allowedQualityMetrics();
  const currentOptions = Array.from(select.options).map((option) => option.value).join("|");
  if (currentOptions !== allowed.join("|")) {
    select.innerHTML = allowed
      .map((metric) => `<option value="${metric}">${QUALITY_METRICS[metric].label}</option>`)
      .join("");
  }
  const requested = preferredMetric || select.value || lastQualityMetric || defaultQualityMetric();
  const metric = allowed.includes(requested) ? requested : defaultQualityMetric();
  select.value = metric;
  select.disabled = activeTask === "irs";
  const meta = QUALITY_METRICS[metric];
  qualityThresholdLabel.textContent = meta.thresholdLabel;
  displayFloorLabel.textContent = meta.displayLabel;
  if (receiverHeightField) receiverHeightField.hidden = activeTask === "uav";
  if (receiverGridLabel) receiverGridLabel.textContent = activeTask === "uav" ? "Planning grid m" : "Receiver grid m";
  if (resetValues || metric !== lastQualityMetric || !Number.isFinite(readNumber("coverage_threshold_dbm"))) {
    setNumber("coverage_threshold_dbm", meta.threshold);
  }
  if (resetValues || metric !== lastQualityMetric || !Number.isFinite(readNumber("display_min_dbm"))) {
    setNumber("display_min_dbm", meta.display);
  }
  lastQualityMetric = metric;
}

function sharedQualityMetric() {
  const metric = input("quality_metric").value || defaultQualityMetric();
  return allowedQualityMetrics().includes(metric) ? metric : defaultQualityMetric();
}

function sharedThresholdConfig() {
  const metric = sharedQualityMetric();
  const threshold = requireNumber("coverage_threshold_dbm");
  return metric === "rx_power"
    ? { quality_metric: metric, threshold_dbm: threshold }
    : { quality_metric: metric, threshold_db: threshold };
}

function applyRadioConfig(radio, metric = sharedQualityMetric()) {
  setNumber("frequency_ghz", radio.frequency_ghz);
  setNumber("tx_power_dbm", radio.tx_power_dbm);
  setNumber("noise_floor_dbm", radio.noise_floor_dbm ?? -80);
  setNumber("seed", radio.seed);
  setNumber("display_min_dbm", metric === "rx_power"
    ? (radio.display_min_dbm ?? QUALITY_METRICS.rx_power.display)
    : (radio.display_min_db ?? QUALITY_METRICS[metric].display));
  setNumber("tx_rows", radio.tx_rows);
  setNumber("tx_cols", radio.tx_cols);
  input("antenna_pattern").value = radio.antenna_pattern;
  ["los", "specular_reflection", "diffuse_reflection", "refraction", "diffraction"]
    .forEach((name) => { input(name).checked = Boolean(radio[name]); });
}

function applySharedCkmSettings(targetRegion = {}, ckmPlan = {}, quality = {}) {
  const defaults = activeScene?.defaults || {};
  const defaultGrid = Math.max(Math.min(...(defaults.cell_size || [1, 1]).map(Number)), 0.25);
  const metric = quality.quality_metric || targetRegion.quality_metric || defaultQualityMetric();
  updateQualityMetricControls({ preferredMetric: metric, resetValues: false });
  setNumber("receiver_height_m", targetRegion.receiver_height_m ?? defaults.map_center?.[2] ?? 1.5);
  setNumber("receiver_grid_m", ckmPlan.cell_size_m ?? defaultGrid);
  const threshold = sharedQualityMetric() === "rx_power"
    ? (targetRegion.threshold_dbm ?? QUALITY_METRICS.rx_power.threshold)
    : (quality.threshold_db ?? targetRegion.threshold_db ?? QUALITY_METRICS[sharedQualityMetric()].threshold);
  setNumber("coverage_threshold_dbm", threshold);
  setNumber("rt_samples_per_tx", ckmPlan.samples_per_tx ?? ckmPlan.path_samples ?? 200000);
  setNumber("rt_max_depth", ckmPlan.max_depth ?? 3);
}

function sharedCkmPlan({ includePathSamples = false, cellSizeName = "receiver_grid_m" } = {}) {
  const samples = requireNumber("rt_samples_per_tx");
  const plan = {
    cell_size_m: requireNumber(cellSizeName),
    samples_per_tx: samples,
    validation_samples_per_tx: samples,
    max_depth: requireNumber("rt_max_depth")
  };
  if (includePathSamples) plan.path_samples = samples;
  return plan;
}

function optimizerBudgetForModule(moduleId) {
  if (moduleId === "optimizer.greedy_multi_node") return "fast";
  if (moduleId === "optimizer.greedy_swap") return "quality";
  return "balanced";
}

function optimizerModuleConfig(objective) {
  const moduleId = stageControls.optimizer.select.value;
  return {
    objective,
    node_count: requireNumber("optimizer_node_count"),
    compute_budget: optimizerBudgetForModule(moduleId),
    max_swap_rounds: moduleId === "optimizer.greedy_swap" ? requireNumber("optimizer_swap_rounds") : 0
  };
}

function applyWorkflow(workflow) {
  input("deployment_requirement").value = workflow.requirement || input("deployment_requirement").value;
  Object.entries(stageControls).forEach(([stage, control]) => {
    control.select.value = workflow.modules[stage].id;
  });
  const target = workflow.modules.target.config;
  const candidate = workflow.modules.candidate.config;
  const ckm = workflow.modules.ckm.config;
  const optimizer = workflow.modules.optimizer.config;

  if (workflow.task_type === "uav") {
    const constraints = candidate.constraints;
    applySharedCkmSettings({}, ckm.ckm_plan, constraints);
    applyRadioConfig(ckm.radio, sharedQualityMetric());
    const start = Array.isArray(target.start) ? target.start : [target.start?.x, target.start?.y];
    const goal = Array.isArray(target.goal) ? target.goal : [target.goal?.x, target.goal?.y];
    setNumber("uav_start_x", start[0]);
    setNumber("uav_start_y", start[1]);
    setNumber("uav_goal_x", goal[0]);
    setNumber("uav_goal_y", goal[1]);
    setNumber("uav_flight_altitude", target.flight_altitude_m ?? start[2]);
    input("uav_waypoints").value = formatPoints(target.waypoints || []);
    input("uav_base_stations").value = formatPoints(ckm.base_stations || []);
    const planning = candidate.planning_region;
    setNumber("uav_region_x_min", planning.x_min);
    setNumber("uav_region_x_max", planning.x_max);
    setNumber("uav_region_y_min", planning.y_min);
    setNumber("uav_region_y_max", planning.y_max);
    setNumber("uav_clearance", constraints.min_structure_clearance_m);
    input("uav_exclude_dead_zones").checked = constraints.exclude_dead_zones !== false;
    setNumber("uav_corridor_width", optimizer.corridor_width_m);
    setNumber("uav_snap_radius", optimizer.snap_radius_m);
    updateModuleDescriptions();
    updateTargetConfigVisibility();
    updateCandidateConfigVisibility();
    updateOptimizerConfigVisibility();
    if (Object.prototype.hasOwnProperty.call(workflow, "execution")) {
      applyExecutionConfig(workflow.execution || {});
    }
    workflowStatus.textContent = workflow.explanation || "UAV module workflow updated";
    workflowStatus.classList.remove("error");
    return;
  }

  const region = candidate.region;
  const regionConstraints = candidate.region_constraints;
  const wall = candidate.wall;
  setNumber("candidate_region_x_min", region.x_min);
  setNumber("candidate_region_x_max", region.x_max);
  setNumber("candidate_region_y_min", region.y_min);
  setNumber("candidate_region_y_max", region.y_max);
  setNumber("candidate_region_height", regionConstraints.height_m ?? regionConstraints.bs_height_m);
  setNumber("candidate_region_spacing", regionConstraints.candidate_spacing_m);
  setNumber("candidate_region_clearance", regionConstraints.min_structure_clearance_m);
  setNumber("candidate_wall_x_min", wall.x_min);
  setNumber("candidate_wall_x_max", wall.x_max);
  setNumber("candidate_wall_y_min", wall.y_min);
  setNumber("candidate_wall_y_max", wall.y_max);
  setNumber("candidate_wall_height", wall.height_m ?? wall.mount_height_m);
  setNumber("candidate_wall_spacing", wall.candidate_spacing_m);
  setNumber("candidate_wall_offset", wall.wall_offset_m);
  setNumber("candidate_wall_reference_distance", wall.min_reference_distance_m ?? wall.min_bs_distance_m ?? 0);
  input("candidate_wall_flush_mount").checked = wall.flush_mount !== false;
  const allowedStructures = wall.allowed_structures || [];
  const wallLabels = wall.allowed_labels || [];
  const structureOptions = Array.from(input("candidate_wall_structure").options).map((option) => option.value);
  const legacyStructure = wallLabels.length === 1 && structureOptions.includes(wallLabels[0]) ? wallLabels[0] : "";
  const selectedStructure = allowedStructures.length === 1 ? allowedStructures[0] : legacyStructure;
  input("candidate_wall_structure").value = Array.from(input("candidate_wall_structure").options)
    .some((option) => option.value === selectedStructure) ? selectedStructure : "";
  input("candidate_wall_labels").value = wallLabels
    .filter((label) => label !== selectedStructure)
    .join(", ");
  input("candidate_points").value = formatPoints(candidate.points || []);
  input("target_receiver_points").value = formatPoints(target.receiver_points || target.target_receivers || []);
  setNumber("optimizer_node_count", optimizer.node_count ?? 1);
  setNumber("optimizer_swap_rounds", optimizer.max_swap_rounds ?? 2);

  if (workflow.task_type === "bs") {
    const region = target.target_region;
    const precision = ckm.ckm_plan;
    applySharedCkmSettings(region, precision, region);
    applyRadioConfig(ckm.radio, sharedQualityMetric());
    setNumber("bs_target_x_min", region.x_min);
    setNumber("bs_target_x_max", region.x_max);
    setNumber("bs_target_y_min", region.y_min);
    setNumber("bs_target_y_max", region.y_max);
    input("bs_exclude_dead_zones").checked = region.exclude_dead_zones !== false;
    input("bs_objective").value = optimizer.objective;
  } else {
    const region = target.target_region;
    const precision = ckm.ckm_plan;
    applySharedCkmSettings(region, precision, { quality_metric: "rx_power" });
    applyRadioConfig(ckm.radio, "rx_power");
    input("irs_deploy_objective").value = optimizer.objective === "maximize_coverage_gain"
      ? "maximize_coverage"
      : optimizer.objective;
    setNumber("irs_deploy_target_x_min", region.x_min);
    setNumber("irs_deploy_target_x_max", region.x_max);
    setNumber("irs_deploy_target_y_min", region.y_min);
    setNumber("irs_deploy_target_y_max", region.y_max);
    input("irs_exclude_dead_zones").checked = region.exclude_dead_zones !== false;
    setNumber("tx_x", ckm.bs_position.x);
    setNumber("tx_y", ckm.bs_position.y);
    setNumber("tx_z", ckm.bs_position.z);
    setNumber("irs_rows", ckm.irs.rows);
    setNumber("irs_cols", ckm.irs.cols);
    input("phase_mode").value = ckm.irs.phase_mode || "discrete";
    setNumber("phase_levels", ckm.irs.phase_levels);
    updatePhaseModeControls();
  }
  updateModuleDescriptions();
  updateTargetConfigVisibility();
  updateCandidateConfigVisibility();
  updateOptimizerConfigVisibility();
  if (Object.prototype.hasOwnProperty.call(workflow, "execution")) {
    applyExecutionConfig(workflow.execution || {});
  }
  currentImages.blind = "";
  if (currentView === "blind") showImage("blind");
  workflowStatus.textContent = workflow.explanation || "Module workflow updated";
  workflowStatus.classList.remove("error");
}

function radioConfig() {
  const metric = sharedQualityMetric();
  const txPower = requireNumber("tx_power_dbm");
  const displayFloor = requireNumber("display_min_dbm");
  return {
    frequency_ghz: requireNumber("frequency_ghz"),
    tx_power_dbm: txPower,
    noise_floor_dbm: requireNumber("noise_floor_dbm"),
    seed: requireNumber("seed"),
    display_min_dbm: metric === "rx_power" ? displayFloor : QUALITY_METRICS.rx_power.display,
    display_min_db: metric === "rx_power" ? displayFloor - txPower : displayFloor,
    los: input("los").checked,
    specular_reflection: input("specular_reflection").checked,
    diffuse_reflection: input("diffuse_reflection").checked,
    refraction: input("refraction").checked,
    diffraction: input("diffraction").checked,
    tx_rows: requireNumber("tx_rows"),
    tx_cols: requireNumber("tx_cols"),
    antenna_pattern: input("antenna_pattern").value
  };
}

function parsePoints(text, dimensions, label = "Coordinate") {
  const lines = text.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  return lines.map((line, index) => {
    const values = line.split(/[\s,;]+/).filter(Boolean).map(Number);
    if (values.length < dimensions || values.slice(0, dimensions).some((value) => !Number.isFinite(value))) {
      throw new Error(`${label} line ${index + 1} has invalid format`);
    }
    return values.slice(0, dimensions);
  });
}

function parseTargetReceiverPoints() {
  const text = input("target_receiver_points").value;
  const lines = text.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  return lines.map((line, index) => {
    const values = line.split(/[\s,;]+/).filter(Boolean).map(Number);
    if (values.length < 2 || values.slice(0, Math.min(values.length, 3)).some((value) => !Number.isFinite(value))) {
      throw new Error(`Receiver line ${index + 1} has invalid format`);
    }
    return [
      values[0],
      values[1],
      values.length >= 3 ? values[2] : requireNumber("receiver_height_m")
    ];
  });
}

function formatPoints(points) {
  return points.map((point) => Array.isArray(point) ? point.join(", ") : [point.x, point.y, point.z].filter((value) => value !== undefined).join(", ")).join("\n");
}

function parseWallLabelTokens(text) {
  return text
    .split(/[,\s;\uFF0C\uFF1B]+/)
    .map((value) => value.trim())
    .filter(Boolean);
}

function candidateCountSummary(info = {}) {
  const effective = Number(info.candidate_count ?? 0);
  const generated = Number(info.generated_candidate_count ?? info.candidate_count ?? 0);
  const legal = Number(info.legal_before_limit ?? 0);
  const parts = [`effective ${effective}`];
  if (generated && generated !== effective) parts.push(`generated ${generated}`);
  if (legal && legal !== generated) parts.push(`initial legal ${legal}`);
  return parts.join(" / ");
}

function candidateFilterSummary(info = {}) {
  const lines = [];
  const legal = Number(info.legal_before_limit ?? 0);
  const generated = Number(info.generated_candidate_count ?? info.candidate_count ?? 0);
  const effective = Number(info.candidate_count ?? 0);
  if (legal && generated) {
    lines.push(`Candidate generation: ${legal} initially legal, ${generated} link-evaluated, ${effective} effective.`);
  } else if (generated) {
    lines.push(`Candidate generation: ${generated} link-evaluated, ${effective} effective.`);
  }
  if (info.rejected_unilluminated_by_bs) {
    lines.push(`Filtered ${info.rejected_unilluminated_by_bs} IRS candidates not illuminated by the BS.`);
  }
  if (info.rejected_no_direct_focus_path) {
    lines.push(`Filtered ${info.rejected_no_direct_focus_path} IRS candidates without direct paths to legal target cells.`);
  }
  return lines.join("\n");
}

function parseCandidatePoints(text) {
  const lines = text.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  return lines.map((line, index) => {
    const values = line.split(/[\s,;]+/).filter(Boolean).map(Number);
    if (values.length < 2 || values.slice(0, 3).some((value) => !Number.isFinite(value))) {
      throw new Error(`Candidate line ${index + 1} has invalid format`);
    }
    return values.slice(0, 3);
  });
}

function applyUavDefaults(scene = activeScene) {
  if (!scene) return;
  const bounds = scene.bounds;
  const defaults = scene.defaults;
  const altitude = defaults.tx[2] ?? defaults.map_center[2];
  setNumber("uav_start_x", defaults.tx[0]);
  setNumber("uav_start_y", defaults.tx[1]);
  setNumber("uav_goal_x", defaults.rx[0]);
  setNumber("uav_goal_y", defaults.rx[1]);
  setNumber("uav_flight_altitude", altitude);
  setNumber("uav_region_x_min", bounds.x[0]);
  setNumber("uav_region_x_max", bounds.x[1]);
  setNumber("uav_region_y_min", bounds.y[0]);
  setNumber("uav_region_y_max", bounds.y[1]);
  setNumber("receiver_grid_m", Math.max(Math.min(defaults.cell_size[0], defaults.cell_size[1]), 0.5));
  setNumber("uav_corridor_width", Math.max(Math.min(defaults.cell_size[0], defaults.cell_size[1]) * 2, 1));
  setNumber("uav_snap_radius", Math.max(Math.min(defaults.cell_size[0], defaults.cell_size[1]) * 4, 5));
  input("uav_base_stations").value = defaults.tx.map((value) => Number(value).toFixed(3).replace(/0+$/, "").replace(/\.$/, "")).join(", ");
  input("uav_waypoints").value = "";
}

function buildUavPayload() {
  if (!activeScene) throw new Error("Select a scene first");
  const baseStations = parsePoints(input("uav_base_stations").value, 3);
  if (!baseStations.length) throw new Error("Enter at least one base-station position");
  return {
    scene: activeScene.id,
    start: {
      x: requireNumber("uav_start_x"),
      y: requireNumber("uav_start_y")
    },
    goal: {
      x: requireNumber("uav_goal_x"),
      y: requireNumber("uav_goal_y")
    },
    waypoints: parsePoints(input("uav_waypoints").value, 2),
    flight_altitude_m: requireNumber("uav_flight_altitude"),
    base_stations: baseStations,
    planning_region: {
      x_min: requireNumber("uav_region_x_min"),
      x_max: requireNumber("uav_region_x_max"),
      y_min: requireNumber("uav_region_y_min"),
      y_max: requireNumber("uav_region_y_max")
    },
    constraints: {
      quality_metric: sharedQualityMetric(),
      threshold_db: requireNumber("coverage_threshold_dbm"),
      min_structure_clearance_m: requireNumber("uav_clearance"),
      corridor_width_m: requireNumber("uav_corridor_width"),
      snap_radius_m: requireNumber("uav_snap_radius"),
      exclude_dead_zones: input("uav_exclude_dead_zones").checked
    },
    ckm_plan: {
      cell_size_m: requireNumber("receiver_grid_m"),
      samples_per_tx: requireNumber("rt_samples_per_tx"),
      max_depth: requireNumber("rt_max_depth")
    },
    radio: radioConfig()
  };
}

function rectangularTargetRegion(prefix, extra = {}) {
  return {
    x_min: requireNumber(`${prefix}_target_x_min`),
    x_max: requireNumber(`${prefix}_target_x_max`),
    y_min: requireNumber(`${prefix}_target_y_min`),
    y_max: requireNumber(`${prefix}_target_y_max`),
    receiver_height_m: requireNumber("receiver_height_m"),
    ...extra
  };
}

function targetModuleConfig(prefix, extra = {}) {
  if (stageControls.target.select.value === "target.explicit_receivers") {
    const receiverPoints = parseTargetReceiverPoints();
    if (!receiverPoints.length) throw new Error("Enter at least one explicit receiver target");
    return {
      target_mode: "explicit_receivers",
      receiver_points: receiverPoints,
      target_region: {
        receiver_height_m: requireNumber("receiver_height_m"),
        ...extra
      }
    };
  }
  return {
    target_mode: "specified_region",
    target_region: rectangularTargetRegion(prefix, extra)
  };
}

function buildWorkflow() {
  if (!activeTask || !activeScene) throw new Error("Select a scene and deployment task first");
  const modules = {
    target: { id: stageControls.target.select.value, config: {} },
    candidate: { id: stageControls.candidate.select.value, config: {} },
    ckm: { id: stageControls.ckm.select.value, config: {} },
    optimizer: { id: stageControls.optimizer.select.value, config: {} }
  };
  if (activeTask === "uav") {
    modules.target.config = {
      start: [requireNumber("uav_start_x"), requireNumber("uav_start_y")],
      goal: [requireNumber("uav_goal_x"), requireNumber("uav_goal_y")],
      waypoints: parsePoints(input("uav_waypoints").value, 2),
      flight_altitude_m: requireNumber("uav_flight_altitude")
    };
    modules.candidate.config = {
      planning_region: {
        x_min: requireNumber("uav_region_x_min"), x_max: requireNumber("uav_region_x_max"),
        y_min: requireNumber("uav_region_y_min"), y_max: requireNumber("uav_region_y_max")
      },
      constraints: {
        quality_metric: sharedQualityMetric(),
        threshold_db: requireNumber("coverage_threshold_dbm"),
        min_structure_clearance_m: requireNumber("uav_clearance"),
        exclude_dead_zones: input("uav_exclude_dead_zones").checked
      }
    };
    modules.ckm.config = {
      base_stations: parsePoints(input("uav_base_stations").value, 3),
      ckm_plan: {
        cell_size_m: requireNumber("receiver_grid_m"),
        samples_per_tx: requireNumber("rt_samples_per_tx"),
        max_depth: requireNumber("rt_max_depth")
      },
      radio: radioConfig()
    };
    if (!modules.ckm.config.base_stations.length) throw new Error("Enter at least one base-station position");
    modules.optimizer.config = {
      corridor_width_m: requireNumber("uav_corridor_width"),
      snap_radius_m: requireNumber("uav_snap_radius")
    };
    return {
      version: 1,
      task_type: activeTask,
      scene: activeScene.id,
      requirement: input("deployment_requirement").value.trim(),
      modules
    };
  }
  modules.candidate.config = {
    region: {
      x_min: requireNumber("candidate_region_x_min"), x_max: requireNumber("candidate_region_x_max"),
      y_min: requireNumber("candidate_region_y_min"), y_max: requireNumber("candidate_region_y_max")
    },
    region_selector: { zone: "all" },
    region_constraints: {
      height_m: requireNumber("candidate_region_height"),
      candidate_spacing_m: requireNumber("candidate_region_spacing"),
      min_structure_clearance_m: requireNumber("candidate_region_clearance")
    },
    wall: {
      x_min: requireNumber("candidate_wall_x_min"), x_max: requireNumber("candidate_wall_x_max"),
      y_min: requireNumber("candidate_wall_y_min"), y_max: requireNumber("candidate_wall_y_max"),
      height_m: requireNumber("candidate_wall_height"),
      wall_scope: "all",
      wall_selector: {
        side: "all",
        relation_to_target: "none"
      },
      allowed_structures: Array.from(new Set([input("candidate_wall_structure").value].filter(Boolean))),
      allowed_labels: Array.from(new Set(parseWallLabelTokens(input("candidate_wall_labels").value))),
      candidate_spacing_m: requireNumber("candidate_wall_spacing"),
      wall_offset_m: requireNumber("candidate_wall_offset"),
      min_reference_distance_m: requireNumber("candidate_wall_reference_distance"),
      flush_mount: input("candidate_wall_flush_mount").checked
    },
    points: modules.candidate.id === "candidate.explicit_points" ? parseCandidatePoints(input("candidate_points").value) : []
  };

  if (activeTask === "bs") {
    modules.target.config = targetModuleConfig("bs", {
      ...sharedThresholdConfig(),
      exclude_dead_zones: input("bs_exclude_dead_zones").checked
    });
    modules.ckm.config = {
      radio: radioConfig(),
      ckm_plan: sharedCkmPlan()
    };
    modules.optimizer.config = optimizerModuleConfig(input("bs_objective").value);
  } else {
    modules.target.config = targetModuleConfig("irs_deploy", {
      threshold_dbm: requireNumber("coverage_threshold_dbm"),
      exclude_dead_zones: input("irs_exclude_dead_zones").checked
    });
    modules.ckm.config = {
      bs_position: { x: requireNumber("tx_x"), y: requireNumber("tx_y"), z: requireNumber("tx_z") },
      irs: {
        rows: requireNumber("irs_rows"),
        cols: requireNumber("irs_cols"),
        phase_mode: input("phase_mode").value,
        phase_levels: requireNumber("phase_levels")
      },
      ckm_plan: sharedCkmPlan({ includePathSamples: true }),
      radio: radioConfig()
    };
    modules.optimizer.config = optimizerModuleConfig(input("irs_deploy_objective").value);
  }
  return {
    version: 1,
    task_type: activeTask,
    scene: activeScene.id,
    requirement: input("deployment_requirement").value.trim(),
    modules
  };
}

async function loadModuleCatalog(reset = true) {
  if (!activeTask || !activeScene) return;
  const response = await fetch(`/api/deployment-workflows/catalog?task_type=${encodeURIComponent(activeTask)}&scene=${encodeURIComponent(activeScene.id)}`);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Failed to load module catalog");
  moduleCatalog = data;
  populateModuleControls(data);
  if (reset) {
    applyWorkflow(data.default_workflow);
    if (input("deployment_requirement").value.trim()) applyRequirementHints({ allowSelfCheckAuto: !selfCheckUserOverride });
  }
}

async function selectTask(taskType) {
  activeTask = taskType;
  input("deployment_requirement").value = "";
  selfCheckUserOverride = false;
  resetAgentSessionState();
  taskButtons.forEach((button) => button.classList.toggle("active", button.dataset.task === taskType));
  taskStepDot.classList.add("active");
  workflowPanel.hidden = false;
  bsConfig.hidden = taskType !== "bs";
  irsConfig.hidden = taskType !== "irs";
  uavConfig.hidden = taskType !== "uav";
  uavCandidateConfig.hidden = taskType !== "uav";
  uavOptimizerConfig.hidden = taskType !== "uav";
  irsCkmExtras.hidden = taskType !== "irs";
  uavCkmExtras.hidden = taskType !== "uav";
  moduleChain.hidden = false;
  candidateConfig.hidden = taskType === "uav";
  optimizerConfig.hidden = taskType === "uav";
  workflowResetButton.disabled = false;
  workflowPlanButton.disabled = false;
  workflowTitle.textContent = taskType === "bs" ? "BS Deployment Workflow" : taskType === "irs" ? "IRS Deployment Workflow" : "UAV Trajectory Workflow";
  workflowSolveButton.dataset.label = taskType === "uav" ? "Run trajectory optimization" : "Run optimization";
  workflowSolveButton.textContent = workflowSolveButton.dataset.label;
  updateSelfCheckControls();
  updateQualityMetricControls({ resetValues: true });
  input("deployment_requirement").placeholder = taskType === "bs"
    ? "Example: enhance the east region, place BS candidates in the south region, and maximize coverage."
    : taskType === "irs"
      ? "Example: enhance the lower room, mount IRS only on the upper wall, and maximize covered cells."
      : "Example: fly from (10, 20) to (180, 150), pass (40, 70) then (120, 150), and satisfy SNR 10 dB.";
  currentImages.blind = "";
  currentImages.deployment = "";
  currentImages.deployment3d = "";
  current3DData.deployment3d = null;
  showImage("structure");
  workflowStatus.textContent = "Loading compatible modules...";
  try {
    await loadModuleCatalog(true);
    workflowStatus.textContent = apiConnected
      ? "Default modules loaded. Describe a requirement to re-plan with the API, or paste a saved config."
      : "Default modules loaded. Configure manually, or paste a saved config to reuse it.";
  } catch (error) {
    workflowStatus.textContent = error.message;
    workflowStatus.classList.add("error");
  }
}

async function planWorkflow() {
  const requirement = input("deployment_requirement").value.trim();
  if (!requirement) {
    workflowStatus.textContent = "Describe the deployment requirement first";
    workflowStatus.classList.add("error");
    return;
  }
  applyRequirementHints({ allowSelfCheckAuto: !selfCheckUserOverride });
  resetAgentSessionState();
  const reuseText = /CKM_REUSE_(?:CONFIG|REF)_BEGIN/.test(requirement);
  if (!apiConnected && !reuseText) {
    workflowStatus.textContent = "Paste a saved deployment reuse config here, or connect an API to plan from natural language.";
    workflowStatus.classList.add("error");
    return;
  }
  setBusy(workflowPlanButton, true, reuseText ? "Loading config..." : "Planning with API...");
  workflowStatus.classList.remove("error");
  workflowStatus.textContent = reuseText
    ? "Loading the saved deployment configuration."
    : "The model is selecting target, candidate, CKM, and optimizer modules.";
  try {
    const data = await postJson("/api/deployment-workflows/plan", {
      task_type: activeTask,
      scene: activeScene.id,
      requirement,
      current_workflow: buildWorkflow()
    });
    applyWorkflow(data);
  } catch (error) {
    workflowStatus.textContent = error.message;
    workflowStatus.classList.add("error");
  } finally {
    setBusy(workflowPlanButton, false);
    workflowPlanButton.disabled = !activeTask;
  }
}

function renderDeploymentStats(data) {
  if (activeTask === "uav") {
    const metrics = data.metrics || {};
    return [
      `Distance ${Number(metrics.path_distance_m || 0).toFixed(2)} m`,
      `Waypoints ${Number(metrics.waypoint_count || 0)}`,
      `Required waypoints ${Number(metrics.required_waypoint_count || 0)}`,
      `Minimum ${String(metrics.quality_metric || "").toUpperCase()} ${Number(metrics.min_quality_db || 0).toFixed(2)} dB`,
      `Threshold ${Number(metrics.threshold_db || 0).toFixed(1)} dB`,
      `Corridor ${Number(data.corridor?.width_m ?? metrics.corridor_width_m ?? 0).toFixed(2)} m`,
      `Corridor cells ${Number(metrics.corridor_cells || 0)}`,
      `Feasible ${Number(metrics.feasible_cells || 0)} cells`
    ];
  }
  if (activeTask === "bs") {
    const metrics = data.best.validation_metrics;
    const positions = data.best.positions || [data.best.position];
    const positionSummary = positions.slice(0, 2)
      .map((position) => `(${position.slice(0, 2).map((value) => Number(value).toFixed(1)).join(", ")})`).join("; ");
    const metric = metrics.quality_metric || "rx_power";
    const metricLabel = metric === "sinr" ? "SINR" : metric === "snr" ? "SNR" : "power";
    const metricUnit = metric === "rx_power" ? "dBm" : "dB";
    return [
      `${positions.length} BS - ${positionSummary}${positions.length > 2 ? " etc." : ""}`,
      `Coverage ${(metrics.coverage_ratio * 100).toFixed(1)}%`,
      `Mean ${metricLabel} ${Number(metrics.mean_rx_power_dbm).toFixed(2)} ${metricUnit}`,
      `Worst ${metricLabel} ${Number(metrics.worst_rx_power_dbm).toFixed(2)} ${metricUnit}`,
      `Algorithm ${data.optimization?.effective_algorithm || "exhaustive_single"}`,
      `Candidates ${candidateCountSummary(data.candidate_generation)}`
    ];
  }
  const before = data.baseline_metrics;
  const metrics = data.best.validation_metrics;
  const positions = data.best.positions || [data.best.position];
  const positionSummary = positions.slice(0, 2)
    .map((position) => `(${position.slice(0, 2).map((value) => Number(value).toFixed(1)).join(", ")})`).join("; ");
  return [
    `${positions.length} IRS - ${positionSummary}${positions.length > 2 ? " etc." : ""}`,
    `Coverage ${(before.coverage_ratio * 100).toFixed(1)}% -> ${(metrics.coverage_ratio * 100).toFixed(1)}%`,
    `Newly covered ${metrics.newly_covered_cells} cells`,
    `Worst power ${Number(metrics.worst_rx_power_dbm).toFixed(2)} dBm`,
    data.diagnostics?.beneficial_deployment_found === false
      ? `No coverage lift; mean gain ${Number(data.diagnostics?.mean_power_improvement_db || 0).toFixed(2)} dB`
      : `Mean gain ${Number(data.diagnostics?.mean_power_improvement_db || 0).toFixed(2)} dB`,
    `Algorithm ${data.optimization?.effective_algorithm || "exhaustive_single"}`,
    `Phase ${data.optimization?.phase_control_mode === "continuous" ? "continuous" : `discrete ${data.optimization?.phase_levels || ""} levels`}`,
    metrics.phase_focus_mode === "joint_diverse_focus_assignment" ? "Phase focus: joint regional foci" : "Phase focus: best regional focus",
    metrics.regional_phase_count ? `Phase design: ${metrics.regional_phase_count} regional blend${metrics.regional_phase_count > 1 ? "s" : ""}` : "Phase design: single-focus",
    metrics.duplicate_phase_focus_count ? `Focus diversity ${metrics.unique_phase_focus_count}/${positions.length} unique` : "",
    `Candidates ${candidateCountSummary(data.candidate_generation)}`
  ].filter(Boolean);
}

function displayDeploymentResult(data) {
  currentImages.deployment = data.image || "";
  currentImages.deployment3d = data.image_3d || "";
  current3DData.deployment3d = data.viewer_3d
    ? { sceneId: data.viewer_3d.scene_id, overlay: data.viewer_3d }
    : null;
  showImage("deployment");
  statGrid.innerHTML = renderDeploymentStats(data).map((item) => `<span>${escapeHtml(item)}</span>`).join("");
  showDeploymentReproducibility(data);
}

function optionalNumberInput(name, label, { min = null, max = null } = {}) {
  const text = input(name).value.trim();
  if (!text) return null;
  const value = Number(text);
  if (!Number.isFinite(value)) throw new Error(`${label} must be numeric`);
  if (min !== null && value < min) throw new Error(`${label} must be at least ${min}`);
  if (max !== null && value > max) throw new Error(`${label} must be at most ${max}`);
  return value;
}

function selfCheckTargetConstraints() {
  const constraints = {};
  if (activeTask === "uav") {
    if (input("uav_agent_refine_grid").checked) constraints.uav_refine_grid = true;
    if (input("uav_agent_path_smoothing").checked) constraints.uav_path_smoothing = true;
    if (constraints.uav_refine_grid || constraints.uav_path_smoothing) {
      constraints.uav_max_grid_cells = optionalNumberInput("uav_agent_max_grid_cells", "Max planning cells", { min: 100, max: 240000 }) ?? 240000;
    }
    return constraints;
  }
  const coverage = optionalNumberInput("agent_target_coverage", "Target coverage", { min: 1, max: 100 });
  if (coverage !== null) constraints.target_coverage_ratio = coverage / 100.0;
  const meanQuality = optionalNumberInput("agent_target_mean_quality", "Target mean quality");
  if (meanQuality !== null) constraints.target_mean_quality = meanQuality;
  const worstQuality = optionalNumberInput("agent_target_worst_quality", "Target worst quality");
  if (worstQuality !== null) constraints.target_worst_quality = worstQuality;
  return constraints;
}

function hasSelfCheckTargets() {
  if (activeTask === "uav") {
    return input("uav_agent_refine_grid").checked || input("uav_agent_path_smoothing").checked;
  }
  return [
    "agent_target_coverage",
    "agent_target_mean_quality",
    "agent_target_worst_quality"
  ].some((name) => input(name).value.trim());
}

function buildExecutionConfig() {
  const isUav = activeTask === "uav";
  const uavSelfCheck = {
    refine_grid: isUav ? input("uav_agent_refine_grid").checked : false,
    path_smoothing: isUav ? input("uav_agent_path_smoothing").checked : false,
    max_grid_cells: isUav ? (optionalNumberInput("uav_agent_max_grid_cells", "Max planning cells", { min: 100, max: 240000 }) ?? 240000) : 240000
  };
  return {
    self_check: {
      enabled: selfCheckEnabled(),
      max_iterations: requireNumber("agent_max_iterations"),
      target_coverage_percent: isUav ? null : optionalNumberInput("agent_target_coverage", "Target coverage", { min: 1, max: 100 }),
      target_mean_quality: isUav ? null : optionalNumberInput("agent_target_mean_quality", "Target mean quality"),
      target_worst_quality: isUav ? null : optionalNumberInput("agent_target_worst_quality", "Target worst quality"),
      uav_refine_grid: uavSelfCheck.refine_grid,
      uav_path_smoothing: uavSelfCheck.path_smoothing,
      uav_max_grid_cells: uavSelfCheck.max_grid_cells
    }
  };
}

function setOptionalNumberInput(name, value) {
  if (value === null || value === undefined || value === "") {
    input(name).value = "";
    return;
  }
  setNumber(name, value);
}

function applyExecutionConfig(execution = {}) {
  const selfCheck = execution?.self_check || {};
  input("optimizer_self_check").checked = Boolean(selfCheck.enabled);
  setNumber("agent_max_iterations", selfCheck.max_iterations ?? 3);
  setOptionalNumberInput("agent_target_coverage", selfCheck.target_coverage_percent);
  setOptionalNumberInput("agent_target_mean_quality", selfCheck.target_mean_quality);
  setOptionalNumberInput("agent_target_worst_quality", selfCheck.target_worst_quality);
  input("uav_agent_refine_grid").checked = selfCheck.uav_refine_grid !== false;
  input("uav_agent_path_smoothing").checked = selfCheck.uav_path_smoothing !== false;
  setNumber("uav_agent_max_grid_cells", selfCheck.uav_max_grid_cells ?? 240000);
  selfCheckUserOverride = false;
  updateSelfCheckControls();
}

function buildAgentPayload({
  includeCurrentWorkflow = true,
  applyHints = false,
  currentWorkflowOverride = null,
  constraintOverrides = {},
  maxIterationsOverride = null,
  priorIncumbent = null
} = {}) {
  if (!activeScene) throw new Error("Select a scene first");
  if (!activeTask) throw new Error("Select a planning task first");
  const goal = input("deployment_requirement").value.trim();
  if (!goal) throw new Error("Enter a deployment requirement first");
  if (applyHints) applyRequirementHints({ allowSelfCheckAuto: !selfCheckUserOverride });
  const payload = {
    scene: activeScene.id,
    goal,
    task_type: activeTask,
    max_iterations: maxIterationsOverride ?? requireNumber("agent_max_iterations"),
    constraints: {}
  };
  Object.assign(payload.constraints, selfCheckTargetConstraints());
  if (activeTask !== "uav") {
    payload.constraints.max_nodes = requireNumber("optimizer_node_count");
  }
  Object.assign(payload.constraints, constraintOverrides);
  if (includeCurrentWorkflow && !workflowPanel.hidden) {
    payload.current_workflow = currentWorkflowOverride || buildWorkflow();
  }
  if (priorIncumbent) payload.prior_incumbent = priorIncumbent;
  return payload;
}

function agentApprovalLabel(action = {}) {
  const after = action.after;
  if (action.parameter === "optimizer.config.node_count") {
    return `Approve ${Number(after || 0)} nodes and continue`;
  }
  if (String(action.parameter || "").includes("candidate_spacing_m")) {
    return `Approve ${Number(after || 0).toFixed(3).replace(/0+$/, "").replace(/\.$/, "")} m spacing and continue`;
  }
  if (action.parameter === "agent.max_iterations") {
    return "Continue one more self-check attempt";
  }
  return "Approve change and continue";
}

function renderAgentApprovals(event) {
  const actions = Array.isArray(event.details?.actions) ? event.details.actions : [];
  const approvalButtons = actions
    .map((action, actionIndex) => ({ action, actionIndex }))
    .filter(({ action }) => action?.requires_user)
    .map(({ action, actionIndex }) => `
      <button type="button" class="secondary agent-approval-button"
        data-agent-approval="1"
        data-event-index="${Number(event.index || 0)}"
        data-action-index="${Number(actionIndex)}">
        ${escapeHtml(action.approval_label || agentApprovalLabel(action))}
      </button>
    `);
  if (!approvalButtons.length) return "";
  return `<div class="agent-approvals">${approvalButtons.join("")}</div>`;
}

function renderAgentTrace(session) {
  latestAgentSession = session;
  agentStatusBadge.textContent = session.status || "idle";
  agentStatusBadge.classList.toggle("error", session.status === "failed");
  agentStatusBadge.classList.toggle("connected", session.status === "complete");
  agentStatus.classList.toggle("error", session.status === "failed");
  agentStatus.textContent = session.final_report || session.evaluation?.summary || `Agent status: ${session.status || "idle"}`;
  const events = session.events || [];
  agentTrace.hidden = events.length === 0;
  agentTrace.innerHTML = events.map((event) => `
    <article class="agent-event agent-event-${escapeHtml(event.type || "step")}">
      <strong>${Number(event.index || 0)}. ${escapeHtml(event.title || event.type || "Agent step")}</strong>
      <p>${escapeHtml(event.summary || "")}</p>
      ${renderAgentApprovals(event)}
    </article>
  `).join("");
}

async function applyAgentSession(session) {
  currentAgentSessionId = session.id || currentAgentSessionId;
  renderAgentTrace(session);
  const workflow = session.current_workflow || session.latest_result?.workflow;
  if (workflow?.task_type && activeTask && activeTask !== workflow.task_type) {
    workflowStatus.textContent = `Agent returned a ${workflow.task_type.toUpperCase()} workflow while ${activeTask.toUpperCase()} is selected.`;
    workflowStatus.classList.add("error");
  }
  const result = session.latest_result;
  if (result && (result.image || result.viewer_3d || result.best || result.metrics)) {
    displayDeploymentResult(result);
    statusText.textContent = result.mode || session.status;
    const taskText = result.task_id ? `Task ${result.task_id}` : "Agent result";
    const evalText = session.evaluation?.summary || "";
    writeMessage([taskText, evalText, session.final_report].filter(Boolean).join("\n"));
  }
}

async function createAgentSessionFromForm(options = {}) {
  const session = await postJson("/api/agent/sessions", buildAgentPayload(options), { timeoutMs: SOLVE_TIMEOUT_MS });
  await applyAgentSession(session);
  return session;
}

async function runAgentLoop(options = {}) {
  setBusy(workflowSolveButton, true, "Running self-check...");
  agentStepButton.disabled = true;
  agentStatus.classList.remove("error");
  agentStatus.textContent = "Agent is solving, observing metrics, and revising optimizer settings if needed.";
  writeMessage("");
  try {
    const session = await postJson("/api/agent/run", buildAgentPayload(options), { timeoutMs: SOLVE_TIMEOUT_MS });
    await applyAgentSession(session);
    workflowStatus.textContent = session.final_report || "Agent run complete";
    workflowStatus.classList.toggle("error", session.status === "failed");
  } catch (error) {
    agentStatus.textContent = error.details ? `${error.message}: ${JSON.stringify(error.details)}` : error.message;
    agentStatus.classList.add("error");
    writeMessage(error.details ? `${error.message}\n${JSON.stringify(error.details, null, 2)}` : error.message, true);
  } finally {
    setBusy(workflowSolveButton, false);
    updateSelfCheckControls();
  }
}

function cloneWorkflowForAgentContinuation() {
  const source = latestAgentSession?.current_workflow || latestAgentSession?.latest_result?.workflow || buildWorkflow();
  return typeof structuredClone === "function"
    ? structuredClone(source)
    : JSON.parse(JSON.stringify(source));
}

function agentIncumbentForContinuation() {
  const source = activeTask === "uav"
    ? latestAgentSession?.uav_incumbent
    : latestAgentSession?.metric_incumbent;
  if (!source?.result || !source?.workflow) return null;
  return typeof structuredClone === "function"
    ? structuredClone(source)
    : JSON.parse(JSON.stringify(source));
}

async function approveAgentAction(eventIndex, actionIndex) {
  const event = (latestAgentSession?.events || [])
    .find((item) => Number(item.index || 0) === Number(eventIndex));
  const action = event?.details?.actions?.[Number(actionIndex)];
  if (!action?.requires_user) return;

  const parameter = String(action.parameter || "");
  if (parameter === "optimizer.config.node_count") {
    const workflow = cloneWorkflowForAgentContinuation();
    const priorIncumbent = agentIncumbentForContinuation();
    const optimizer = workflow.modules?.optimizer || {};
    const config = optimizer.config || {};
    optimizer.config = config;
    workflow.modules.optimizer = optimizer;
    const current = Number(action.before ?? config.node_count ?? requireNumber("optimizer_node_count"));
    const maxAllowed = Number(input("optimizer_node_count").max || 8);
    const requested = Number(action.after);
    const nextValue = Math.min(
      maxAllowed,
      Number.isFinite(requested) && requested > current ? requested : current + 1
    );
    if (nextValue <= current) {
      agentStatus.textContent = "Node limit is already at the UI maximum; relax the deployment budget manually before rerunning.";
      agentStatus.classList.add("error");
      return;
    }
    config.node_count = nextValue;
    config.compute_budget = config.compute_budget || "quality";
    if (optimizer.id === "optimizer.exhaustive_single_bs" || optimizer.id === "optimizer.exhaustive_single_irs") {
      optimizer.id = "optimizer.greedy_swap";
    }
    input("optimizer_self_check").checked = true;
    selfCheckUserOverride = true;
    resetAgentSessionState(`Approved temporary node limit ${nextValue}. Continuing self-check optimization.`);
    updateSelfCheckControls();
    await runAgentLoop({
      applyHints: false,
      currentWorkflowOverride: workflow,
      constraintOverrides: { max_nodes: nextValue },
      priorIncumbent
    });
    return;
  }

  if (parameter.includes("candidate_spacing_m")) {
    const nextSpacing = Number(action.after);
    if (!Number.isFinite(nextSpacing) || nextSpacing <= 0) return;
    const workflow = cloneWorkflowForAgentContinuation();
    const priorIncumbent = agentIncumbentForContinuation();
    const candidateConfig = workflow.modules?.candidate?.config || {};
    const currentSpacing = parameter.includes(".wall.")
      ? Number(candidateConfig.wall?.candidate_spacing_m ?? requireNumber("candidate_wall_spacing"))
      : Number(candidateConfig.region_constraints?.candidate_spacing_m ?? requireNumber("candidate_region_spacing"));
    if (nextSpacing >= currentSpacing - 1e-9) {
      agentStatus.textContent = "Candidate spacing is already at the automatic lower bound; adjust it manually if you want to take the runtime risk.";
      agentStatus.classList.add("error");
      return;
    }
    if (parameter.includes(".wall.")) {
      candidateConfig.wall = candidateConfig.wall || {};
      candidateConfig.wall.candidate_spacing_m = nextSpacing;
    } else {
      candidateConfig.region_constraints = candidateConfig.region_constraints || {};
      candidateConfig.region_constraints.candidate_spacing_m = nextSpacing;
    }
    input("optimizer_self_check").checked = true;
    selfCheckUserOverride = true;
    resetAgentSessionState(`Approved temporary candidate spacing ${nextSpacing} m. Continuing self-check optimization.`);
    updateSelfCheckControls();
    await runAgentLoop({ applyHints: false, currentWorkflowOverride: workflow, priorIncumbent });
    return;
  }

  if (parameter === "agent.max_iterations") {
    const workflow = cloneWorkflowForAgentContinuation();
    const priorIncumbent = agentIncumbentForContinuation();
    const nextAttempts = Math.min(8, requireNumber("agent_max_iterations") + 1);
    input("optimizer_self_check").checked = true;
    selfCheckUserOverride = true;
    resetAgentSessionState("Approved one more self-check attempt. Continuing optimization.");
    updateSelfCheckControls();
    await runAgentLoop({
      applyHints: false,
      currentWorkflowOverride: workflow,
      maxIterationsOverride: nextAttempts,
      priorIncumbent
    });
    return;
  }

  agentStatus.textContent = "This review item needs a manual parameter change before rerunning.";
  agentStatus.classList.add("error");
}

async function stepAgentLoop() {
  if (!hasSelfCheckTargets()) {
    resetAgentSessionState("No self-check targets are set; step mode is idle.");
    return;
  }
  setBusy(agentStepButton, true, "Stepping...");
  workflowSolveButton.disabled = true;
  agentStatus.classList.remove("error");
  writeMessage("");
  try {
    if (!currentAgentSessionId || ["complete", "needs_review", "failed"].includes(agentStatusBadge.textContent)) {
      await createAgentSessionFromForm();
    }
    const session = await postJson(`/api/agent/sessions/${encodeURIComponent(currentAgentSessionId)}/step`, {}, { timeoutMs: SOLVE_TIMEOUT_MS });
    await applyAgentSession(session);
    workflowStatus.textContent = session.final_report || session.evaluation?.summary || "Agent step complete";
    workflowStatus.classList.toggle("error", session.status === "failed");
  } catch (error) {
    agentStatus.textContent = error.details ? `${error.message}: ${JSON.stringify(error.details)}` : error.message;
    agentStatus.classList.add("error");
    writeMessage(error.details ? `${error.message}\n${JSON.stringify(error.details, null, 2)}` : error.message, true);
  } finally {
    setBusy(agentStepButton, false);
    workflowSolveButton.disabled = false;
    updateSelfCheckControls();
  }
}

async function solveWorkflow() {
  if (selfCheckEnabled()) {
    if (hasSelfCheckTargets()) {
      await runAgentLoop();
      return;
    }
    resetAgentSessionState("No self-check targets are set; running direct optimization.");
  }
  if (activeTask === "uav") {
    await solveUavDeployment();
    return;
  }
  setBusy(workflowSolveButton, true, "Solving...");
  workflowStatus.classList.remove("error");
  workflowStatus.textContent = "Running candidate generation, CKM construction, and optimization.";
  statusText.textContent = "Ray tracing running";
  statGrid.innerHTML = "";
  writeMessage("");
  try {
    const data = await postJson(
      "/api/deployment-workflows/solve",
      { workflow: buildWorkflow() },
      { timeoutMs: SOLVE_TIMEOUT_MS }
    );
    displayDeploymentResult(data);
    statusText.textContent = data.mode;
    workflowStatus.textContent = `Workflow complete: ${data.workflow.modules.candidate.id} -> ${data.workflow.modules.ckm.id} -> ${data.workflow.modules.optimizer.id}`;
    const warningText = (data.warnings || []).map((warning) => `Note: ${warning}`).join("\n");
    const candidateText = candidateFilterSummary(data.candidate_generation);
    writeMessage([warningText, candidateText, `Task ${data.task_id} saved ${data.ckm.artifact}`].filter(Boolean).join("\n"));
  } catch (error) {
    workflowStatus.textContent = error.message;
    workflowStatus.classList.add("error");
    statusText.textContent = "Deployment solve failed";
    writeMessage(error.details ? `${error.message}\n${JSON.stringify(error.details, null, 2)}` : error.message, true);
  } finally {
    setBusy(workflowSolveButton, false);
  }
}

async function solveUavDeployment() {
  setBusy(workflowSolveButton, true, "Solving UAV...");
  workflowStatus.classList.remove("error");
  workflowStatus.textContent = "Building the multi-BS radio map and searching the feasible SNR/SINR grid."; 
  statusText.textContent = "UAV trajectory solve running";
  statGrid.innerHTML = "";
  writeMessage("");
  try {
    const data = await postJson(
      "/api/deployment-workflows/solve",
      { workflow: buildWorkflow() },
      { timeoutMs: SOLVE_TIMEOUT_MS }
    );
    displayDeploymentResult(data);
    statusText.textContent = data.mode;
    workflowStatus.textContent = `UAV workflow complete: ${data.workflow.modules.ckm.id} -> ${data.workflow.modules.optimizer.id}; path ${Number(data.trajectory.distance_m).toFixed(2)} m`;
    writeMessage(`Task ${data.task_id} saved ${data.ckm.artifact}\nAlgorithm: ${data.optimization.algorithm}\nModels: ${data.optimization.trajectory_model}; ${data.optimization.corridor_model}`);
  } catch (error) {
    workflowStatus.textContent = error.message;
    workflowStatus.classList.add("error");
    statusText.textContent = "UAV solve failed";
    writeMessage(error.details ? `${error.message}\n${JSON.stringify(error.details, null, 2)}` : error.message, true);
  } finally {
    setBusy(workflowSolveButton, false);
  }
}

function blindspotScanPayload() {
  if (activeTask !== "irs") throw new Error("Select the IRS deployment task first");
  if (!activeScene) throw new Error("Select a scene first");
  const bounds = activeScene.bounds;
  const cellSize = requireNumber("receiver_grid_m");
  return {
    scene: sceneSelect.value,
    area: {
      center_x: (bounds.x[0] + bounds.x[1]) / 2.0,
      center_y: (bounds.y[0] + bounds.y[1]) / 2.0,
      center_z: requireNumber("receiver_height_m"),
      size_x: Math.max(bounds.x[1] - bounds.x[0], cellSize),
      size_y: Math.max(bounds.y[1] - bounds.y[0], cellSize),
      cell_size_x: cellSize,
      cell_size_y: cellSize
    },
    tx: { x: requireNumber("tx_x"), y: requireNumber("tx_y"), z: requireNumber("tx_z") },
    rt: {
      frequency_ghz: requireNumber("frequency_ghz"),
      tx_power_dbm: requireNumber("tx_power_dbm"),
      samples_per_tx: requireNumber("rt_samples_per_tx"),
      max_depth: requireNumber("rt_max_depth"),
      seed: requireNumber("seed"),
      display_min_dbm: requireNumber("display_min_dbm"),
      los: input("los").checked,
      specular_reflection: input("specular_reflection").checked,
      diffuse_reflection: input("diffuse_reflection").checked,
      refraction: input("refraction").checked,
      diffraction: input("diffraction").checked
    },
    array: {
      tx_rows: requireNumber("tx_rows"),
      tx_cols: requireNumber("tx_cols"),
      antenna_pattern: input("antenna_pattern").value
    }
  };
}

function blindspotStatsMarkup(stats = {}) {
  const ratio = Number(stats.blind_ratio);
  const items = [
    `Blind cells ${Number(stats.blind_cells ?? 0)}`,
    Number.isFinite(ratio) ? `Blind ratio ${(ratio * 100).toFixed(1)}%` : "",
    `Valid cells ${Number(stats.valid_cells ?? 0)}`,
    `Blocked cells ${Number(stats.dead_cells ?? 0)}`,
    `Threshold ${Number(stats.threshold_dbm ?? requireNumber("coverage_threshold_dbm")).toFixed(1)} dBm`
  ].filter(Boolean);
  return items.map((item) => `<span>${item}</span>`).join("");
}

async function generateBlindspotScan() {
  setBusy(blindspotScanButton, true, "Scanning...");
  statusText.textContent = "IRS baseline blind-spot scan";
  statGrid.innerHTML = "";
  writeMessage("");
  try {
    const mapData = await postJson("/api/channel-gain", blindspotScanPayload());
    const blindData = await postJson("/api/blindspots", {
      map_id: mapData.map_id,
      threshold_dbm: requireNumber("coverage_threshold_dbm")
    });
    currentImages.blind = blindData.image;
    currentImages.deployment = "";
    currentImages.deployment3d = "";
    current3DData.deployment3d = null;
    showImage("blind");
    statGrid.innerHTML = blindspotStatsMarkup(blindData.stats);
    statusText.textContent = blindData.mode;
    writeMessage("Generated the global blind-spot map. Use the low-coverage region to fill the X/Y enhancement target below.");
  } catch (error) {
    statusText.textContent = "Blind-spot scan failed";
    writeMessage(error.details ? `${error.message}\n${JSON.stringify(error.details, null, 2)}` : error.message, true);
  } finally {
    setBusy(blindspotScanButton, false);
  }
}

async function generateStructure() {
  setBusy(structureButton, true, "Generating...");
  statusText.textContent = "Generating structure map";
  statGrid.innerHTML = "";
  writeMessage("");
  try {
    const data = await postJson("/api/structure", {
      scene: sceneSelect.value,
      plane_height: requireNumber("plane_height")
    });
    currentImages.structure = data.image;
    currentImages.material = data.material_image || "";
    currentImages.structure3d = data.image_3d || currentImages.structure3d;
    showImage("structure");
    statusText.textContent = data.mode;
    writeMessage(data.warning || "");
  } catch (error) {
    statusText.textContent = "Structure map failed";
    writeMessage(error.message, true);
  } finally {
    setBusy(structureButton, false);
  }
}

async function generateWallIndex() {
  setBusy(wallIndexButton, true, "Generating...");
  statusText.textContent = "Generating wall index map";
  statGrid.innerHTML = "";
  writeMessage("");
  try {
    const selectedWalls = Array.from(new Set([
      ...parseWallLabelTokens(input("candidate_wall_labels").value)
    ].filter(Boolean)));
    const data = await postJson("/api/walls", {
      scene: sceneSelect.value,
      plane_height: requireNumber("plane_height"),
      selected_walls: selectedWalls,
      selected_structures: [input("candidate_wall_structure").value].filter(Boolean)
    });
    currentImages.structure = data.image;
    currentImages.structure3d = "";
    showImage("structure");
    statusText.textContent = data.mode;
    const wallPreview = (data.walls || []).slice(0, 60).map((wall) => {
      const center = wall.center.map((value) => Number(value).toFixed(1)).join(", ");
      return `${wall.wall_code}: ${wall.label} - center(${center}) - ${Number(wall.length).toFixed(1)}m`;
    }).join("\n");
    const selectedText = (data.selected_wall_codes || []).length
      ? `Highlighted: ${data.selected_wall_codes.join(", ")}\n`
      : "";
    const structureText = !(data.selected_wall_codes || []).length && (data.selected_structure_wall_codes || []).length
      ? `Highlighted selected structure: ${data.selected_structure_wall_codes.length} walls\n`
      : "";
    const moreText = data.wall_count > 60 ? `\n... plus ${data.wall_count - 60} walls not listed` : "";
    writeMessage(`${selectedText}${structureText}Wall index contains ${data.wall_count} walls. Enter W codes in the wall-code field.\n${wallPreview}${moreText}`);
  } catch (error) {
    statusText.textContent = "Wall index map failed";
    writeMessage(error.message, true);
  } finally {
    setBusy(wallIndexButton, false);
  }
}

async function loadScenes(selectedSceneId = "") {
  const response = await fetch("/api/scenes");
  if (!response.ok) throw new Error("Failed to load scenes");
  const data = await response.json();
  scenes = data.scenes;
  sceneSelect.innerHTML = scenes
    .map((scene) => `<option value="${escapeHtml(scene.id)}">${escapeHtml(sceneOptionLabel(scene))}</option>`)
    .join("");
  const selected = scenes.find((scene) => scene.id === selectedSceneId) || scenes[0];
  if (!selected) throw new Error("No scenes are available");
  sceneSelect.value = selected.id;
  applyScene(selected);
  if (activeTask) await loadModuleCatalog(true);
}

apiConnectButton.addEventListener("click", connectApi);
apiDisconnectButton.addEventListener("click", disconnectApi);
sceneAnalyzeButton.addEventListener("click", analyzeSceneFile);
mapSourceButton.addEventListener("click", () => {
  window.open("/map-import", "ckm-map-import", "popup=yes,width=1280,height=820");
});
sceneBuildButton.addEventListener("click", buildImportedScene);
sceneAddObjectButton.addEventListener("click", addCustomSceneObject);
sceneAgentCheckButton.addEventListener("click", () => runSceneAgentCheck("manual"));
sceneAgentApplyButton.addEventListener("click", applySceneAgentFixes);
input("scene_self_check").addEventListener("change", () => {
  updateSceneAgentControls();
  if (sceneSelfCheckEnabled() && currentSceneImportId && currentSceneProposal) {
    runSceneAgentCheck("manual");
  }
});
sceneObjectEditor.addEventListener("change", () => {
  markSceneAgentStale("Scene object settings changed since the last self-check.");
});
input("scene_import_description").addEventListener("change", () => {
  markSceneAgentStale("Scene description changed since the last self-check.");
});
["scene_import_unit", "scene_import_up_axis"].forEach((name) => {
  input(name).addEventListener("change", () => {
    markSceneAgentStale("Import settings changed; re-analyze or re-run self-check when ready.");
  });
});
sceneObjectToggleButton.addEventListener("click", () => {
  sceneObjectEditorExpanded = !sceneObjectEditorExpanded;
  updateSceneObjectToggle();
});
sceneEditPlanButton.addEventListener("click", applySceneEditInstruction);
async function copyReproText(button, field) {
  await navigator.clipboard.writeText(field.value);
  const original = button.textContent;
  button.textContent = "Copied";
  window.setTimeout(() => { button.textContent = original; }, 1200);
}

async function saveReproConfig(kind) {
  const isScene = kind === "scene";
  let config = isScene ? pendingSceneReproConfig : pendingDeploymentReproConfig;
  const button = isScene ? saveSceneReproButton : saveDeploymentReproButton;
  const field = isScene ? sceneReproText : deploymentReproText;
  const label = isScene ? "scene" : "deployment";
  setBusy(button, true, "Saving...");
  try {
    if (!isScene) {
      const workflow = buildWorkflow();
      workflow.execution = buildExecutionConfig();
      const summary = await postJson("/api/reuse-configs/deployment", { workflow });
      config = summary.config;
      pendingDeploymentReproConfig = config;
    }
    if (!config) return;
    const data = await postJson("/api/reuse-configs/save", { config });
    renderReproPanel(kind, data);
    field.value = data.prompt || field.value;
    writeMessage(`Saved ${label} reuse configuration: ${data.cache_file || data.fingerprint}`);
  } catch (error) {
    field.value = `Failed to save ${label} reuse configuration: ${error.message}`;
  } finally {
    setBusy(button, false);
  }
}

saveSceneReproButton.addEventListener("click", () => saveReproConfig("scene"));
saveDeploymentReproButton.addEventListener("click", () => saveReproConfig("deployment"));
copySceneReproButton.addEventListener("click", () => copyReproText(copySceneReproButton, sceneReproText));
copyDeploymentReproButton.addEventListener("click", () => copyReproText(copyDeploymentReproButton, deploymentReproText));
structureButton.addEventListener("click", generateStructure);
wallIndexButton.addEventListener("click", generateWallIndex);
blindspotScanButton.addEventListener("click", generateBlindspotScan);
workflowPlanButton.addEventListener("click", planWorkflow);
workflowSolveButton.addEventListener("click", solveWorkflow);
agentStepButton.addEventListener("click", stepAgentLoop);
agentTrace.addEventListener("click", (event) => {
  const button = event.target.closest("[data-agent-approval]");
  if (!button) return;
  approveAgentAction(button.dataset.eventIndex, button.dataset.actionIndex);
});
workflowResetButton.addEventListener("click", async () => {
  try {
    await loadModuleCatalog(true);
    workflowStatus.textContent = "Default module chain restored for this task";
  } catch (error) {
    workflowStatus.textContent = error.message;
    workflowStatus.classList.add("error");
  }
});

taskButtons.forEach((button) => button.addEventListener("click", () => selectTask(button.dataset.task)));
input("candidate_wall_structure").addEventListener("change", () => {
  const structure = (moduleCatalog?.spatial_context?.structures || [])
    .find((item) => item.structure_id === input("candidate_wall_structure").value);
  if (!structure?.z_extent) return;
  const currentHeight = readNumber("candidate_wall_height");
  if (currentHeight < structure.z_extent[0] || currentHeight > structure.z_extent[1]) {
    setNumber("candidate_wall_height", structure.recommended_mount_height_m);
    workflowStatus.textContent = `Adjusted wall mount height to ${Number(structure.recommended_mount_height_m).toFixed(2)} m to match the selected structure.`;
  }
});
input("phase_mode").addEventListener("change", updatePhaseModeControls);
Object.entries(stageControls).forEach(([stage, control]) => control.select.addEventListener("change", () => {
  updateModuleDescriptions();
  updateTargetConfigVisibility();
  updateCandidateConfigVisibility();
  updateOptimizerConfigVisibility();
  currentImages.deployment = "";
  currentImages.deployment3d = "";
  current3DData.deployment3d = null;
  if (currentView === "deployment" || currentView === "deployment3d") showImage(currentView);
}));
viewButtons.forEach((button) => button.addEventListener("click", () => showImage(button.dataset.view)));
window.addEventListener("ckm-three-ready", () => {
  if (currentView === "structure3d" || currentView === "deployment3d") showImage(currentView);
});
window.addEventListener("message", async (event) => {
  if (event.origin !== window.location.origin || event.data?.type !== "ckm-osm-import-ready") return;
  const data = event.data.payload;
  if (!data?.import_id) return;
  if (data.geometry?.description) input("scene_import_description").value = data.geometry.description;
  renderSceneProposal(data);
  sceneImportStatus.classList.remove("error");
  sceneImportStatus.textContent = `OSM buildings converted to a local metric mesh.${osmHeightSourceSummary(data)} Review materials and build the scene.`;
  sceneProposal.scrollIntoView({ behavior: "smooth", block: "start" });
  if (sceneSelfCheckEnabled()) await runSceneAgentCheck("proposal");
});

sceneSelect.addEventListener("change", async () => {
  const selected = scenes.find((scene) => scene.id === sceneSelect.value);
  if (!selected) return;
  applyScene(selected);
  if (activeTask) {
    try {
      await loadModuleCatalog(true);
      workflowStatus.textContent = "Scene changed. Module parameters were reset for the new scene."; 
    } catch (error) {
      workflowStatus.textContent = error.message;
      workflowStatus.classList.add("error");
    }
  }
});

form.addEventListener("input", (event) => {
  const name = event.target?.name || "";
  if (!name || name.startsWith("llm_") || name.startsWith("scene_import_") || name === "plane_height") return;
  resetAgentSessionState();
  if (name === "deployment_requirement") {
    selfCheckUserOverride = false;
    applyRequirementHints();
  }
  if (name === "optimizer_self_check") {
    selfCheckUserOverride = true;
    updateSelfCheckControls();
  }
  if (name.startsWith("agent_target_") || name.startsWith("uav_agent_")) updateSelfCheckControls();
  if (name === "quality_metric") updateQualityMetricControls({ resetValues: true });
  const blindScanInputs = new Set([
    "tx_x", "tx_y", "tx_z", "receiver_height_m", "receiver_grid_m",
    "quality_metric", "coverage_threshold_dbm", "rt_samples_per_tx", "rt_max_depth",
    "frequency_ghz", "tx_power_dbm", "noise_floor_dbm", "seed", "display_min_dbm", "antenna_pattern",
    "tx_rows", "tx_cols", "los", "specular_reflection", "diffuse_reflection",
    "refraction", "diffraction"
  ]);
  if (blindScanInputs.has(name)) {
    currentImages.blind = "";
    if (currentView === "blind") showImage("blind");
  }
  currentImages.deployment = "";
  currentImages.deployment3d = "";
  current3DData.deployment3d = null;
  if (currentView === "deployment" || currentView === "deployment3d") showImage(currentView);
});

async function bootstrap() {
  try {
    await loadScenes();
    await loadApiStatus();
  } catch (error) {
    statusText.textContent = "Initialization failed";
    writeMessage(error.message, true);
  }
}

bootstrap();
