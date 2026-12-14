// HiAPI Task node helper.
//
// Parameters other than api_key / model / prompt / seed live in the
// params_json text field, generated from the selected model's schema. When
// the model changes this keeps params_json in sync with the model defaults
// until you edit it yourself, and the "HiAPI defaults" button re-fills it.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const EXTENSION_NAME = "HiAPI.Task";
const catalog = { loaded: false, loading: null, byId: new Map() };

async function loadCatalog() {
  if (catalog.loaded) return catalog;
  if (!catalog.loading) {
    catalog.loading = (async () => {
      try {
        const response = await api.fetchApi("/hiapi/models");
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const body = await response.json();
        for (const model of body?.models || []) catalog.byId.set(model.id, model);
        catalog.loaded = true;
      } catch (error) {
        console.warn("[HiAPI] could not load the model catalog:", error);
      } finally {
        catalog.loading = null;
      }
    })();
  }
  return catalog.loading;
}

function defaultsFor(modelId) {
  const model = catalog.byId.get(modelId);
  if (!model) return "";
  const defaults = model.defaults || {};
  return Object.keys(defaults).length ? JSON.stringify(defaults, null, 2) : "";
}

function describeFields(modelId) {
  const model = catalog.byId.get(modelId);
  if (!model) return "";
  const parts = (model.fields || [])
    .filter((field) => !["prompt", "text", "seed"].includes(field.name))
    .map((field) => {
      const value = field.enum ? `one of ${field.enum.slice(0, 6).join("|")}` : field.type;
      const flag = field.required ? "required" : field.default !== undefined ? `default ${JSON.stringify(field.default)}` : "optional";
      return `${field.name}: ${value} (${flag})`;
    });
  return parts.join(", ");
}

function paramsWidget(node) {
  return node.widgets?.find((widget) => widget.name === "params_json");
}

function modelWidget(node) {
  return node.widgets?.find((widget) => widget.name === "model");
}

// Writes params_json for the selected model. Only ever called from a user
// action (changing the model widget, pressing "HiAPI defaults"): loading a
// workflow or the model catalog arriving in the background must not touch the
// saved text, and an empty field keeps meaning "use the server-side defaults".
function syncParams(node, { force = false } = {}) {
  const params = paramsWidget(node);
  const model = modelWidget(node);
  if (!params || !model) return;

  const current = (params.value ?? "").trim();
  const untouched = current === "" || current === (node._hiapiAutoParams ?? "").trim();
  if (!force && !untouched) return;

  const defaults = defaultsFor(model.value);
  node._hiapiAutoParams = defaults;
  params.value = defaults;
  if (params.inputEl) params.inputEl.value = defaults;
  node.setDirtyCanvas?.(true, true);
}

function install(node) {
  if (node._hiapiInstalled) return;
  node._hiapiInstalled = true;

  // A workflow being restored sets widget values without firing callbacks, but
  // keep the guard in case a future frontend does: never rewrite saved params.
  node._hiapiRestoring = false;
  const onConfigure = node.onConfigure;
  node.onConfigure = function (...args) {
    this._hiapiRestoring = true;
    try {
      return onConfigure?.apply(this, args);
    } finally {
      this._hiapiRestoring = false;
    }
  };

  const model = modelWidget(node);
  if (model) {
    const original = model.callback;
    model.callback = function (...args) {
      const result = original?.apply(this, args);
      if (node._hiapiRestoring) return result;
      const hint = describeFields(model.value);
      if (hint) console.info(`[HiAPI] ${model.value}: ${hint}`);
      // The user picked a model: fill this model's defaults (unless edited).
      Promise.resolve(loadCatalog()).then(() => {
        if (!node._hiapiRestoring) syncParams(node);
      });
      return result;
    };
  }

  if (typeof node.addWidget === "function") {
    const button = node.addWidget("button", "HiAPI defaults", null, () => {
      Promise.resolve(loadCatalog()).then(() => syncParams(node, { force: true }));
    });
    // A UI helper, not a node input: keep it out of workflows and /prompt.
    if (button) {
      button.serialize = false;
      button.options = { ...(button.options || {}), serialize: false };
    }
  }

  // Preload the catalog so the first model change is instant; nothing is written.
  Promise.resolve(loadCatalog());
}

app.registerExtension({
  name: EXTENSION_NAME,
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== "HiAPITask") return;
    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function (...args) {
      const result = onNodeCreated?.apply(this, args);
      install(this);
      return result;
    };
  },
  async nodeCreated(node) {
    if (node?.comfyClass === "HiAPITask") install(node);
  },
});
