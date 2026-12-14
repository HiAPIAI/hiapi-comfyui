// HiAPI API key lives in ComfyUI's settings, not on a node.
//
// Anything typed into a node widget ends up in the saved workflow and in the
// PNG/MP4 metadata ComfyUI writes, so the key is stored by the plugin itself in
// ComfyUI/user/hiapi/config.json (mode 600) and the setting field is cleared
// right after saving. The node only ever reads it from there or from the
// HIAPI_API_KEY environment variable.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const KEY_SETTING = "HiAPI.APIKey";
const STATUS_SETTING = "HiAPI.APIKeyStatus";
let muted = false;

async function readStatus() {
  try {
    const response = await api.fetchApi("/hiapi/config");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return await response.json();
  } catch (error) {
    console.warn("[HiAPI] could not read the key status:", error);
    return { configured: false, source: "none", last4: null };
  }
}

function describe(status) {
  if (status?.source === "env") return "configured from the HIAPI_API_KEY environment variable";
  if (status?.configured) return `configured (ends ${status.last4 ? `… ${status.last4}` : "stored"})`;
  return "not configured — paste your key above, or set HIAPI_API_KEY";
}

function setQuietly(id, value) {
  muted = true;
  try {
    app.ui.settings.setSettingValue(id, value);
  } catch (error) {
    console.warn("[HiAPI] could not update the setting:", error);
  } finally {
    muted = false;
  }
}

// The key field is always empty (the key is not kept in settings), so show the
// saved key as a mask in its placeholder — never the value itself.
function applyMask(status) {
  try {
    const input = document.getElementById(KEY_SETTING);
    if (!input) return;
    const placeholder = status?.configured
      ? status.source === "env"
        ? "set from HIAPI_API_KEY"
        : `hk-…${status.last4 || ""} (saved, click and paste to replace)`
      : "hk-… paste your key here";
    if (input.placeholder !== placeholder) input.placeholder = placeholder;
  } catch (error) {
    /* a masked hint is a nicety, never break the dialog over it */
  }
}

let maskTimer = null;
function watchSettingsDialog() {
  try {
    const observer = new MutationObserver(() => {
      clearTimeout(maskTimer);
      maskTimer = setTimeout(() => applyMask(lastStatus), 150);
    });
    observer.observe(document.body, { childList: true, subtree: true });
  } catch (error) {
    /* older frontend: the placeholder simply stays empty */
  }
}

let lastStatus = null;

async function refreshStatus() {
  const status = await readStatus();
  lastStatus = status;
  setQuietly(STATUS_SETTING, describe(status));
  applyMask(status);
  return status;
}

async function saveKey(value) {
  const key = String(value || "").trim();
  if (!key) return; // clearing is not what an empty field means
  try {
    const response = await api.fetchApi("/hiapi/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ api_key: key }),
    });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.error || `HTTP ${response.status}`);
    console.info("[HiAPI] API key saved outside the workflow");
  } catch (error) {
    console.error("[HiAPI] could not save the API key:", error);
    setQuietly(STATUS_SETTING, `not saved: ${error?.message || error}`);
    return;
  } finally {
    // Never leave the key sitting in the settings widget (it is persisted to
    // ComfyUI's settings file otherwise).
    setQuietly(KEY_SETTING, "");
  }
  await refreshStatus();
}

app.registerExtension({
  name: "HiAPI.Settings",
  async setup() {
    app.ui.settings.addSetting({
      id: KEY_SETTING,
      name: "HiAPI API key (paste once — saved to user/hiapi/config.json, never into workflows)",
      type: "text",
      defaultValue: "",
      onChange: (value) => {
        if (muted) return;
        saveKey(value);
      },
    });
    app.ui.settings.addSetting({
      id: STATUS_SETTING,
      name: "HiAPI API key status",
      type: "text",
      defaultValue: "checking…",
      onChange: () => {},
    });
    await refreshStatus();
    watchSettingsDialog();
  },
});
