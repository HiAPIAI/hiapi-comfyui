# HiAPI for ComfyUI

Generate **images, video and audio** inside ComfyUI with one HiAPI API key. Two nodes, one
[unified async task API](https://hiapi.ai/en/docs/api-references/media-generation/create-task):

| Node | What it does |
| --- | --- |
| **HiAPI Task** | Submits a generation task for the selected model and returns the result |
| **HiAPI Get Task Result** | Re-reads any task by id (for runs that timed out or were cancelled) |

The model list is generated from HiAPI's public model index, so new models appear without
updating this package.

![HiAPI nodes in ComfyUI](docs/hiapi-node.png)

## Install

**ComfyUI Manager** – search for `HiAPI` and install.

**Manual**

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/HiAPIAI/hiapi-comfyui.git
pip install -r hiapi-comfyui/requirements.txt
```

Restart ComfyUI. The nodes are under `HiAPI` in the node menu (right-click → Add Node → HiAPI).

Requires ComfyUI with Python 3.9+. `torch`, `numpy` and `pillow` come with ComfyUI; the plugin
adds only `requests`.

## Add your API key

Create a key at <https://hiapi.ai/en/dashboard/api-keys>, then either

* open ComfyUI **Settings → HiAPI API key**, paste it and press Enter, or
* export it once and restart ComfyUI:

  ```bash
  export HIAPI_API_KEY="hk-..."
  ```

![HiAPI API key in the settings panel](docs/hiapi-settings.png)

The key is **never stored in a workflow or on a node**: the plugin writes it to
`ComfyUI/user/hiapi/config.json` with `0600` permissions (the settings field clears itself right
after saving) and reads it from there, or from `HIAPI_API_KEY`, which wins. That also means the
key cannot end up in the PNG/MP4 metadata ComfyUI records, so `examples/` and screenshots are safe
to share.

## Quick start: text to image

1. Add **HiAPI Task** and **Save Image**.
2. Connect `HiAPI Task.image` → `Save Image.images`, or `HiAPI Task.video` → `Save Video.video`.
3. Pick a model, e.g. `flux-2-klein-4b/text-to-image`, type a prompt, queue.

`params_json` can stay empty: empty means "use the selected model's schema defaults", so the first
run works without touching it. Picking a different model fills in that model's defaults (unless you
edited the field), and **HiAPI defaults** refills them at any time. Loading a workflow or refreshing
the model catalog never rewrites `params_json`.

## Node inputs

### HiAPI Task

| Input | Type | Notes |
| --- | --- | --- |
| `model` | dropdown | Online image / video / audio models, grouped by category (image → video → audio, alphabetical inside a group). |
| `prompt` | text | Goes to the model's `prompt` field, or `text` for speech models. |
| `params_json` | JSON text | Every other model parameter, e.g. `{"resolution": "1 MP", "aspect_ratio": "16:9"}`. Empty = schema defaults. Values here override the widgets. |
| `seed` | int | Passed to models that declare a `seed` field; `control_after_generate` is on, so queueing again changes it. |
| `wait_timeout_seconds` | int | `-2` = auto (30 min for video models, 10 min for image and audio), `-1` = wait until the task finishes, `0` = submit and return the task id at once, a positive number = that many seconds. |
| `image` | IMAGE (optional) | Uploaded to HiAPI and filled into the model's image field. |

### HiAPI Get Task Result

| Input | Type | Notes |
| --- | --- | --- |
| `task_id` | string | The `task_id` output of a previous run (or the id from the HiAPI dashboard). |
| `wait_timeout_seconds` | int | `-2` = auto (15 min), `-1` = wait until the task finishes, `0` = read the current state once. |

### Outputs (both nodes)

| Output | Type | Notes |
| --- | --- | --- |
| `output_url` | STRING | Result URL(s), one per line. Handy for scripting and for `params_json` reuse. |
| `image` | IMAGE | First/batched result image, when the model returns images. |
| `video` | VIDEO | Result video (`STRING` file path on ComfyUI builds without the VIDEO type). |
| `audio` | AUDIO | Result audio waveform. |
| `task_id` | STRING | HiAPI task id — keep it, it is the receipt for the run. |

Outputs the model does not produce stay empty (`None`), so wire only what the model returns.

## Which parameters does a model take?

`params_json` follows the model's own schema at <https://hiapi.ai/docs/models.json>. A few
examples:

```jsonc
// image, text to image
{"resolution": "0.25 MP", "aspect_ratio": "16:9", "output_format": "png"}
// image, image to image — the wired IMAGE fills image_urls, or pass URLs yourself
{"image_urls": ["https://…"], "resolution": "0.5 MP"}
// image, edit models that take several references
{"image_input": ["https://…", "https://…"], "resolution": "1K"}
// video
{"resolution": "480p", "duration": 5, "aspect_ratio": "16:9", "generate_audio": false}
// video, image to video — the wired IMAGE fills first_frame_url
{"first_frame_url": "https://…", "duration": 4, "resolution": "720p"}
// speech
{"text": "Hello from HiAPI", "voice": "Emily_v3.1", "language": "English"}
```

The model page linked from <https://hiapi.ai/en/models> lists every field, its type and its
allowed values.

## Example workflows

`examples/` holds ready-made graphs in both formats ComfyUI uses:

| File | What it does |
| --- | --- |
| `text-to-image.workflow.json` | `flux-2-klein-4b/text-to-image` → Save Image |
| `image-to-image.workflow.json` | Load Image → `flux-2-klein-4b/image-to-image` → Save Image |
| `text-to-video.workflow.json` | `seedance-2.0-mini` → Save Video |
| `text-to-speech.workflow.json` | `qwen-audio-3.1-tts-flash` → Save Audio |
| `get-task-result.workflow.json` | `HiAPI Get Task Result` → Save Image |

The `*.workflow.json` files are UI workflows: drag one onto the ComfyUI canvas. The matching
`*.api.json` files are the same graphs in `/prompt` API format, for scripts and CI:

```bash
curl -s http://127.0.0.1:8188/prompt \
  -H 'Content-Type: application/json' \
  -d "{\"prompt\": $(cat examples/text-to-image.api.json)}"
```

For `image-to-image`, copy `examples/example.png` into `ComfyUI/input/` first (the graph loads
`example.png`).

## How it behaves

* **Billing follows ComfyUI's cache.** One queue with the same inputs as the previous run is a
  cache hit: nothing is submitted and nothing is charged. A changed input (prompt, model,
  `params_json`, seed) is a new generation and is charged once; `seed`'s *control after generate*
  therefore defaults to `fixed` — switch it to `randomize` only if you do want a new paid
  generation per queue.
* **One run = one `Idempotency-Key`.** Retries inside a run (timeouts, connection resets, 409
  "still being accepted", 5xx) reuse that key, so a retry never pays twice.
* **Timeouts are not failures.** When `wait_timeout_seconds` runs out, the node returns an empty
  result plus the `task_id`; attach **HiAPI Get Task Result** with that id later. The task keeps
  running on HiAPI's side. `-2` (the default) is auto: 30 minutes for video models, 10 minutes for
  image and audio, so a 20-minute video is not cut short; use `-1` to always wait until the end.
* **Cancel stops the wait, not the task.** The generation is already running (and billed), so the
  node ends with an error that contains the task id and points at **HiAPI Get Task Result** — the
  id is also printed to the console.
* **Live status.** The node's status line (same text in the ComfyUI console) is updated on every state
  change and reprinted every 30 seconds while the task runs, e.g.
  `HiAPI task tk-…: handling (5m30s)` — a 20-minute video is visibly alive instead of one stale line.
  A progress bar follows the wait budget.
* **Model routes.** Some catalog ids carry a route (`gpt-image-2.5-flare@pro`). The dropdown keeps
  that spelling; the request splits it into the documented top-level `route` field, so a new route
  keeps working without a plugin update.
* **`image` upload** posts the PNG to `POST /v1/uploads` (free) and puts the returned URL into the
  first image field the model declares: `image_urls`, `image_input`, `first_frame_url`,
  `image_url`, `reference_image_urls`.
* **Model list**: fetched from <https://hiapi.ai/docs/models.json> in a background thread, cached
  for 24 h under `ComfyUI/user/hiapi/models_cache.json`, falling back to the snapshot shipped in
  `models_snapshot.json` when offline. Delete the cache file to force a refresh.

## Billing

Every run is charged by HiAPI at the prices on <https://hiapi.ai/en/pricing> — per image, per
second of video, per song, per second of speech. The free endpoints the plugin also uses
(`/v1/account/balance`, `/v1/uploads`, the model index) cost nothing. Stop a workflow before it
queues if a run is expensive.

## Shared or remote ComfyUI

A key saved on the server belongs to the server, not to the person clicking Queue: **everyone who
can submit a workflow can spend that key's balance**. That is fine for your own machine and wrong
for a shared one.

* Saving a key from the browser is accepted only from `127.0.0.1` / `::1`. Requests coming from
  another machine get `403` and are told to use the environment variable; set
  `HIAPI_ALLOW_REMOTE_CONFIG=1` on the server only if you have your own authentication in front.
* For a shared or hosted instance, prefer `HIAPI_API_KEY` in the server environment (read-only for
  users), or deploy one ComfyUI per person with their own key.
* A shared instance with a server key needs authentication in front of ComfyUI (reverse proxy,
  VPN, or ComfyUI's own user system) — the plugin cannot tell your users apart, and it bills them
  all to the same key. There is no per-user quota in the plugin.
* The settings field only ever shows a mask (`hk-…abcd`); the key itself is written to
  `user/hiapi/config.json` (mode 600) and never into a workflow or a generated file.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `HiAPI: No HiAPI API key` | Paste one in ComfyUI **Settings → HiAPI API key**, or export `HIAPI_API_KEY` and restart ComfyUI. |
| `401 / 403` | Key is wrong or revoked — create a new one. |
| `402` | Out of balance — top up at <https://hiapi.ai/en/dashboard>. |
| `model … needs image_urls` | The model is image-to-image: wire an IMAGE into the `image` socket or set the field in `params_json`. |
| `422` + a field name | `params_json` has a value the model rejects; the node already validates enums, so check the model page for the field type. |
| Video output is a file path | Your ComfyUI build has no `VIDEO` type; connect the `video` output to a string consumer or use `output_url`. |
| Model dropdown is short | You are offline and using the bundled snapshot; reconnect and restart, or delete `ComfyUI/user/hiapi/models_cache.json`. |

## Development

```bash
python -m unittest discover -s tests -t tests
```

The tests use a fake HTTP session — no key, no network, no charge.

Layout: `py/hiapi_api.py` (HTTP client), `py/hiapi_catalog.py` (model index),
`py/hiapi_nodes.py` (nodes), `py/hiapi_media.py` (tensor/file conversion),
`py/hiapi_routes.py` (`GET /hiapi/models` for the frontend), `web/hiapi_task.js`
(params defaults), `examples/` (ready-to-run workflows).

## Before publishing

```bash
python -m unittest discover -s tests -t tests   # includes the "no key in the repo" checks
comfy node validate
```

The suite fails if a `hk-…` key-looking string is in a shipped file, if the live `HIAPI_API_KEY`
appears anywhere in the repository, or if an example workflow carries an `api_key` field. The
screenshots under `docs/` are taken from a node that has no key field at all, so they can only
leak a key if an old window is captured.

## Support

* Docs: <https://hiapi.ai/en/docs>
* API reference: <https://hiapi.ai/en/docs/api-references/media-generation/create-task>
* Issues: <https://github.com/HiAPIAI/hiapi-comfyui/issues>
* Website: <https://hiapi.ai>

MIT licensed.

---

## 中文说明

HiAPI ComfyUI 插件只有两个节点：

1. **HiAPI Task**：选模型（在线且为异步任务协议的图片/视频/音频模型），填 prompt，其余参数写在
   `params_json`（留空即用该模型的默认值，节点上的 **HiAPI defaults** 按钮可重新生成默认值），
   接上 IMAGE 会自动上传并填进该模型的**图片**字段（视频、音频 URL 字段不会自动填，需要写进
   `params_json`）。输出 `output_url / image / video / audio / task_id`。
2. **HiAPI Get Task Result**：用 `task_id` 把结果找回来，适合超时或手动取消之后。

要点：

- key 不进节点、不进工作流：在 ComfyUI **设置 → HiAPI API key** 粘贴一次（存到
  `ComfyUI/user/hiapi/config.json`，权限 600），或设置环境变量 `HIAPI_API_KEY`（优先）。
- 共享/远程实例：服务器上的 key 会被所有能提交工作流的人共用并扣费。设置面板保存 key 默认只接受
  本机（127.0.0.1 / ::1）请求，其他机器返回 403；多人共用请各自部署一份，或在外层加鉴权，线上
  机器用环境变量 `HIAPI_API_KEY` 而不是面板保存。
- 一次运行只用一个幂等键，网络重试不会重复扣费；超时不算失败，会输出 `task_id`，之后用
  Get Task Result 取回。
- 模型列表来自 https://hiapi.ai/docs/models.json（后台线程拉取，缓存 24 小时，离线用包里的快照），
  上新模型不需要更新插件。
- 计费按 HiAPI 官网价格，见 https://hiapi.ai/en/pricing 。
- 示例工作流在 `examples/`，装法见上面的 Install。
