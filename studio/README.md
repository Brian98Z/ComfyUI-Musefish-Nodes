# Musefish Studio

ComfyUI-Musefish-Nodes 插件的本地客户端。开箱即用，无需打开 ComfyUI 网页端——
图片/视频/音频增强与视频下载全部在工作台界面完成。

**功能**：PiD 图片超分 · PiD 视频超分 · DLSS5 图片增强 · DLSS5 视频增强 ·
UniverSR 音频超分 · 视频下载（通用平台 yt-dlp + 微信视频号内存解密）·
文件断点续传（直链/签名 CDN，并发分片 + 续传，默认存桌面；与 ComfyUI 的
`musefish_file_downloader` 节点共用插件里的 `musefish_fastdl.py`）·
语音识别 ASR（faster-whisper 多语种批处理 + funasr 中文带标点；可手动勾选「人声分离」先去伴奏再识别，默认关闭，与歌曲模式独立；模型库
统一模型库 `H:\ComfyUI_Mie_2026_V8.0\ComfyUI\models\audio_encoders\faster-whisper``（与 ComfyUI 插件 `musefish_asr` 节点共用同一引擎代码）·
AI Mastering 母带（本地混音：驱动 PhaseLimiter 精简引擎的 `phase_limiter.exe` 批处理，
四种母带模式 + 响度匹配 + **响度统一**（目标 −9/−14/−16/−23 LUFS，交付前实测并标注
实际 LUFS/真峰）+ **真峰上限**（0/−1/−2 dBTP），输出 WAV/MP3/AAC；
参数按当前算法动态显隐——`classic` 才有「响度匹配度」、`mastering5` 才有「响度提升强度」、
非 WAV 不显示「位深」，隐藏项不提交且切换后自动恢复上次选值）

## 架构

```
Electron 客户端(client/) ──┐
浏览器 http://127.0.0.1:17998 ──┴→ Studio 服务(server/, 17998)
                                        ├→ headless ComfyUI(17996, 隔离 base-directory)
                                        └→ 直连任务(yt-dlp / 微信解密 / 分片直链下载, 不经引擎)
```

- **单一事实源**：插件算法代码零复制，`data/custom_nodes/ComfyUI-Musefish-Nodes`
  是指向源插件目录的 junction；客户端只做编排，参数枚举与插件源码逐字对齐。
- **全链接映射**：Python 环境、ComfyUI 内核、插件全部经 NTFS junction 引入
  （`tools/link_models.py`，无需管理员权限），项目目录内没有 GB 级拷贝。
- **设置 → 模型管理**：重新扫描只读本地；检查更新获取上游文件版本；完整性校验读取本地文件并比较指纹。UltraFlux 与标准 VAE 分别校验。Whisper small 整套维护，不单独替换文件。按文件更新会备份同目录旧文件，共享模型库也会同步变化。PiD 保留本地 INT8，仅对照 [Comfy-Org 官方权重](https://huggingface.co/Comfy-Org/PixelDiT/tree/main/diffusion_models)。DLSS5、Studio NR 仅本地维护。
- 处理前检查当前选择的模型。缺失时按提示下载，完成后自动启用；人声分离只在开启时要求 Demucs。PiD 权重和本地引擎需手动放入对应目录，再重新扫描。
- **客户端不含模型**。分发时不附带模型目录、目录链接、缓存或本机模型索引。开发机可复用已有模型库；终端用户按功能下载。便携 EXE 仍需配套服务和运行环境。
- **隔离运行**：headless ComfyUI 以 `--base-directory data/` 启动，只加载 Musefish
  一个插件，独立 `input/ output/ temp/ user/`，与本机其他 ComfyUI 实例互不干扰。
- **下载实现单一来源**：`data/custom_nodes/ComfyUI-Musefish-Nodes/musefish_fastdl.py`
  同时被 Studio 的「文件断点续传」任务和 ComfyUI 的 `musefish_file_downloader` 节点导入，
  分片、检查点节奏、续传状态、代理探测、报错文案与进度数值（`ProgressReporter`）只有一份。
- **引擎可换**：设置面板可连接本机已装的任意 ComfyUI（手动填写或自动扫描端口），
  选择持久化到 `server/config.json`。
- **参数中文显示**：前端下拉统一显示为 `原文（中文）`（如 `auto（自动）`、
  `karras（Karras）`），提交值仍是 ComfyUI 原始枚举；纯技术后端名
  （`Kitchen`/`cuDNN`/`cuDNN TF32`）保持原文不翻译。

## 目录

| 目录 | 内容 |
|---|---|
| `server/` | Studio HTTP 服务（stdlib，17998）+ ComfyUI 监督器 + 工作流构建；`asr.py` 为 ASR 引擎（供 API 与 ComfyUI 节点共用） |
| `client/` | Electron 壳：健康探测复用既有服务，否则拉起 server |
| `runtime/` | `python/` 内嵌解释器 junction（`._pth` 约束的兄弟布局）+ `ComfyUI/` 内核 junction（统一引擎入口与运行时） |
| `engines/mastering/` | AI Mastering（PhaseLimiter）本地混音引擎，仅保留必要内容（42.5 MB，不入 git）：`phaselimiter/bin/phase_limiter.exe` + 其 DLL 闭包，`phaselimiter/resource/sound_quality2_cache`（20 MB 母带模型）与 `mastering_reference.json`，另附 `LICENSE`/`README.md`。GUI 前端与 GTK 运行时、其他 C++ 工具、GUI 检测数据均未随目录保留 |
| `data/` | 隔离 base-directory：custom_nodes、models、input/output/temp/user |
| `tools/link_models.py` | 代码/运行时 junction 建链（幂等，`--check` 校验） |
| `tools/get_models.py` | 模型填充：默认 junction；`--copy` 生成终端用户形态 |
| `uploads/`、`logs/` | 上传暂存、运行日志（运行时生成） |

## 使用

**获取客户端（推荐）**：从 [GitHub Releases](https://github.com/Brian98Z/ComfyUI-Musefish-Nodes/releases/latest) 下载
`MusefishStudio-Client-<版本>-win-x64.exe`（免安装 portable）；完整性用同发布页的
`SHA256SUMS.txt` 校验（PowerShell：`Get-FileHash .\MusefishStudio-Client-*-win-x64.exe`）。

**终端用户（自包含形态，无需安装 ComfyUI）**

```
python tools\env_setup.py        # 一键准备：venv + ComfyUI 内核 + 全部依赖（首装约 15-20 GB 下载）
start_server.bat                 # 启动服务（或由客户端自动拉起）
```

也可在 **设置 → 环境准备** 准备运行环境。无需批量下载模型；选择功能后，按缺失提示下载所需模型。
需要本机已装 Python 3.11+ x64（含 venv 组件）与 Git；venv 与引擎都落在
`runtime/venv`、`data/comfyui`，不依赖任何外部 ComfyUI 安装。

环境准备细节：
- ComfyUI 内核 pin 在 commit `b0b743566`（v0.39.0，与开发机验证版本一致）——主线后续版本
  已移除 `comfy.ldm.pixeldit`，而插件 PiD 节点硬依赖该模块，勿随意升级内核。
- pip 分两阶段：torch 单独走 pytorch.org cu130 源（2 GB 级 wheel 失败不连累其余），
  依赖与插件走镜像（默认清华，超时 60s 重试 5 次，防单包挂死拖垮整轮）。
- 克隆完成后会安装内核自带的 `requirements.txt`，与 bundle 清单做权威对齐
  （如 `comfyui-frontend-package` 版本必须跟随内核要求）。
- 模型目录 `data/models/` 下按类别放子目录（或指向外部模型库的 NTFS 符号链接/junction，
  即「映射链接方式引入」，不复制文件）；`data/extra_model_paths.yaml` 会把它挂进引擎。

**开发机（链接形态，零拷贝）**

```
python tools\link_models.py     # 首次：建立全部映射（校验：--check）
start_server.bat                # 启动：Studio 17998 + headless ComfyUI 17996
client\start_client.bat         # 桌面客户端（首次需 client\> npm install）
```
引擎目录解析链：`config.comfy_dir` → `data/comfyui`（自包含）→ `runtime/ComfyUI` junction（开发机）；
解释器解析链：`runtime/venv`（自包含）→ `runtime/python` junction（开发机）。

## API（本机）

| 方法 | 路由 | 说明 |
|---|---|---|
| GET | `/api/status` | server/引擎/链接状态 |
| GET | `/api/download/options` | 文件断点续传默认值：桌面路径 + 本机已监听代理列表 |
| GET | `/api/jobs/{id}` | 运行中任务的 `progress`：`pct` `speed`(MB/s) `eta`(s) `done` `total` `elapsed` `resumed` `text`；本地任务（AI Mastering）只给 `text`（引擎阶段 + 已耗时），无百分比 |
| — | 任务历史落盘到 `data/jobs.json`（上限 `config.json` 的 `jobs_max`，默认 200 条）；重启后恢复，未完成的标记为「服务重启，任务已中断」 |
| POST | `/api/upload` | multipart 字段 `file`，返回 `{path,name,bytes}` |
| POST | `/api/jobs` | `{task, input_path, params}`；task ∈ pid / pid_video / dlss5_image / dlss5_video / universr / mastering / video_download / wechat_download / file_download / asr_transcribe |
| POST | `/api/asr/model/download` | `{model}`：后台下载缺失识别模型（small/large-v3/large-v3-turbo/medium/funasr），进度走 `/api/asr/model/status` |
| GET | `/api/asr/model/status?model=…` | `{ready, active, pct, done_gb, total_gb, speed(GB/s), error}`；提交缺模型任务会先收 409 + `model_missing` |
| GET | `/api/jobs` · `/api/jobs/<id>` | 任务列表 / 详情（pending→running→done/error） |
| DELETE | `/api/jobs/<id>` | 取消运行中任务 |
| DELETE | `/api/outputs` | 一键清理：已完成任务连同产物/记录一并删除（运行中保留） |
| GET | `/api/models?kind=…` | 枚举映射后的模型文件 |
| GET | `/api/nodes/<Class>` | 透传引擎 `/object_info/<Class>`（参数 schema 单一来源） |
| POST | `/api/comfy/start` · `/api/comfy/stop` | 引擎手动启停 |
| POST | `/api/comfy/endpoint` | 切换引擎 `{host,port}`，持久化 |
| POST | `/api/comfy/scan` | 自动扫描本机 ComfyUI 端口 |
| GET | `/files/<job_id>/<file>` | 产物下载/内嵌播放（支持 HTTP Range） |

## 冒烟清单

1. `python tools/link_models.py --check` 全 ok
2. 启动后 `/api/status` 中 `comfy.running=true`（首启 30-90 s）
3. 视频下载：B 站链接 → done → 客户端内可直接播放（Range + MIME 已处理）
4. DLSS5 图片：上传任意图 → done → 出图（秒级）
5. UniverSR：上传音频 → done → 48 kHz FLAC
6. PiD 图片：上传图 → done → 4× 超分（首启加载 UNET+CLIP 约 1-2 分钟）
7. PiD 视频：上传短视频 → done → 4K mp4（含原音频；耗时随帧数线性）
8. 微信视频号：本机微信播放目标视频后，留空提交 → 自动解密下载
9. 文件断点续传：CivitAI 签名直链 → done → 进度含「已下载/总量 · 百分比 · MB/s · 剩余时间」；默认保存到电脑桌面
   （`保存目录` 可改），产物在桌面时卡片显示绝对路径；中断后重跑同参数自动续传
10. AI Mastering：音频处理 → AI Mastering 母带 → 上传音频 → done → 卡片内可直接播放产物

## 已知边界

- DLSS5 需 RTX 50 系（Blackwell）+ NGX 驱动；DLL 由 `data/models/dlss5` 提供。
- 进程生命周期：ComfyUI / 母带引擎 / 环境准备脚本都挂进 server 的 Windows Job Object
  （`server/proc_tree.py`，`KILL_ON_JOB_CLOSE`），server 被强杀（任务管理器、崩溃、
  `taskkill /F`）时子进程树随之结束；正常停止走 `taskkill /T`，取消母带任务按进程树杀
  （引擎会再起 ffmpeg）。已知边界：子进程在被 join 之前就已 fork 出去的孙进程不在 job 内，
  因此 join 紧跟 Popen 执行；ComfyUI 的两级进程（venv python → 系统 python）实测受控。
- 微信视频号下载依赖本机微信桌面客户端（密钥仅存在于其进程内存）。
- 文件断点续传：`代理=自动` 先直连、失败后换本机代理——优先 `config.json` 的
  `proxy`（若端口在监听），否则用 `GET /api/download/options` 探测到的客户端
  （Clash Verge/Mihomo 7897·7890、v2rayN 10809·10808、sing-box/Hiddify 2080·12334、
  Shadowsocks 1080）；签名直链常见 **HEAD 401 而 GET 200**，不要用 HEAD 判断链接过期。
- ffmpeg：默认从 PATH 解析；可在 `server/config.json` 的 `ffmpeg_dir` 指定
  （开发机指向 H 盘 ComfyUI 旁置 ffmpeg）。
- AI Mastering 母带：只保留引擎与母带模型，已迁到仓库内 `engines/mastering/`（`phaselimiter/bin/phase_limiter.exe`
  + `phaselimiter/resource/sound_quality2_cache`，约 42 MB），目录由 `server/config.json` 的
  `mastering_dir` 指向（可改用环境变量 `MUSEFISH_MASTERING_DIR`）；桌面 GUI 前端未随目录保留。
  引擎固定输出 44.1 kHz 立体声，中间波形写在任务目录 `tmp/` 并在任务结束时删除；
  响度统一在 WAV 管线完成，mp3/aac 由 ffmpeg 从该 WAV 转码（引擎自带的 mp3/aac 输出
  会绕过响度参考，实测目标 −14 却出 −6.3 LUFS，故不使用）；
  缺失时任务卡直接给出配置提示（409），不会静默失败。
- 8K PiD/DLSS5 任务显存/内存需求高；UniverSR `stem_mix` 需 Demucs 权重在位。
