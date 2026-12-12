# Irodori-TTS-Desktop — Google Colab 云端推理后端

本目录是在**不改动原项目任何文件**的前提下，基于现有 `Irodori-TTS-Desktop` 云端协议（`PROTOCOL_VERSION = 1`）专门为 **Google Colab GPU** 开发的推理后端。

启动后，直接在桌面端 **设置 → 云端后端** 中填入公网 HTTPS 地址与访问令牌，即可把语音生成（单条生成、预览、批量生成、参考音频克隆、LoRA 音色推理）全部交给 Google Colab GPU 执行。

---

## 目录结构

| 文件 | 作用 |
| --- | --- |
| `colab_server.py` | 适配 Colab 的 FastAPI 推理服务端（兼容桌面端 `/api/v1/*` 协议） |
| `colab_launcher.py` | 一键启动器：管理令牌、预下载模型、拉起服务并建立 Cloudflare/ngrok 公网 HTTPS 隧道 |
| `setup_colab.sh` | Colab 环境依赖安装脚本（严格保留 Colab 原生 CUDA PyTorch，不覆盖为 CPU 版） |
| `Irodori_TTS_Colab_Inference.ipynb` | 开箱即用的 Google Colab Notebook（带图形化参数表单与 Google Drive 持久化） |
| `selftest_colab.py` | 无 GPU 协议兼容性自检脚本（使用现有桌面端 `CloudClient` 实测全部接口） |

---

## 相比原 `irodori_tts/cloud/server.py` 的 Colab 专项优化

1. **显存模型常驻缓存（Warm Cache）**
   原版 `runners.py` 每次生成完都会调用 `runtime.unload()` 释放模型，导致每一句话都要重新从磁盘加载 3GB+ 权重。`colab_server.py` 通过 `RuntimeCache` 让模型与 DACVAE 编解码器常驻显存，仅在切换基座/精度、OOM 或缓存 LoRA 过多时才重建。
2. **修复桌面端上传 LoRA 路径 + 内容哈希缓存**
   桌面端 `worker.py` 上传 LoRA 时文件名为 `adapter.zip`（落盘在 `input/adapter.zip`），而原版 `runners.py` 只扫描 `input/adapter/*.zip`。`colab_server.py` 同时兼容两种路径，并对 `adapter.zip` 计算 SHA-256 解压到共享目录，同一训练音色多次推理直接复用已加载的 PEFT 适配器。
3. **Colab GPU 精度自适应（避开 T4 bf16 模拟陷阱）**
   - **T4（免费版，sm_75，15 GiB）**：无原生 bf16，`--precision auto` 对 `v4.1-small` 自动选用 `fp32`（约占 6.5 GiB，速度比 bf16 模拟更快）。
   - **L4 / A100（Pro 版，sm_80+）**：自动选用原生 `bf16`，速度与显存双优。
4. **支持 MeanFlow 4 步极速与低显存量化变体**
   启动时可直接选择 `--variant standard`、`--variant fast`（`Irodori-TTS-v4.1-Small-MF` 4 步蒸馏版，T4 上极快）或 `--variant low_vram`（int8 量化版，需 `--quantized` 安装 `torchao`）。
5. **免注册公网 HTTPS 隧道**
   默认内置 **Cloudflare Quick Tunnel**（自动下载 `cloudflared` 并生成 `https://xxxx.trycloudflare.com`），无需注册账号、无需配置密钥；也支持 `--tunnel ngrok` 作为备选。
6. **纯推理安全隔离**
   仅开放 `generate` / `batch` / `preview` 接口，若误点训练会直接返回明确提示，避免在推理实例上误占资源；额外提供 `POST /api/v1/unload` 手动释放显存。

---

## 快速上手（Google Colab）

1. 将整个 `colab_inference` 文件夹上传到你的 Google Drive（例如 `MyDrive/irodori-colab/colab_inference`），或推送到你的 Git 仓库中。
2. 在 Google Colab 中打开 `Irodori_TTS_Colab_Inference.ipynb`。
3. 菜单栏选择 **代码执行程序 → 更改运行时类型 → GPU（推荐 T4 / L4 / A100）**。
4. 按顺序运行 4 个单元格：
   - **Cell 1**：检查 GPU 并挂载 Google Drive（模型缓存和访问令牌会持久化在云盘）。
   - **Cell 2**：克隆 `irodori-cloudtranin-v1` 仓库并自动定位 `colab_inference`。
   - **Cell 3**：安装缺失的推理与 Web 依赖（不碰 CUDA PyTorch）。
   - **Cell 4**：启动服务并打印如下连接信息：
     ```text
     ====================================================================
       Irodori-TTS Google Colab Inference Backend READY
     ====================================================================
       GPU / Device : Tesla T4 (PyTorch 2.x)
       Variant      : standard | Precision: auto
       Public URL   : https://xxxx-xxxx.trycloudflare.com
       Access Token : xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
     ====================================================================
     ```
5. 打开本机 **Irodori-TTS-Desktop → 设置 → 云端后端**：
   - 开启「使用云端后端」
   - 填入 `Public URL` 和 `Access Token`
   - 点击 **测试连接**，看到 `已连接。设备：Tesla T4...` 即可直接生成语音。

---

## 命令行手动启动（Colab 终端 / 任意 Linux GPU）

```bash
# 1. 安装依赖（不覆盖 CUDA PyTorch）
bash colab_inference/setup_colab.sh

# 2. 启动推理后端 + Cloudflare 隧道
python3 colab_inference/colab_launcher.py \
  --repo-dir /content/irodori-cloudtranin-v1 \
  --workspace /content/drive/MyDrive/irodori-colab \
  --variant standard \
  --precision auto \
  --prefetch
```

### 常用参数

- `--variant fast`：使用 `v4.1-small` MeanFlow 4 步快速版（T4 推荐）。
- `--variant low_vram`：使用 int8 量化版（需先运行 `bash setup_colab.sh --quantized`）。
- `--base-map "v4.1-small=/path/to/Irodori-TTS-v4.1-Small"`：直接指定本地/云盘已有模型目录，跳过 Hugging Face 下载。
- `--tunnel ngrok --ngrok-token <你的Token>`：改用 ngrok 穿透。
- `--tunnel none`：仅本机监听 `127.0.0.1:7863`（适合调试）。

---

## 本机无 GPU 自检

在 Windows / Linux 上无需 GPU 或模型，即可用现有桌面端的 `CloudClient` 验证全部接口协议兼容性：

```bash
python colab_inference/selftest_colab.py
```
