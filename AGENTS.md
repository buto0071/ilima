# AGENTS.md — Automated Setup & Verification Guide for Ilima

Use this playbook when asked to build, configure, start, or verify Ilima on a user's Coordinator and Worker machine(s).

## Critical Agent Execution Rules (Windows / PowerShell 5.1)
1. **Run build, filesystem, firewall, and daemon commands outside the sandbox (`BypassSandbox: true`):**
   - Inspecting model folders outside the repository root, acquiring Cargo's `.cargo-build-lock` under `target\release\`, adding Windows Firewall rules, auto-downloading `./runtime` from GitHub, and binding LAN sockets (`0.0.0.0:3000`, `0.0.0.0:8081`, `UDP 5353` mDNS) will fail with `Access is denied (os error 5)` or socket errors if run inside a restricted sandbox.
2. **Stop stale processes before building or starting:**
   - A running `ilima.exe` or `llama-server.exe` locks `.\target\release\ilima.exe` (breaking `cargo build --release`) and holds ports `3000`/`8081`. Always stop existing processes first:
     ```powershell
     Get-Process ilima, llama-server, rpc-server, ggml-rpc-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
     ```
3. **Stage MinGW runtime DLLs into `.\target\release\` after building (mandatory for `/join` workers):**
   - When `ilima.exe` is compiled with the Windows GNU/MinGW toolchain (`x86_64-pc-windows-gnu`), it dynamically links `libstdc++-6.dll`, `libgcc_s_seh-1.dll`, and `libwinpthread-1.dll`.
   - `cargo build --release -p ilima` does **not** copy those DLLs into `.\target\release\`. If they are missing from `.\target\release\`, `http://<COORDINATOR_LAN_IP>:3000/download/<dll>` returns HTTP 500 during `irm .../join | iex`, and `ilima.exe worker` crashes immediately on the worker machine. Always copy them right after building (see **Step 2**).
4. **PowerShell 5.1 Compatibility:**
   - Do not use bash `&&` chains in Windows PowerShell 5.1; use `;` or separate lines.
   - Do **not** run `Invoke-WebRequest` (especially `-Method Head` against `/download/*`) without `-UseBasicParsing` or `-OutFile`; in Windows PowerShell 5.1, `Invoke-WebRequest` without `-UseBasicParsing` invokes the IE DOM parser and can hang indefinitely in non-interactive shells.

## Architecture & Ports
- **Coordinator (`ilima start --config ilima.json`):**
  - `TCP 3000` — HTTP API, OpenAI `/v1/*` proxy, Web Dashboard, and Windows worker `/join` bootstrap.
  - `TCP 8081` — Managed `llama-server` instance (configurable via `server_port`).
  - `TCP 4001-4100`, `UDP 5353` — libp2p / mDNS peer discovery.
- **Worker (`ilima worker --config ilima.json`):**
  - `TCP 50052` — `ggml-rpc-server` / `rpc-server` (configurable via `rpc_port`).
- **Version invariant:** Coordinator and every Worker MUST run the exact same `llama.cpp` tag (`b13578`). `ilima` auto-downloads `b13578` Vulkan (Windows/Linux) or Metal (macOS) into `./runtime` if `llama_bin_dir` is missing.

## Step 1: Check Prerequisites & Stop Stale Processes
Verify tools and stop any leftover instances before building:
```powershell
rustc --version
cargo --version
node --version   # optional, only needed if ilima-dashboard/dist/index.html is missing
Get-Process ilima, llama-server, rpc-server, ggml-rpc-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
```

## Step 2: Build & Stage MinGW Runtime DLLs
From the repo root, build the release binary and immediately copy the MinGW runtime DLLs next to `.\target\release\ilima.exe` so LAN workers using `/join` can download them:
```powershell
cargo build --release -p ilima
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# Mandatory on Windows GNU/MinGW builds so /download/* and /join work for LAN workers:
$gcc = Get-Command gcc -ErrorAction SilentlyContinue
if ($gcc) {
    $mingwBin = Split-Path $gcc.Source
    foreach ($dll in @("libstdc++-6.dll", "libgcc_s_seh-1.dll", "libwinpthread-1.dll")) {
        $src = Join-Path $mingwBin $dll
        if (Test-Path $src) {
            Copy-Item $src -Destination ".\target\release\$dll" -Force
        }
    }
}
Get-ChildItem .\target\release\ilima.exe, .\target\release\*.dll -ErrorAction SilentlyContinue | Select-Object Name, Length
```
Optional dashboard build (only needed if `ilima-dashboard/dist/index.html` does not already exist; `ilima` serves `ilima-dashboard/dist` automatically):
```powershell
if (-not (Test-Path "ilima-dashboard/dist/index.html")) {
    Push-Location ilima-dashboard
    npm ci
    npm run build
    Pop-Location
}
```

## Step 3: Create or Update `ilima.json` on the Coordinator
1. Start from `ilima.example.json` to create `ilima.json` (if the user explicitly asked to configure a specific model, update `ilima.json` with that model; otherwise ask before overwriting an existing custom `ilima.json`).
2. Resolve the `.gguf` model path:
   - If the user provides a **directory path** instead of a `.gguf` file path, list the directory (`Get-ChildItem "<DIR>"`), ignore vision projectors (`mmproj-*.gguf`), standalone drafters (`mtp-*.gguf`, `dflash-*.gguf`), and non-initial shards (`*-00002-of-*.gguf`), and select the primary model `.gguf` file.
   - Use forward slashes (`/`) in JSON paths (e.g. `"C:/Users/.../Qwen3.8-27B-Q4_K_M.gguf"`).
   - Add the model's parent directory (or direct `.gguf` file path) to `models_dirs` in `ilima.json` (Ilima scans recursively up to depth 4), and set `model_path` to the full path of the primary `.gguf` file so it auto-loads on startup (or leave `model_path: null` to start idle).
3. Leave `"llama_bin_dir": "./runtime"` so `b13578` auto-downloads on first run, unless the user already has a `llama.cpp` `b13578` directory (then point `llama_bin_dir` there).
4. Leave `"workers": []`, `"tensor_split": null`, and `"local_vram_mb": 0` for automatic LAN discovery, VRAM probing, and split calculation.
5. **Speculative decoding is auto-detected per model** (`dflash-*.gguf` → `draft-dflash2`/`draft-dflash`, embedded `.nextn.` → `draft-mtp`, otherwise plain decoding). Leave global `spec_type` and `draft_model` as `null` unless overriding via `model_overrides`.

## Step 4: Open Firewall & Start the Coordinator (Windows)
Ensure Windows Firewall allows inbound `TCP 3000` (HTTP API, `/join`, `/download/*`, `/runtime/*`), `TCP 4001-4100` (libp2p), and `UDP 5353` (mDNS) on `Private,Domain` so LAN workers can connect:
```powershell
if (-not (Get-NetFirewallRule -DisplayName "Ilima Coordinator" -ErrorAction SilentlyContinue)) {
    New-NetFirewallRule -DisplayName "Ilima Coordinator" -Direction Inbound -Action Allow -Protocol TCP -LocalPort 3000,4001-4100 -Profile Private,Domain -ErrorAction SilentlyContinue | Out-Null
    New-NetFirewallRule -DisplayName "Ilima mDNS" -Direction Inbound -Action Allow -Protocol UDP -LocalPort 5353 -Profile Private,Domain -ErrorAction SilentlyContinue | Out-Null
}
.\target\release\ilima.exe start --config ilima.json
```
Wait for `Dashboard API listening on http://0.0.0.0:3000` in stdout. Note: first launch may take a minute while `./runtime` downloads `llama.cpp` `b13578` from GitHub.

## Step 5: Connect a Worker (Optional, for Multi-GPU Splitting)
- **Pre-check on Coordinator before giving the `/join` command:** Confirm `.\target\release\ilima.exe` and (on MinGW builds) `.\target\release\libstdc++-6.dll`, `.\target\release\libgcc_s_seh-1.dll`, and `.\target\release\libwinpthread-1.dll` exist in `.\target\release\`.
- **Windows worker (recommended):** Ask the user (or run on the worker machine) in PowerShell, replacing `<COORDINATOR_LAN_IP>` with the Coordinator's physical LAN IP (`192.168.x.x` or `10.x.x.x`, NOT Tailscale `100.x` or WSL `172.x`):
  ```powershell
  irm http://<COORDINATOR_LAN_IP>:3000/join | iex
  ```
  - For NVIDIA workers, optionally download the official `llama-b13578-bin-win-cuda-*` zip (and companion `cudart-llama-bin-win-cuda-*` zip) into the worker's `Downloads` folder first so `/join` detects/extracts CUDA automatically instead of falling back to Vulkan.
- **Manual worker:** Copy `ilima.worker.example.json` to `ilima.json` on the worker and run:
  ```powershell
  .\target\release\ilima.exe worker --config ilima.json
  ```

## Step 6: Verify Everything Works
Run these checks against the Coordinator:
```powershell
# 1. Confirm API is up and wait until model_status is "Active" (also check active_workers / active_tensor_split)
Invoke-RestMethod http://localhost:3000/api/status | ConvertTo-Json -Depth 4

# 2. Confirm discovered .gguf models
Invoke-RestMethod http://localhost:3000/v1/models | ConvertTo-Json -Depth 4

# 3. Confirm detected LAN workers (if using a second machine)
Invoke-RestMethod http://localhost:3000/api/peers | ConvertTo-Json -Depth 4

# 4. Smoke-test inference (replace <MODEL_FILENAME> with an id from /v1/models)
# Note: Use max_tokens = 128 (not 16) when reasoning_effort is enabled so thinking tokens do not exhaust max_tokens before emitting message.content.
$body = @{
  model = "<MODEL_FILENAME>"
  messages = @(@{ role = "user"; content = "Reply with only the word OK." })
  max_tokens = 128
} | ConvertTo-Json -Depth 4
Invoke-RestMethod -Method Post -Uri http://localhost:3000/v1/chat/completions -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 6
```

## Troubleshooting Checklist
- **Worker ran `/join` but immediately exited or failed to connect:**
  1. Check if `libstdc++-6.dll`, `libgcc_s_seh-1.dll`, and `libwinpthread-1.dll` are present in `.\target\release\` on the Coordinator (required when `ilima.exe` is built with MinGW `x86_64-pc-windows-gnu`). If missing, copy them from `Split-Path (Get-Command gcc).Source` into `.\target\release\` and re-run `irm http://<COORDINATOR_LAN_IP>:3000/join | iex` on the worker.
  2. Check Windows Firewall allows inbound `TCP 3000,4001-4100` and `UDP 5353` on the Coordinator and `TCP 50052,4001-4100` and `UDP 5353` on the Worker (`Private,Domain`).
  3. Confirm both machines are on the same physical LAN subnet (`192.168.x.x` or `10.x.x.x`), or set `"workers": ["<WORKER_LAN_IP>:50052"]` in the Coordinator's `ilima.json` and call `Invoke-RestMethod -Method Post -Uri http://localhost:3000/api/cluster/reload`.
- **RPC protocol / crash on model load:** Verify both Coordinator and Worker run the exact same `llama.cpp` build (`b13578`).
- **Slow prefill or decode over Ethernet:** Verify the link negotiated at `1000 Mbps` (Gigabit), not `100 Mbps` (`Get-NetAdapter | Select Name, LinkSpeed`), and prefer wired Ethernet over Wi-Fi.
- **Worker fell back to CPU/iGPU:** Run `& .\runtime\llama-server.exe --list-devices` on the worker and confirm the discrete GPU appears (`CUDA0` or `Vulkan0`).