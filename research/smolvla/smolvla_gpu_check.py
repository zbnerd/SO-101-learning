"""Windows / SO-101. Read-only. Run from VS Code. No training or CUDA allocation."""
from datetime import datetime
from pathlib import Path
import csv
import os
import shutil
import subprocess
import sys

ROOT = Path.home() / "SO-101-learning" / "outputs" / "smolvla_multicolor_8k"


def fit_status(root):
    print("\n[최근 학습 기록] PC 현지 시각")
    runs = sorted(root.glob("fit_*"), reverse=True)[:3]
    if not runs:
        print("학습 폴더를 찾지 못함", root)
    for d in runs:
        print(d.name)
        log = d / "train.csv"
        if log.exists():
            try:
                with log.open(encoding="utf-8-sig", newline="") as f:
                    rows = [r for r in csv.DictReader(f) if r.get("vram_GiB")]
                last = datetime.fromtimestamp(log.stat().st_mtime)
                print("  CSV 수정 시각", last.strftime("%Y-%m-%d %H:%M:%S"))
                if rows:
                    print("  마지막 기록 단계", rows[-1]["mc_step"],
                          "기록된 텐서 메모리 최댓값 %.2f GiB" % max(float(r["vram_GiB"]) for r in rows))
                else:
                    print("  기록된 스텝 없음")
            except (OSError, ValueError, KeyError, csv.Error) as e:
                print("  CSV 읽기 실패", e)
        for cp in sorted(d.glob("recovery_??????.pt")):
            print("  복구 파일", cp.name)
        for p in sorted(d.glob("step_*")):
            if (p/"pretrained_model"/"model.safetensors").is_file():
                print("  파일 존재", p.name, "resume.pt", (p/"resume.pt").is_file())


PS = r"""
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$ErrorActionPreference = 'Stop'
try {
    $mem = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
    $os = Get-CimInstance Win32_OperatingSystem
    'RAM total {0:N2} GiB | available {1:N2} GiB' -f ($os.TotalVisibleMemorySize / 1MB), ($mem.AvailableBytes/1GB)
    'Commit {0:N2} / {1:N2} GiB | remaining {2:N2} GiB' -f ($mem.CommittedBytes/1GB), ($mem.CommitLimit/1GB), (($mem.CommitLimit-$mem.CommittedBytes)/1GB)
    'Pagefile automatic = {0}' -f (Get-CimInstance Win32_ComputerSystem).AutomaticManagedPagefile
    $pages = @(Get-CimInstance Win32_PageFileUsage)
    'Pagefile count = {0}' -f $pages.Count
    foreach ($p in $pages) {
        'Pagefile {0} {1} MiB allocated / {2} MiB used' -f $p.Name,$p.AllocatedBaseSize,$p.CurrentUsage
    }
    'System drive free {0:N1} GiB' -f ((Get-PSDrive -Name ($env:SystemDrive.TrimEnd(':'))).Free/1GB)
} catch { 'Memory query failed: ' + $_.Exception.Message }
try {
    Get-Process -Name python,pythonw -ErrorAction SilentlyContinue | ForEach-Object {
        'Python PID {0} | private {1:N2} GiB | working set {2:N2} GiB' -f $_.Id, ($_.PrivateMemorySize64/1GB), ($_.WorkingSet64/1GB)
    }
    Get-CimInstance Win32_VideoController | ForEach-Object { 'Adapter: {0}, driver {1}' -f $_.Name,$_.DriverVersion }
} catch { 'Adapter or process query failed.' }
$since = (Get-Date).AddHours(-24)
foreach ($log in @('System','Application')) {
    $filter = @{ LogName=$log; StartTime=$since }
    if ($log -eq 'System') {
        $filter.Level = @(1,2,3)
    } else { $filter.Id = @(1000,1001,1002) }
    $count = 0
    '--- ' + $log + ' (24h) ---'
    try {
        Get-WinEvent -FilterHashtable $filter -ErrorAction Stop | ForEach-Object {
            $ev = $_
            $include = $ev.ProviderName -in @('Display','nvlddmkm','Microsoft-Windows-Resource-Exhaustion-Detector','Microsoft-Windows-WHEA-Logger','igfx','igfxn','Microsoft-Windows-DxgKrnl')
            $detail = ''
            if ($log -eq 'Application') {
                $include = $false
                $data = @{}
                foreach ($x in ([xml]$ev.ToXml()).Event.EventData.Data) {
                    if ($x.Name) { $data[[string]$x.Name] = [string]$x.InnerText }
                }
                if ($data['EventName'] -eq 'LiveKernelEvent') {
                    $include = $true
                    $detail = 'LiveKernelEvent ' + $data['P1']
                } elseif ($data['AppName'] -match '^pythonw?[.]exe$' -or $data['P1'] -match '^pythonw?[.]exe$') {
                    $include = $true
                    $detail = 'Python ' + $data['EventName'] + ' ' + $data['ModuleName'] + ' ' + $data['ExceptionCode']
                }
            } elseif ($ev.ProviderName -eq 'Microsoft-Windows-Resource-Exhaustion-Detector' -and $ev.Id -eq 2004) {
                $detail = 'System commit exhaustion'
            } elseif ($ev.Id -eq 4101 -and $ev.ProviderName -eq 'Display') {
                $detail = 'Display recovery'
            } elseif ($ev.Level -gt 3) { $include = $false }
            if ($include) {
                if ($count -lt 24) { '{0:yyyy-MM-dd HH:mm:ss} {1} ID={2} {3}' -f $ev.TimeCreated,$ev.ProviderName,$ev.Id,$detail }
                $count += 1
            }
        }
    } catch {
        if ($_.FullyQualifiedErrorId -notlike 'NoMatchingEventsFound*') { 'Log query warning: ' + $_.Exception.Message }
    }
    'Matching entries: ' + $count
}
"""


def run(cmd, timeout):
    try:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
        print((proc.stdout or proc.stderr).decode("utf-8", errors="replace").strip())
    except (OSError, subprocess.TimeoutExpired) as e:
        print("조회 실패 또는 시간 초과", type(e).__name__)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    print("SO-101 읽기 전용 진단", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    if os.name != "nt":
        print("학습한 Windows PC에서 실행하세요.")
        return
    fit_status(ROOT)
    print("\n[현재 메모리와 최근 Windows 기록]", flush=True)
    ps = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    run([str(ps), "-NoProfile", "-NonInteractive", "-Command", PS], 40)
    print("\n[현재 NVIDIA 상태] 중단 당시 수치는 아닙니다.", flush=True)
    smi = shutil.which("nvidia-smi.exe")
    if smi:
        run([smi, "--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu,temperature.gpu",
             "--format=csv"], 8)
    else:
        print("nvidia-smi.exe를 찾지 못했습니다.")
    print("진단 종료. 학습과 설정 변경은 없습니다.")


if __name__ == "__main__":
    main()
