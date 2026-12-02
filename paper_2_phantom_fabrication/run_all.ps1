[CmdletBinding()]
param (
    [string]$FolderImage = "",
    [string]$Annotations = "",
    [string]$Model = "r18",
    [string]$YoloModel = "",
    [string]$YoloNmsFreeModel = "",
    [string]$Tasks = "0,1,2,3,4,5,6,7,8,9",
    [string]$Stage = "all",
    [int]$NumImages = 0,
    [string]$Seeds = "42,123,456",
    [string]$Device = "auto",
    [int]$BatchSize = 0,
    [string]$OutputDir = "outputs",
    [string]$CacheDir = "cache/adv_cache_640",
    [string]$FigDir = "fig",
    [switch]$SkipCacheGen,
    [switch]$ForceRecompute,
    [switch]$SyncOnly,
    [switch]$SkipPaperCompile,
    [switch]$RandomStart,
    [switch]$QuickMode
)

$ErrorActionPreference = "Stop"

if ($SyncOnly -or ($Stage -eq "figures") -or ($Stage -eq "sync")) {
    $Tasks = "7,8,9"
} elseif ($Stage -eq "benchmark") {
    $Tasks = "0,1,4,7,8,9"
} elseif ($Stage -eq "ablations") {
    $Tasks = "2,3,7,8,9"
} elseif ($Stage -eq "causal") {
    $Tasks = "5,7,8,9"
} elseif ($Stage -eq "latency") {
    $Tasks = "6,8,9"
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$PythonCmd = "python"
if (Test-Path "..\.venv\Scripts\python.exe") {
    $PythonCmd = (Resolve-Path "..\.venv\Scripts\python.exe").Path
} elseif (Test-Path ".venv\Scripts\python.exe") {
    $PythonCmd = (Resolve-Path ".venv\Scripts\python.exe").Path
}

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host " KHỞI ĐỘNG HỆ THỐNG THỰC NGHIỆM PAPER 2 v3.0 (WINDOWS POWERSHELL)" -ForegroundColor Cyan
Write-Host "----------------------------------------------------------------------"
Write-Host " Mô hình RT-DETR  : $Model"
Write-Host " Thư mục ảnh COCO : $(if ($FolderImage) { $FolderImage } else { '(sync_only)' })"
Write-Host " Danh sách Tasks  : $Tasks"
Write-Host " Thiết bị         : $Device | Output: $OutputDir"
Write-Host "======================================================================"

$CmdArgs = @(
    "run_all_experiments.py",
    "--model", $Model,
    "--tasks", $Tasks,
    "--num_images", $NumImages,
    "--seeds", $Seeds,
    "--device", $Device,
    "--batch_size", $BatchSize,
    "--cache_dir", $CacheDir,
    "--output_dir", $OutputDir,
    "--fig_dir", $FigDir
)

if ($FolderImage) { $CmdArgs += @("--folder_image", $FolderImage) }
if ($Annotations) { $CmdArgs += @("--annotations", $Annotations) }
if ($YoloModel) { $CmdArgs += @("--yolo_model", $YoloModel) }
if ($YoloNmsFreeModel) { $CmdArgs += @("--yolo_nms_free_model", $YoloNmsFreeModel) }
if ($SkipCacheGen) { $CmdArgs += @("--skip_cache_gen") }
if ($ForceRecompute) { $CmdArgs += @("--force_recompute") }
if ($SyncOnly) { $CmdArgs += @("--sync_only") }
if ($SkipPaperCompile) { $CmdArgs += @("--skip_paper_compile") }
if ($RandomStart) { $CmdArgs += @("--random_start") }
if ($QuickMode) { $CmdArgs += @("--quick_mode") }

& $PythonCmd $CmdArgs
