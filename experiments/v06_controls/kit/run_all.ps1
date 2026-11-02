# Runs the whole Phase 5 experiment in the order of README_RUN.md (Parts Q, E, D, L).
# Start it in its own PowerShell window from the kit folder, giving the folder of the OLD (Phase 4, v05) kit:
#   powershell -NoExit -ExecutionPolicy Bypass -File .\run_all.ps1 -OldKit "C:\v05_kit"
# If the old kit folder is gone, leave out -OldKit; the corpus is then downloaded again (a few GB).
# Safe to stop and start again: finished work is skipped. Models already present are never pulled again.
param([string]$OldKit = "")

$ErrorActionPreference = "Continue"   # native tools may write progress to stderr; exit codes are checked instead
Set-Location -Path $PSScriptRoot

function Step($label, [string[]]$cmd) {
    Write-Host ""
    Write-Host "=== $label ===" -ForegroundColor Cyan
    & $cmd[0] $cmd[1..($cmd.Length - 1)]
    if ($LASTEXITCODE -ne 0) {
        Write-Host "STOPPED at: $label (exit code $LASTEXITCODE). Send a screenshot and results\log.txt to the author." -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

function EnsureModel($tag) {
    $have = (& ollama list) -join "`n"
    if ($have -notmatch [regex]::Escape($tag)) {
        Step "download $tag" @("ollama", "pull", $tag)
    } else {
        Write-Host "model $tag already present (not pulled again)"
    }
}

function RunPart($name, $runs) {
    foreach ($r in $runs) { EnsureModel $r[0] }
    foreach ($r in $runs) { Step "run $($r[0]) --plan $($r[1])" @("python", "v06.py", "run", $r[0], "--plan", $r[1]) }
    Step "pack (after Part $name)" @("python", "v06.py", "pack")
    Write-Host "PART $name FINISHED. You can send the newest v06_results_*.zip to the author now; the next part starts." -ForegroundColor Green
}

Step "check" @("python", "v06.py", "check")
if (-not (Test-Path "prompts\prompts_hp.ok")) {
    if ($OldKit -ne "") { Step "prepare (reuse Phase 4 passages)" @("python", "v06.py", "prepare", "--from-v05", $OldKit) }
    else { Step "prepare (download)" @("python", "v06.py", "prepare") }
}

RunPart "Q" @(@("qwen3:1.7b-fp16", "hiprec"), @("qwen3:8b-q8_0", "hiprec"), @("qwen3:4b-q8_0", "hiprec"))
RunPart "E" @(@("qwen3:1.7b-q4_K_M", "comp"), @("qwen3:4b-q4_K_M", "comp"), @("qwen3:8b-q4_K_M", "comp"),
              @("gemma3:1b-it-q4_K_M", "comp"), @("gemma3:4b-it-q4_K_M", "comp"))
RunPart "D" @(@("qwen3:1.7b-q4_K_M", "abst"), @("qwen3:8b-q4_K_M", "abst"))
RunPart "L" @(@("qwen3:14b-q4_K_M", "largefull"), @("gemma3:12b-it-q4_K_M", "largefull"))
Write-Host "ALL FINISHED. Send the newest v06_results_*.zip to the author." -ForegroundColor Green
