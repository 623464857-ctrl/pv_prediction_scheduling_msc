param(
  # 阶段: train = 训练, eval = 评估, both = 先训练再评估 (默认)
  [ValidateSet("train", "eval", "both")]
  [string]$Stage = "both",
  # 参与的模式: mse=消融臂D(两者皆去), piem=臂A, piem_nophy=臂B, piem_nopeak=臂C, piem_asym=非对称主实验
  [string[]]$Modes = @("mse", "piem", "piem_asym", "piem_nophy", "piem_nopeak"),
  [int[]]$Horizons = @(1, 4, 16),
  [string[]]$Forms = @("direct", "residual"),
  [int[]]$Seeds = @(42, 43, 44),
  # 日志前缀 (区分"权重改版后"的这一轮)
  [string]$Tag = "rerun_v2"
)

$ErrorActionPreference = "Continue"
Set-Location "c:\Users\MoYu\Desktop\pv_prediction_scheduling_msc_new"

$allLog = "logs/${Tag}_all.log"
"" | Out-File -FilePath $allLog -Encoding utf8

function Write-Log([string]$msg) {
  $msg | Out-File -FilePath $allLog -Append -Encoding utf8
}

$stages = if ($Stage -eq "both") { @("train", "eval") } else { @($Stage) }

foreach ($st in $stages) {
  $module = if ($st -eq "train") { "experiments.prediction.p5_train" } else { "experiments.prediction.p6_evaluate" }
  foreach ($mode in $Modes) {
    foreach ($h in $Horizons) {
      foreach ($form in $Forms) {
        $res = ($form -eq "residual")
        $ftag = if ($res) { "res" } else { "dir" }
        $a = @("-m", $module, "--horizon", "$h", "--mode", $mode, "--seeds") +
             ($Seeds | ForEach-Object { "$_" }) + @("--form", $form)
        $runLog = "logs/${Tag}_${st}_${mode}_h${h}_${ftag}.log"
        Write-Log "=== $(Get-Date -Format 'HH:mm:ss') $st mode=$mode H=$h form=$form ==="
        python @a *> $runLog
        $code = $LASTEXITCODE
        Get-Content $runLog | Out-File -FilePath $allLog -Append -Encoding utf8
        if ($code -ne 0) {
          Write-Log "!!! FAILED $st mode=$mode H=$h form=$form (exit=$code) -> $runLog"
          exit 1
        }
        Write-Log "=== OK $(Get-Date -Format 'HH:mm:ss') $st mode=$mode H=$h form=$form ==="
      }
    }
  }
}
Write-Log "=== ALL $Stage DONE $(Get-Date -Format 'HH:mm:ss') ==="
