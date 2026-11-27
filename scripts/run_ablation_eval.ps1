param(
  # 形态口径: residual = 只评估残差预测 (本项目生产模型, 默认);
  #           direct  = 只评估直接预测 (历史对照);
  #           both    = 两种都评估
  [ValidateSet("residual", "direct", "both")]
  [string]$Forms = "residual",
  [string[]]$Modes = @("piem_nophy", "piem_nopeak"),
  [int[]]$Horizons = @(1, 4, 16),
  [int[]]$Seeds = @(42, 43, 44)
)

$ErrorActionPreference = "Continue"
Set-Location "c:\Users\MoYu\Desktop\pv_prediction_scheduling_msc_new"
$log = "logs/ablation_eval_all.log"
"" | Out-File -FilePath $log -Encoding utf8

if ($Forms -eq "both") { $formList = @("residual", "direct") }
else { $formList = @($Forms) }

foreach ($mode in $Modes) {
  foreach ($h in $Horizons) {
    foreach ($form in $formList) {
      $res = ($form -eq "residual")
      $tag = if ($res) { "res" } else { "dir" }
      $a = @("-m", "experiments.prediction.p6_evaluate", "--horizon", "$h", "--mode", $mode,
             "--seeds") + ($Seeds | ForEach-Object { "$_" }) +
            @("--form", $form)
      $runlog = "logs/ablation_eval_${mode}_h${h}_${tag}.log"
      "=== $(Get-Date -Format 'HH:mm:ss') EVAL mode=$mode H=$h form=$form ===" |
        Out-File -FilePath $log -Append -Encoding utf8
      python @a *> $runlog
      $code = $LASTEXITCODE
      Get-Content $runlog | Out-File -FilePath $log -Append -Encoding utf8
      if ($code -ne 0) {
        "!!! FAILED EVAL mode=$mode H=$h form=$form (exit=$code)" | Out-File -FilePath $log -Append -Encoding utf8
        exit 1
      }
      "=== OK $(Get-Date -Format 'HH:mm:ss') EVAL mode=$mode H=$h form=$form ===" |
        Out-File -FilePath $log -Append -Encoding utf8
    }
  }
}
"=== ALL EVAL DONE $(Get-Date -Format 'HH:mm:ss') ===" | Out-File -FilePath $log -Append -Encoding utf8
