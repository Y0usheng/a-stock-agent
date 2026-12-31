param(
    [ValidateSet('cn', 'us', 'both')][string]$Market = 'cn',
    [ValidateSet('sdk', 'langgraph')][string]$Framework = 'langgraph',
    [ValidateSet('subscription', 'api')][string]$ModelAccess = 'subscription',
    [switch]$Paper,
    [switch]$Offline,
    [switch]$Mock,
    [switch]$Publish,
    [switch]$UsFocus,
    [switch]$UsPaper
)
$ErrorActionPreference = 'Stop'
if ($UsPaper -and (-not $UsFocus -or $env:ASTOCK_OFFLINE -match '^(1|true|yes)$')) { throw '美股模拟账户只接受真实订阅研究。' }
if ($Publish -and ($Market -ne 'cn' -or $Offline -or $Mock -or $env:ASTOCK_OFFLINE -match '^(1|true|yes)$')) { throw '公开发布只支持A股真实资料；不可发布离线或mock运行。' }
if ($UsFocus -and ($Market -ne 'us' -or $Paper -or $Mock -or $Offline -or $Publish -or $Framework -ne 'langgraph' -or $ModelAccess -ne 'subscription')) { throw '美股收盘研究仅支持真实资料和本机订阅，只分析。' }
if ($UsFocus -and $env:PYTHONUTF8 -eq '1') { [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false) }
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw '请先安装项目虚拟环境。' }
$runLogRoot = if ($env:ASTOCK_DATA_DIR) { Join-Path $env:ASTOCK_DATA_DIR 'run_logs' } else { Join-Path $projectRoot 'data\run_logs' }
New-Item -ItemType Directory -Path $runLogRoot -Force | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$suffix = [guid]::NewGuid().ToString('N').Substring(0, 8)
$runLogPath = Join-Path $runLogRoot "$stamp.$Market.$suffix.log"
$effectiveFramework = if ($Mock) { 'sdk' } else { $Framework }
$runArguments = @('agent/run_daily.py', '--market', $Market, '--framework', $effectiveFramework, '--model-access', $ModelAccess)
if (-not $Paper) { $runArguments += '--shadow' }
if ($UsFocus) { $runArguments += '--us-focus' }
if ($Offline) { $runArguments += '--offline' }
if ($Mock) { $runArguments += '--mock' }
Push-Location -LiteralPath $projectRoot
try {
    & $pythonPath @runArguments *> $runLogPath
    $runExitCode = $LASTEXITCODE
    $analysisExitCode = $runExitCode
    if ($UsPaper) {
        # Settle older plans even if the next research round failed after scoring.
        $paperArgs = @('-B', '-X', 'utf8', '-m', 'agent.us_paper')
        if ($analysisExitCode -ne 0) { $paperArgs += '--settle-only' }
        & $pythonPath @paperArgs >> $runLogPath 2>&1
        if ($LASTEXITCODE -ne 0) { $runExitCode = $LASTEXITCODE }
    }
    $comparisonExitCode = 0
    if ($Publish) {
        & $pythonPath scripts/refresh_trading_view.py --provider sina >> $runLogPath 2>&1
        $priceExitCode = $LASTEXITCODE
        if ($priceExitCode -ne 0) { Write-Warning '真实股价刷新失败，将保留旧缓存并在报告中标明行情日期。' }
        & $pythonPath scripts/refresh_portfolio_comparison.py >> $runLogPath 2>&1
        $comparisonExitCode = $LASTEXITCODE
        if ($comparisonExitCode -ne 0) { Write-Warning '组合基准刷新未完成；保留原记录，未重跑模型研究。' }
        $publicationDay = & $pythonPath -c "from datetime import datetime;from servers.data_quality import market_zone;print(datetime.now(market_zone('cn')).date().isoformat())"
        & $pythonPath scripts/publish_reports.py export --date $publicationDay >> $runLogPath 2>&1
        if ($LASTEXITCODE -eq 0) {
            & $pythonPath scripts/publish_reports.py publish >> $runLogPath 2>&1
        }
        $runExitCode = $LASTEXITCODE
        if ($analysisExitCode -ne 0) { $runExitCode = $analysisExitCode }
        elseif ($comparisonExitCode -ne 0 -and $runExitCode -eq 0) { $runExitCode = $comparisonExitCode }
        elseif ($priceExitCode -ne 0 -and $runExitCode -eq 0) { $runExitCode = $priceExitCode }
    }
} finally { Pop-Location }
Write-Output "运行日志: $runLogPath"
exit $runExitCode
