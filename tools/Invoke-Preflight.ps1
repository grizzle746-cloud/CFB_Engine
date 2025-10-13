param(
  [string]$Date = (Get-Date -Format 'yyyy-MM-dd'),
  [string]$Proj,                 # optional explicit projections path
  [string]$Menu,                 # optional explicit menu path
  [ValidateSet('roster','naive')]
  [string]$Heuristic = 'roster',
  [int]$Support = 2,
  [double]$Share = 0.75,
  [ValidateSet('all','power5','g5')]
  [string]$Scope = 'all',
  [ValidateSet('none','player','player_stat')]
  [string]$FlipReport = 'player',
  [switch]$WarnOnly,
  [switch]$NoAutoFix,            # skip writing *_autoflip.json
  [string]$IssuesCsv             # optional explicit issues CSV path
)

$ErrorActionPreference = 'Stop'

# --- repo root detection ---
if ($PSScriptRoot) {
  $ROOT = Split-Path -Path $PSScriptRoot -Parent
} else {
  $ROOT = (Get-Location).Path
}
Set-Location $ROOT

# --- python & preflight.py ---
$Python    = (Get-Command python -ErrorAction Stop).Source
$Preflight = (Resolve-Path ".\tools\preflight.py" -ErrorAction Stop).Path

# --- resolve projections ---
if (-not $Proj) {
  $Proj = Join-Path $ROOT ("data\proj_long_cfb_{0}_MYPROJ.csv" -f $Date)
}
$PROJ = (Resolve-Path $Proj -ErrorAction Stop).Path

# --- resolve menu (try exact date, else fall back to latest any date) ---
if (-not $Menu) {
  $pattern = "menu_cfb_{0}_v9_merged_norm*.json" -f $Date
  $cand = Get-ChildItem -Path (Join-Path $ROOT "data") -Filter $pattern |
          Sort-Object LastWriteTime -Descending | Select-Object -First 1
  if (-not $cand) {
    Write-Warning "No menu files matching '$pattern'. Falling back to latest menu in data\."
    $cand = Get-ChildItem -Path (Join-Path $ROOT "data") -Filter 'menu_cfb_*_v9_merged_norm*.json' |
            Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $cand) { throw "No menu files found under $($ROOT)\data" }
  }
  $Menu = $cand.FullName
}
$MenuIn  = (Resolve-Path $Menu -ErrorAction Stop).Path

# --- outputs (idempotent autoflip name) ---
if ($MenuIn -match '_autoflip\.json$') {
  $MenuOut = $MenuIn
} else {
  $MenuOut = $MenuIn -replace '\.json$','_autoflip.json'
}
if (-not $IssuesCsv) {
  $IssuesCsv = Join-Path $ROOT ("data\preflight_issues_{0}.csv" -f $Date)
}
$issuesDir = Split-Path $IssuesCsv -Parent
if ($issuesDir -and !(Test-Path $issuesDir)) { New-Item -ItemType Directory -Path $issuesDir | Out-Null }

Write-Host "PROJ   = $PROJ"
Write-Host "MenuIn = $MenuIn"
Write-Host "MenuOut= $MenuOut"
Write-Host "Issues = $IssuesCsv"
Write-Host ""

# ---------- Pass 1: only-flips (never fail) ----------
$pass1 = @(
  $Preflight,
  '--projections', $PROJ,
  '--menu',        $MenuIn,
  '--only-flips',
  '--flip-heuristic', $Heuristic,
  '--flip-min-support', "$Support",
  '--flip-min-team-share', "$Share",
  '--flip-report', 'player_stat',
  '--scope', $Scope,
  '--warn-only'
)
if (-not $NoAutoFix) { $pass1 += @('--auto-fix-flips', $MenuOut) }
& $Python $pass1

# ---------- Choose final menu safely ----------
if ($NoAutoFix) {
  $FinalMenu = $MenuIn
} else {
  if (Test-Path $MenuOut) { $FinalMenu = $MenuOut } else {
    Write-Host "No auto-fix file created; using original menu."
    $FinalMenu = $MenuIn
  }
}

# ---------- Pass 2: full checks ----------
$emitArgs = @('--emit-issues', $IssuesCsv)
$pass2 = @(
  $Preflight,
  '--projections', $PROJ,
  '--menu',        $FinalMenu,
  '--flip-heuristic', $Heuristic,
  '--flip-min-support', "$Support",
  '--flip-min-team-share', "$Share",
  '--flip-report', $FlipReport,
  '--scope', $Scope
) + $emitArgs + ($(if ($WarnOnly) { @('--warn-only') } else { @() }))

& $Python $pass2
$code = $LASTEXITCODE
if (-not $WarnOnly -and $code -ne 0) { throw "Preflight failed (exit $code)" }

Write-Host ""
Write-Host ("OK  Auto-fixed menu: {0}" -f $FinalMenu)
if ($IssuesCsv) { Write-Host ("OK  Issues CSV:   {0}" -f $IssuesCsv) }
