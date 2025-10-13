# File: scripts/Fetch-CFBD.ps1
[CmdletBinding()]
param(
  [Parameter()] [ValidateRange(1869,9999)] [int]$Year = (Get-Date).Year,
  [Parameter()] [string]$OutDir = ".\data\cfbd",
  [Parameter()] [switch]$SkipRoster,
  [Parameter()] [switch]$EmitAliases,
  [Parameter()] [ValidateRange(0,60000)] [int]$RosterSleepMs = 120,

  # New options
  [Parameter()] [ValidateSet('regular','postseason','both')] [string]$SeasonType = 'regular',
  [Parameter()] [switch]$Overwrite,
  [Parameter()] [switch]$UseParallel,               # PS7+ only
  [Parameter()] [ValidateRange(1,64)] [int]$Parallelism = 6,
  [Parameter()] [string[]]$RosterTeams,             # filter subset of teams by school or abbr
  [Parameter()] [ValidateRange(1,10)] [int]$MaxRetries = 5,
  [Parameter()] [ValidateRange(50,10000)] [int]$RetryBaseDelayMs = 250,
  [Parameter()] [ValidateRange(5,600)] [int]$TimeoutSec = 60,
  [Parameter()] [switch]$CompressJson               # use compact JSON
)

$ErrorActionPreference = 'Stop'

# --- TLS (PS 5.1) ---
try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 } catch {}

# --- CFBD config ---
$ApiBase = 'https://api.collegefootballdata.com'
if (-not $env:CFBD_API_KEY) {
  throw "Set CFBD key first: `$env:CFBD_API_KEY = '<key>'  (or persist via [Environment]::SetEnvironmentVariable('CFBD_API_KEY','<key>','User'))"
}
$Headers = @{
  Authorization = "Bearer $($env:CFBD_API_KEY)"
  'User-Agent' = "Fetch-CFBD.ps1 (+https://github.com/you/your-repo)"
  Accept = 'application/json'
}

# --- Helpers ---
function Is-PSCore { [bool]($PSVersionTable.PSEdition -eq 'Core') }
function New-SafeFileName {
  param([Parameter(Mandatory)][string]$Name)
  $safe = ($Name -replace '[^A-Za-z0-9]+','_').Trim('_')
  if ([string]::IsNullOrWhiteSpace($safe)) { $safe = 'unnamed' }
  return $safe
}
function Test-ShouldFetch {
  param([string]$Path, [switch]$Overwrite)
  if ($Overwrite) { return $true }
  return -not (Test-Path -LiteralPath $Path)
}
function New-BackoffDelayMs { param([int]$Attempt, [int]$Base) return [int]([math]::Min(10000, $Base * [math]::Pow(2, $Attempt-1))) }
function Save-Json {
  param(
    [Parameter(Mandatory)] $Object,
    [Parameter(Mandatory)] [string]$Path,
    [switch]$Compress
  )
  $json = $Object | ConvertTo-Json -Depth 20 -Compress:$Compress.IsPresent
  $dir  = Split-Path -Parent $Path
  if (-not (Test-Path $dir)) { $null = New-Item -ItemType Directory -Force -Path $dir }
  $json | Out-File -LiteralPath $Path -Encoding utf8
}
function Write-Stage { param([string]$Msg) Write-Host ("[CFBD] {0}" -f $Msg) }

function Invoke-CFBD {
  param(
    [Parameter(Mandatory)][string]$Path,
    [hashtable]$Query,
    [int]$MaxRetries = 5,
    [int]$RetryBaseDelayMs = 250,
    [int]$TimeoutSec = 60
  )
  # Build URL safely (avoid "$uri?")
  $uri = ($ApiBase.TrimEnd('/')) + $Path
  if ($Query) {
    $pairs = foreach ($kv in $Query.GetEnumerator()) {
      '{0}={1}' -f [uri]::EscapeDataString([string]$kv.Key),
                   [uri]::EscapeDataString([string]$kv.Value)
    }
    if ($pairs.Count -gt 0) { $uri = '{0}?{1}' -f $uri, ($pairs -join '&') }
  }

  for ($attempt = 1; $attempt -le $MaxRetries; $attempt++) {
    try {
      # Why: -TimeoutSec reduces hung sockets; IRM returns deserialized JSON.
      return Invoke-RestMethod -Method GET -Uri $uri -Headers $Headers -TimeoutSec $TimeoutSec
    } catch {
      $status = $_.Exception.Response.StatusCode.value__ 2>$null
      $isTransient = ($status -eq 408 -or $status -eq 429 -or ($status -ge 500 -and $status -lt 600) -or -not $status)
      if (-not $isTransient -or $attempt -eq $MaxRetries) {
        throw "CFBD GET failed ($status): $($($_.Exception.Message) -replace "`r?`n"," ")  Uri=$uri"
      }
      $delay = New-BackoffDelayMs -Attempt $attempt -Base $RetryBaseDelayMs
      Write-Warning ("Transient error {0} on attempt {1}/{2}; retrying in {3} ms" -f $status, $attempt, $MaxRetries, $delay)
      Start-Sleep -Milliseconds $delay
    }
  }
}

function Expand-NameVariants {
  param([string]$School, [string[]]$Aliases)
  $vals = @()
  if ($School) { $vals += $School }
  if ($Aliases) { $vals += ($Aliases | Where-Object { $_ -and $_.Trim() }) }

  $set = New-Object System.Collections.Generic.HashSet[string]([StringComparer]::OrdinalIgnoreCase)
  foreach ($raw in $vals) {
    $r = [string]$raw
    if (-not $r) { continue }
    [void]$set.Add($r)
    [void]$set.Add(($r -replace "[.’'`]", ''))
    [void]$set.Add(($r -replace '\s+State$', ' St'))
    [void]$set.Add(($r -replace '\s+St$', ' State'))
    [void]$set.Add(($r -replace '^University of ', ''))
  }
  @($set.GetEnumerator())
}

# --- Ensure output dirs ---
$root = Resolve-Path . -ErrorAction SilentlyContinue
if (-not (Test-Path $OutDir)) { $null = New-Item -ItemType Directory -Path $OutDir -Force }
$yearDir = Join-Path $OutDir $Year
if (-not (Test-Path $yearDir)) { $null = New-Item -ItemType Directory -Path $yearDir -Force }

# --- Fetch Teams ---
$teamsPath = Join-Path $yearDir ("teams_{0}.json" -f $Year)
if (Test-ShouldFetch -Path $teamsPath -Overwrite:$Overwrite) {
  Write-Stage "Teams (FBS) $Year..."
  $teams = Invoke-CFBD -Path '/teams/fbs' -Query @{ year = $Year } -MaxRetries $MaxRetries -RetryBaseDelayMs $RetryBaseDelayMs -TimeoutSec $TimeoutSec
  Save-Json -Object $teams -Path $teamsPath -Compress:$CompressJson
} else {
  Write-Stage "Teams exists -> skipping (use -Overwrite to refetch)"
  $teams = Get-Content -Raw -LiteralPath $teamsPath | ConvertFrom-Json
}

# --- Fetch Schedule ---
$gamesPath = Join-Path $yearDir ("games_{0}_{1}.json" -f $SeasonType, $Year)
if (Test-ShouldFetch -Path $gamesPath -Overwrite:$Overwrite) {
  Write-Stage "Schedule ($SeasonType) $Year..."
  $gQuery = @{ year = $Year }
  if ($SeasonType -ne 'both') { $gQuery.seasonType = $SeasonType }
  $games = Invoke-CFBD -Path '/games' -Query $gQuery -MaxRetries $MaxRetries -RetryBaseDelayMs $RetryBaseDelayMs -TimeoutSec $TimeoutSec
  Save-Json -Object $games -Path $gamesPath -Compress:$CompressJson
} else {
  Write-Stage "Schedule exists -> skipping"
}

# Normalize teams to array
if ($teams -isnot [System.Collections.IEnumerable] -or $teams -is [string]) { $teams = @($teams) }

# --- Rosters (optional) ---
$rosterFiles = @()
$rosterDir = Join-Path $yearDir 'rosters'
if (-not $SkipRoster) {
  if (-not (Test-Path $rosterDir)) { $null = New-Item -ItemType Directory -Path $rosterDir -Force }

  # Optional filter
  $targetTeams = $teams
  if ($RosterTeams -and $RosterTeams.Count -gt 0) {
    $set = New-Object System.Collections.Generic.HashSet[string]([StringComparer]::OrdinalIgnoreCase)
    foreach ($x in $RosterTeams) { [void]$set.Add([string]$x) }
    $targetTeams = $teams | Where-Object {
      $abbr = [string]$_.abbreviation
      $sch  = [string]$_.school
      $set.Contains($abbr) -or $set.Contains($sch)
    }
    Write-Stage ("Roster filter: {0}/{1} teams matched" -f $targetTeams.Count, $teams.Count)
  }

  $count = @($targetTeams).Count
  $index = 0

  Write-Stage "Rosters ($Year)..."
  $script:success = 0
  $script:fail    = 0

  $work = {
    param($t, $Year, $RosterSleepMs, $Overwrite, $MaxRetries, $RetryBaseDelayMs, $TimeoutSec, $Headers, $ApiBase, $rosterDir, [switch]$CompressJson)
    function _Safe([string]$s) { ($s -replace '[^A-Za-z0-9]+','_').Trim('_') }
    function _Save($o,[string]$p,[bool]$c){ ($o|ConvertTo-Json -Depth 20 -Compress:$c) | Out-File -LiteralPath $p -Encoding utf8 }
    function _Should([string]$p,[bool]$o){ if($o){return $true}; return -not (Test-Path -LiteralPath $p) }
    function _Backoff([int]$a,[int]$b){ [int]([math]::Min(10000, $b*[math]::Pow(2,$a-1))) }
    function _Call([string]$path,[hashtable]$q,[int]$r,[int]$b,[int]$to,[hashtable]$hdrs,[string]$base){
      $u = ($base.TrimEnd('/')) + $path
      if ($q){ $pairs = foreach($kv in $q.GetEnumerator()){ '{0}={1}' -f [uri]::EscapeDataString([string]$kv.Key),[uri]::EscapeDataString([string]$kv.Value) }; if($pairs.Count){ $u = '{0}?{1}' -f $u, ($pairs -join '&') } }
      for($a=1;$a -le $r;$a++){
        try { return Invoke-RestMethod -Method GET -Uri $u -Headers $hdrs -TimeoutSec $to }
        catch { $status = $_.Exception.Response.StatusCode.value__ 2>$null; $trans = ($status -eq 408 -or $status -eq 429 -or ($status -ge 500 -and $status -lt 600) -or -not $status); if(-not $trans -or $a -eq $r){ throw }; Start-Sleep -Milliseconds (_Backoff $a $b) }
      }
    }

    $school = [string]$t.school
    $safe   = _Safe $school
    $out    = Join-Path $rosterDir ("roster_{0}_{1}.json" -f $safe, $Year)
    if (-not (_Should $out $Overwrite)) { return ,@($true,$out) }

    if ($RosterSleepMs -gt 0) { Start-Sleep -Milliseconds $RosterSleepMs }  # avoid bursts
    $r = _Call '/roster' @{ year = $Year; team = $school } $MaxRetries $RetryBaseDelayMs $TimeoutSec $Headers $ApiBase
    _Save $r $out $CompressJson
    return ,@($true,$out)
  }

  if ($UseParallel -and (Is-PSCore)) {
    $throttle = [math]::Max(1, [math]::Min($Parallelism, $count))
    $results = $targetTeams | ForEach-Object -Parallel $work -ThrottleLimit $throttle -ArgumentList $Year,$RosterSleepMs,$Overwrite,$MaxRetries,$RetryBaseDelayMs,$TimeoutSec,$Headers,$ApiBase,$rosterDir,$CompressJson
    foreach ($res in $results) {
      if ($res[0]) { $script:success++; if ($res[1]) { $rosterFiles += $res[1] } } else { $script:fail++ }
    }
  } else {
    foreach ($t in $targetTeams) {
      $index++
      Write-Progress -Activity "CFBD Rosters $Year" -Status ("{0} / {1}" -f $index,$count) -PercentComplete ([int](($index/$count)*100))
      try {
        $res = & $work $t $Year $RosterSleepMs $Overwrite $MaxRetries $RetryBaseDelayMs $TimeoutSec $Headers $ApiBase $rosterDir $CompressJson
        if ($res[0]) { $script:success++; if ($res[1]) { $rosterFiles += $res[1] } }
      } catch {
        $script:fail++
        Write-Warning ("Roster failed: {0} => {1}" -f ([string]$t.school), $_.Exception.Message)
      }
    }
    Write-Progress -Activity "CFBD Rosters $Year" -Completed
  }

  Write-Stage ("Rosters done. ok={0} fail={1}" -f $script:success, $script:fail)
}

# --- Optional: build TEAM alias CSV ---
if ($EmitAliases) {
  Write-Stage "Building team-alias CSV…"
  $rows = foreach ($t in $teams) {
    $abbr = ([string]$t.abbreviation)
    if (-not $abbr) { continue }
    $abbr = $abbr.ToUpper()

    $aliases = @()
    if ($t.PSObject.Properties.Name -contains 'alternateNames' -and $t.alternateNames) {
      $aliases += [string[]]$t.alternateNames
    } else {
      foreach ($k in 'alt_name1','alt_name2','alt_name3') {
        if ($t.PSObject.Properties.Name -contains $k) {
          $v = $t.$k
          if ($v) { $aliases += [string]$v }
        }
      }
    }

    $variants = Expand-NameVariants -School ([string]$t.school) -Aliases $aliases
    foreach ($alias in $variants) {
      [pscustomobject]@{
        alias      = [string]$alias
        canon_abbr = $abbr
        source     = 'cfbd'
        year       = $Year
      }
    }
  }

  $aliasDir = Join-Path $yearDir 'aliases'
  if (-not (Test-Path $aliasDir)) { $null = New-Item -ItemType Directory -Path $aliasDir -Force }
  $aliasCsv = Join-Path $aliasDir ("team_alias_cfbd_{0}.csv" -f $Year)
  $rows | Sort-Object alias | Export-Csv -NoTypeInformation -Encoding UTF8 $aliasCsv
}

# --- Summary ---
Write-Host ""
Write-Host ("Teams:     {0}" -f $teamsPath)
Write-Host ("Schedule:  {0}" -f $gamesPath)
if ($rosterFiles.Count) {
  Write-Host ("Rosters:   {0} file(s) in {1}" -f $rosterFiles.Count, (Split-Path $rosterFiles[0] -Parent))
}
if ($EmitAliases) {
  Write-Host ("Aliases:   {0}" -f $aliasCsv)
}
