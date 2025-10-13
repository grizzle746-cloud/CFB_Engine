# tools\proj_helpers.ps1 — PS 5.1 safe Normalize-Row (no ternary)

function Normalize-Row {
  param(
    [Parameter(Mandatory=$true)] [pscustomobject]$Row,
    [Parameter(Mandatory=$true)] [string]$Date,
    [string]$Source = 'MyProj'
  )

  # Load alias helpers
  if (-not (Get-Command Normalize-Team -ErrorAction SilentlyContinue)) {
    . "$PSScriptRoot\team_alias.ps1"
  }

  # Read fields (support upper/mixed headers)
  $player = if     ($Row.PSObject.Properties['PLAYER']) { $Row.PLAYER }
            elseif ($Row.PSObject.Properties['Player']) { $Row.Player } else { '' }

  $pos    = if     ($Row.PSObject.Properties['POS'])    { $Row.POS    }
            elseif ($Row.PSObject.Properties['Pos'])    { $Row.Pos    } else { '' }

  $teamIn = if     ($Row.PSObject.Properties['TEAM'])   { $Row.TEAM   }
            elseif ($Row.PSObject.Properties['Team'])   { $Row.Team   } else { '' }

  $gameIn = if     ($Row.PSObject.Properties['GAME'])   { $Row.GAME   }
            elseif ($Row.PSObject.Properties['Game'])   { $Row.Game   } else { '' }

  $oppIn  = if     ($Row.PSObject.Properties['OPP'])    { $Row.OPP    }
            elseif ($Row.PSObject.Properties['Opp'])    { $Row.Opp    } else { '' }

  $team = Normalize-Team $teamIn
  $opp  = if ($oppIn) { Normalize-Team $oppIn } else { Normalize-GameOpp $team $gameIn }

  function Parse-Num([object]$v) {
    if ($null -eq $v) { return $null }
    $s = [string]$v
    $out = 0.0
    if ([double]::TryParse($s, [ref]$out)) { return $out }
    return $null
  }

  # accept multiple possible column names from your raw sheet
  $passStr = if     ($Row.PSObject.Properties['PASSYD'])  { $Row.PASSYD }
             elseif ($Row.PSObject.Properties['PaYds'])   { $Row.PaYds }
             elseif ($Row.PSObject.Properties['PassYds']) { $Row.PassYds } else { $null }

  $rushStr = if     ($Row.PSObject.Properties['RUSHYD'])  { $Row.RUSHYD }
             elseif ($Row.PSObject.Properties['RuYds'])   { $Row.RuYds }
             elseif ($Row.PSObject.Properties['RushYds']) { $Row.RushYds } else { $null }

  $recStr  = if     ($Row.PSObject.Properties['RECYD'])   { $Row.RECYD }
             elseif ($Row.PSObject.Properties['ReYds'])   { $Row.ReYds }
             elseif ($Row.PSObject.Properties['RecYds'])  { $Row.RecYds } else { $null }

  $outRows = @()

  $p = Parse-Num $passStr
  if ($p -ne $null) {
    $outRows += [pscustomobject]@{
      player_name=$player; pos=$pos; team=$team; opponent=$opp; game_date=$Date; kickoff_et='';
      stat_name='pass_yds'; projection=$p; source=$Source
    }
  }

  $r = Parse-Num $rushStr
  if ($r -ne $null) {
    $outRows += [pscustomobject]@{
      player_name=$player; pos=$pos; team=$team; opponent=$opp; game_date=$Date; kickoff_et='';
      stat_name='rush_yds'; projection=$r; source=$Source
    }
  }

  $c = Parse-Num $recStr
  if ($c -ne $null) {
    $outRows += [pscustomobject]@{
      player_name=$player; pos=$pos; team=$team; opponent=$opp; game_date=$Date; kickoff_et='';
      stat_name='rec_yds';  projection=$c; source=$Source
    }
  }

  return $outRows
}
