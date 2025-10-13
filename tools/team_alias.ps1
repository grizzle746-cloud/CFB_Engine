# tools\team_alias.ps1  — PS 5.1 safe

# Canonical alias map — ONE key per line (no duplicates)
$ALIAS = @{
  # identities (keep exactly once)
  'BYU'='BYU';   'UCF'='UCF';   'UMASS'='UMASS'; 'ND'='ND'; 'PSU'='PSU'; 'NW'='NW'; 'MD'='MD'
  'FSU'='FSU';   'PITT'='PITT'; 'USC'='USC';    'MICH'='MICH'; 'SMU'='SMU'; 'STAN'='STAN'
  'KSU'='KSU';   'TCU'='TCU';   'TTU'='TTU';    'KU'='KU';   'AUB'='AUB';  'UGA'='UGA'
  'BAMA'='BAMA'; 'UCLA'='UCLA'; 'MSST'='MSST';  'TENN'='TENN'; 'ARK'='ARK'; 'MIZZ'='MIZZ'

  # common sportsbook / shorthand variants
  'TA&M'='TAMU'; 'TAMU'='TAMU'; 'A&M'='TAMU'; 'TEXAS A&M'='TAMU'

  'IL'='ILL'; 'ILL'='ILL'              # Illinois (short vs proper)

  'OSU'='OHIOST'; 'OHIOST'='OHIOST'; 'OHST'='OHIOST'; 'OHIO ST'='OHIOST'  # treat OSU as Ohio State

  'VATECH'='VT'; 'VT'='VT'             # Virginia Tech

  'WASH ST'='WSU'; 'WASHST'='WSU'; 'WSU'='WSU'; 'WASHINGTON STATE'='WSU'; 'WAZZU'='WSU'

  'UTAHST'='USU'; 'USU'='USU'          # Utah State

  'BGREEN'='BGSU'; 'BGSU'='BGSU'       # Bowling Green

  'CHARLO'='CLT'; 'CLT'='CLT'          # Charlotte

  'COLOST'='CSU'; 'CSU'='CSU'          # Colorado State

  'BALLST'='BALL'; 'BALL'='BALL'       # Ball State

  'APPST'='APP'; 'APLST'='APP'; 'APP'='APP'  # App State

  'OREG'='ORE'; 'ORE'='ORE'            # Oregon

  'OREGST'='ORST'; 'ORST'='ORST'       # Oregon State

  'MICHST'='MSU'; 'MSU'='MSU'          # Michigan State

  'GATECH'='GT'; 'GT'='GT'             # Georgia Tech

  'ARIZST'='ASU'; 'ASU'='ASU'          # Arizona State

  'NTEXAS'='UNT'; 'UNT'='UNT'          # North Texas

  'KSTATE'='KSU'                        # sportsbook variant
  'PENN ST'='PSU'; 'PENNSTATE'='PSU'
  'WISC'='WISC'                         # Wisconsin identity
  'RUT'='RUT'                           # Rutgers identity
  'MD TERPS'='MD'; 'MARYLAND'='MD'
}

function Normalize-Team([string]$t) {
  if ([string]::IsNullOrWhiteSpace($t)) { return '' }
  $k = $t.Trim().ToUpper()
  if ($ALIAS.ContainsKey($k)) { return $ALIAS[$k] }
  return $k
}

function Normalize-GameOpp([string]$playerTeam, [string]$game) {
  if ([string]::IsNullOrWhiteSpace($game)) { return '' }
  $p = $game -split '@'
  if ($p.Count -ne 2) { return '' }
  $awayTeam = Normalize-Team $p[0]
  $homeTeam = Normalize-Team $p[1]
  $pt       = Normalize-Team $playerTeam
  if ($pt -eq $homeTeam) { return $awayTeam }
  if ($pt -eq $awayTeam) { return $homeTeam }
  return $awayTeam  # fallback
}
