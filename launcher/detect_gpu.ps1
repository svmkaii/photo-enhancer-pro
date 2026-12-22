# =====================================================
# detect_gpu.ps1 - Detection du GPU pour Photo Enhancer Pro
# =====================================================
# Utilise WMI/CIM pour identifier le vendor du GPU principal.
# Ecrit deux lignes sur stdout :
#   ligne 1 : vendor (nvidia / amd / intel / none)
#   ligne 2 : nom complet du GPU (lisible)
#
# Priorite : NVIDIA > AMD > Intel.
# Un PC avec NVIDIA + iGPU Intel choisira NVIDIA (CUDA dispo).
#
# Pourquoi un .ps1 separe et pas inline dans setup.bat ?
# L'escaping des `|` (pipes PowerShell ET regex) entre cmd.exe et
# PowerShell est cauchemardesque (^| n'est pas toujours interprete
# correctement selon le contexte for /f). Un fichier .ps1 dedie
# elimine entierement ce probleme.
# =====================================================

$ErrorActionPreference = 'SilentlyContinue'

# Filtre : on ignore les pseudo-adapters (Microsoft Basic Display,
# adaptateurs RDP / virtuels) qui polluent souvent la liste.
$gpus = Get-CimInstance Win32_VideoController |
    Where-Object { $_.Name -and $_.Name -notmatch 'Microsoft Basic|Remote|Virtual|Standard VGA' }

if (-not $gpus) {
    Write-Output 'none'
    Write-Output 'aucun'
    exit 0
}

$names = ($gpus | ForEach-Object { $_.Name }) -join ' '

if ($names -match 'NVIDIA|GeForce|RTX|GTX|Quadro|Tesla') {
    $vendor = 'nvidia'
    $primary = ($gpus | Where-Object { $_.Name -match 'NVIDIA|GeForce|RTX|GTX|Quadro|Tesla' } | Select-Object -First 1).Name
} elseif ($names -match 'AMD|Radeon|\bRX ') {
    $vendor = 'amd'
    $primary = ($gpus | Where-Object { $_.Name -match 'AMD|Radeon|\bRX ' } | Select-Object -First 1).Name
} elseif ($names -match 'Intel') {
    $vendor = 'intel'
    $primary = ($gpus | Where-Object { $_.Name -match 'Intel' } | Select-Object -First 1).Name
} else {
    $vendor = 'none'
    $primary = $gpus[0].Name
}

if (-not $primary) { $primary = 'inconnu' }

Write-Output $vendor
Write-Output $primary
