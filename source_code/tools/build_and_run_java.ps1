param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CliArgs
)

$ErrorActionPreference = "Stop"
$SourceCodeDir = Split-Path -Parent $PSScriptRoot
$JavaDir = Join-Path $SourceCodeDir "Source\java"
$BuildDir = Join-Path $env:TEMP "pprim_javase25_bin"

New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

Write-Host "[1/2] Bien dich ma nguon Java SE 25 vao thu muc tam: $BuildDir"
$javaFiles = Get-ChildItem -Path (Join-Path $JavaDir "src") -Filter "*.java" | ForEach-Object { $_.FullName }
& javac -encoding UTF-8 -d $BuildDir $javaFiles
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[2/2] Chay CliApplication voi tham so: $($CliArgs -join ' ')"
Push-Location $JavaDir
try {
    if ($CliArgs.Count -eq 0) {
        & java -Xmx4g -cp $BuildDir CliApplication
    } else {
        & java -Xmx4g -cp $BuildDir CliApplication @CliArgs
    }
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
