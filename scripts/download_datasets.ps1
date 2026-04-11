$ErrorActionPreference = 'Stop'

function Invoke-KaggleDownload {
    param(
        [Parameter(Mandatory = $true)][string]$Dataset,
        [Parameter(Mandatory = $true)][string]$OutputDir
    )

    & .venv/Scripts/kaggle.exe datasets download -d $Dataset -p $OutputDir --unzip
    if ($LASTEXITCODE -ne 0) {
        throw "Kaggle download failed for dataset: $Dataset"
    }
}

Write-Host 'Installing Kaggle API client in project venv...'
& .venv/Scripts/python.exe -m pip install kaggle

$kaggleDir = Join-Path $env:USERPROFILE '.kaggle'
$kaggleJson = Join-Path $kaggleDir 'kaggle.json'

if (-not (Test-Path $kaggleJson)) {
    $hasEnvCreds = (-not [string]::IsNullOrWhiteSpace($env:KAGGLE_USERNAME)) -and (-not [string]::IsNullOrWhiteSpace($env:KAGGLE_KEY))
    if (-not $hasEnvCreds) {
        Write-Host 'Missing Kaggle credentials.'
        Write-Host 'Use ONE of the following options:'
        Write-Host 'Option A (recommended):'
        Write-Host '1) Go to Kaggle -> Account -> Create New API Token'
        Write-Host "2) Save kaggle.json to: $kaggleJson"
        Write-Host 'Option B (temporary for this terminal):'
        Write-Host '$env:KAGGLE_USERNAME="your_kaggle_username"'
        Write-Host '$env:KAGGLE_KEY="your_kaggle_key"'
        exit 1
    }
    Write-Host 'Using Kaggle credentials from environment variables.'
}

New-Item -ItemType Directory -Force -Path 'data/raw/stl10' | Out-Null
New-Item -ItemType Directory -Force -Path 'data/raw/eurosat' | Out-Null
New-Item -ItemType Directory -Force -Path 'data/raw/nih-chest-xrays' | Out-Null
New-Item -ItemType Directory -Force -Path 'data/raw/mvtec-ad' | Out-Null

Write-Host 'Downloading STL10...'
Invoke-KaggleDownload -Dataset 'jessicali9530/stl10' -OutputDir 'data/raw/stl10'

Write-Host 'Downloading EuroSAT...'
Invoke-KaggleDownload -Dataset 'apollo2506/eurosat-dataset' -OutputDir 'data/raw/eurosat'

Write-Host 'Downloading NIH Chest X-rays...'
Invoke-KaggleDownload -Dataset 'nih-chest-xrays/data' -OutputDir 'data/raw/nih-chest-xrays'

Write-Host 'Downloading MVTec AD...'
Invoke-KaggleDownload -Dataset 'ipythonx/mvtec-ad' -OutputDir 'data/raw/mvtec-ad'

Write-Host 'Dataset download complete.'
