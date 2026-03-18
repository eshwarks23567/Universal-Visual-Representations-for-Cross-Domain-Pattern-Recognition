$ErrorActionPreference = 'Stop'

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
& .venv/Scripts/python.exe -m kaggle datasets download -d jessicali9530/stl10 -p data/raw/stl10 --unzip

Write-Host 'Downloading EuroSAT...'
& .venv/Scripts/python.exe -m kaggle datasets download -d apollo2506/eurosat-dataset -p data/raw/eurosat --unzip

Write-Host 'Downloading NIH Chest X-rays...'
& .venv/Scripts/python.exe -m kaggle datasets download -d nih-chest-xrays/data -p data/raw/nih-chest-xrays --unzip

Write-Host 'Downloading MVTec AD...'
& .venv/Scripts/python.exe -m kaggle datasets download -d ipythonx/mvtec-ad -p data/raw/mvtec-ad --unzip

Write-Host 'Dataset download complete.'
