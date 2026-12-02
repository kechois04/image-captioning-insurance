# =============================================================================
#  setup.ps1 - Build du projet ARCoreTest
#  Executer depuis le dossier ARCoreTest\ :
#      powershell -ExecutionPolicy Bypass -File setup.ps1
# =============================================================================

$ErrorActionPreference = "Stop"
$ProgressPreference    = "SilentlyContinue"

Write-Host ""
Write-Host "=================================================" -ForegroundColor Cyan
Write-Host "   ARCore Hello World - Build automatique        " -ForegroundColor Cyan
Write-Host "=================================================" -ForegroundColor Cyan
Write-Host ""

# -- Chemins ------------------------------------------------------------------
$ProjectDir  = $PSScriptRoot
$AndroidHome = "C:\Android"
$CmdTools    = Join-Path $AndroidHome "cmdline-tools\latest"
$PlatTools   = Join-Path $AndroidHome "platform-tools"
$SdkManager  = Join-Path $AndroidHome "cmdline-tools\latest\bin\sdkmanager.bat"

# -- Correction JAVA_HOME : force jdk-25 (jdk-21 est invalide) ---------------
$Java25 = "C:\Program Files\Java\jdk-25"
if (Test-Path "$Java25\bin\java.exe") {
    $env:JAVA_HOME = $Java25
    $env:PATH = "$Java25\bin;$env:PATH"
    Write-Host "   Java 25 detecte : JAVA_HOME = $Java25" -ForegroundColor Gray
} else {
    Write-Host "Erreur : jdk-25 introuvable dans $Java25" -ForegroundColor Red
    exit 1
}

# -- Etape 1 : Android Command Line Tools (version 14742923 - juillet 2026) ---
Write-Host "[1/5] Android Command Line Tools..." -ForegroundColor Yellow

# URL mise a jour : commandlinetools-win-14742923 (format XML 4, juillet 2026)
$CmdToolsUrl = "https://dl.google.com/android/repository/commandlinetools-win-14742923_latest.zip"
$CmdToolsZip = "$env:TEMP\cmdline-tools.zip"

if (-not (Test-Path $CmdTools)) {
    Write-Host "   Telechargement (archive officielle juillet 2026)..." -ForegroundColor Gray
    Invoke-WebRequest -Uri $CmdToolsUrl -OutFile $CmdToolsZip -UseBasicParsing

    Write-Host "   Extraction..." -ForegroundColor Gray
    New-Item -ItemType Directory -Force -Path (Join-Path $AndroidHome "cmdline-tools") | Out-Null
    Expand-Archive -Path $CmdToolsZip -DestinationPath (Join-Path $AndroidHome "cmdline-tools") -Force

    # Google extrait dans un sous-dossier "cmdline-tools" -> renommer en "latest"
    $Extracted = Join-Path $AndroidHome "cmdline-tools\cmdline-tools"
    if (Test-Path $Extracted) {
        if (Test-Path $CmdTools) {
            Remove-Item $CmdTools -Recurse -Force
        }
        Rename-Item $Extracted $CmdTools
    }
    Write-Host "   OK - installes dans $CmdTools" -ForegroundColor Green
} else {
    Write-Host "   Deja present : $CmdTools" -ForegroundColor Green
}

# -- Etape 2 : Variables d'environnement --------------------------------------
Write-Host "[2/5] Variables d'environnement..." -ForegroundColor Yellow
$env:ANDROID_HOME = $AndroidHome
$env:PATH = "$CmdTools\bin;$PlatTools;$env:PATH"
Write-Host "   ANDROID_HOME = $AndroidHome" -ForegroundColor Green

# Verification que sdkmanager est bien accessible
if (-not (Test-Path $SdkManager)) {
    Write-Host "Erreur : sdkmanager.bat introuvable dans $SdkManager" -ForegroundColor Red
    Write-Host "Verifiez l'extraction des Command Line Tools." -ForegroundColor Red
    exit 1
}

Write-Host "   sdkmanager : $SdkManager" -ForegroundColor Gray
& $SdkManager --version 2>&1 | ForEach-Object { Write-Host "   version : $_" -ForegroundColor Gray }

# -- Etape 3 : Licences + SDK Android -----------------------------------------
Write-Host "[3/5] Acceptation des licences Android..." -ForegroundColor Yellow

# sdkmanager ecrit des avertissements non bloquants dans stderr :
# on bascule ErrorActionPreference en Continue pour ne pas planter.
$previousEAP = $ErrorActionPreference
try {
    $ErrorActionPreference = "Continue"

    $licenseOutput = ("y`n" * 100) |
        & $SdkManager "--sdk_root=$AndroidHome" --licenses 2>&1

    $licenseExitCode = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $previousEAP
}

$licenseOutput | ForEach-Object { Write-Host "   $_" -ForegroundColor Gray }

if ($licenseExitCode -ne 0) {
    throw "Echec de l'acceptation des licences Android. Code : $licenseExitCode"
}
Write-Host "   Licences acceptees" -ForegroundColor Green

Write-Host "[3/5] Installation des composants SDK (android-34, build-tools, adb)..." -ForegroundColor Yellow

$previousEAP = $ErrorActionPreference
try {
    $ErrorActionPreference = "Continue"

    & $SdkManager `
        "--sdk_root=$AndroidHome" `
        "platform-tools" `
        "platforms;android-34" `
        "build-tools;34.0.0" 2>&1 | ForEach-Object { Write-Host "   $_" -ForegroundColor Gray }

    $sdkExitCode = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $previousEAP
}

if ($sdkExitCode -ne 0) {
    throw "Echec de l'installation des composants Android SDK. Code : $sdkExitCode"
}
Write-Host "   SDK Android installe" -ForegroundColor Green

# -- Etape 4 : gradle-wrapper.jar ---------------------------------------------
Write-Host "[4/5] Gradle Wrapper JAR..." -ForegroundColor Yellow
$WrapperJar = "$ProjectDir\gradle\wrapper\gradle-wrapper.jar"

if (-not (Test-Path $WrapperJar)) {
    $JarUrl = "https://github.com/gradle/gradle/raw/refs/tags/v8.13.0/gradle/wrapper/gradle-wrapper.jar"
    Write-Host "   Telechargement depuis GitHub (Gradle v8.13.0)..." -ForegroundColor Gray
    Invoke-WebRequest -Uri $JarUrl -OutFile $WrapperJar -UseBasicParsing
    Write-Host "   OK - $WrapperJar" -ForegroundColor Green
} else {
    Write-Host "   Deja present" -ForegroundColor Green
}

# -- Etape 5 : Compilation APK ------------------------------------------------
Write-Host "[5/5] Compilation APK (Gradle 8.13, telecharge si absent ~130MB)..." -ForegroundColor Yellow

Set-Location $ProjectDir
& "$ProjectDir\gradlew.bat" assembleDebug

$ApkPath = "$ProjectDir\app\build\outputs\apk\debug\app-debug.apk"

if (Test-Path $ApkPath) {
    Write-Host ""
    Write-Host "=================================================" -ForegroundColor Green
    Write-Host "   BUILD REUSSI !                                " -ForegroundColor Green
    Write-Host "=================================================" -ForegroundColor Green
    Write-Host ""
    Write-Host "APK : $ApkPath" -ForegroundColor White
    Write-Host ""
    Write-Host "-- Installer sur le Galaxy S8+ (branchez le USB) --" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "1. Branchez le Galaxy S8+ en USB et acceptez le debogage USB"
    Write-Host "2. Verifiez qu'il est detecte :"
    Write-Host "   $PlatTools\adb.exe devices" -ForegroundColor Yellow
    Write-Host "3. Installez l'APK :"
    Write-Host "   $PlatTools\adb.exe install -r `"$ApkPath`"" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Dans l'app : pointez vers le sol, attendez le tracking,"
    Write-Host "puis tapez 2 points sur un plan detecte pour mesurer une distance."
} else {
    Write-Host ""
    Write-Host "BUILD ECHOUE. Copiez l'erreur ci-dessus pour diagnostiquer." -ForegroundColor Red
}
