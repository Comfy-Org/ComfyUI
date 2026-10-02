<#
 clear_adobe_caches.ps1 - clears CONTENTS of shader/GPU caches and
 regenerable app/webview caches found in the July 30 scan.
 Folders are KEPT (contents-only wipe), so nothing chokes on a
 missing cache directory. Everything here is rebuilt automatically.

 Usage:
   .\clear_adobe_caches.ps1 -DryRun       # preview only
   .\clear_adobe_caches.ps1               # do it
   .\clear_adobe_caches.ps1 -IncludeLogs  # also clear logs
 Close all Adobe apps + Creative Cloud first.
#>
param([switch]$DryRun, [switch]$IncludeLogs)

$U  = $env:USERPROFILE
$R  = "$U\AppData\Roaming\Adobe"
$L  = "$U\AppData\Local\Adobe"
$PS = "$R\UXP\PluginsStorage"
$WV = "WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView"

function Clear-Contents {
    param([string]$Dir)
    if (-not (Test-Path -LiteralPath $Dir)) { return }
    $items = Get-ChildItem -LiteralPath $Dir -Force -ErrorAction SilentlyContinue
    if (-not $items) { return }
    $files = Get-ChildItem -LiteralPath $Dir -Recurse -Force -File `
        -ErrorAction SilentlyContinue
    $size = ($files | Measure-Object Length -Sum).Sum
    if ($DryRun) {
        "{0,10:N1} MB  would clear  {1}" -f ($size/1MB), $Dir
    } else {
        $items | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
        "{0,10:N1} MB  cleared      {1}" -f ($size/1MB), $Dir
    }
}
function Remove-Whole {
    param([string]$Dir)
    if (-not (Test-Path -LiteralPath $Dir)) { return }
    if ($DryRun) { "  would DELETE folder  $Dir" }
    else {
        Remove-Item -LiteralPath $Dir -Recurse -Force `
            -ErrorAction SilentlyContinue
        "  deleted folder  $Dir"
    }
}


Write-Host "== Shader / GPU caches ==" -ForegroundColor Cyan
Clear-Contents "$L\Acrobat\AVWebview2\DC\EBWebView\GPUPersistentCache"
Clear-Contents "$L\webview2\Creative_Cloud_Set-Up.exe\EBWebView\GPUPersistentCache"
Clear-Contents "$R\Antigravity IDE\DawnGraphiteCache"
Clear-Contents "$R\Antigravity IDE\DawnWebGPUCache"
Clear-Contents "$R\Antigravity IDE\GPUCache"
Clear-Contents "$R\Premiere Pro (Beta)\26.0\UXP\$WV\Default\DawnGraphiteCache"
Clear-Contents "$R\Premiere Pro (Beta)\26.0\UXP\$WV\Default\DawnWebGPUCache"
Clear-Contents "$R\Premiere Pro (Beta)\26.0\UXP\$WV\Default\GPUCache"
Clear-Contents "$R\Premiere Pro (Beta)\26.0\UXP\$WV\GPUPersistentCache"
Clear-Contents "$R\Premiere Pro (Beta)\26.0\UXP\$WV\GrShaderCache"
Clear-Contents "$R\Premiere Pro (Beta)\26.0\UXP\$WV\ShaderCache"
Clear-Contents "$R\Premiere Pro\26.0\UXP\Shared\EBWebView\GPUPersistentCache"
Clear-Contents "$R\Premiere Pro\26.0\UXP\$WV\Default\DawnGraphiteCache"
Clear-Contents "$R\Premiere Pro\26.0\UXP\$WV\Default\DawnWebGPUCache"
Clear-Contents "$R\Premiere Pro\26.0\UXP\$WV\Default\GPUCache"
Clear-Contents "$R\Premiere Pro\26.0\UXP\$WV\GPUPersistentCache"
Clear-Contents "$R\Premiere Pro\26.0\UXP\$WV\GrShaderCache"
Clear-Contents "$R\Premiere Pro\26.0\UXP\$WV\ShaderCache"
Clear-Contents "$PS\ILST\30\$WV\Default\DawnGraphiteCache"
Clear-Contents "$PS\ILST\30\$WV\Default\DawnWebGPUCache"
Clear-Contents "$PS\ILST\30\$WV\Default\GPUCache"
Clear-Contents "$PS\ILST\30\$WV\GPUPersistentCache"
Clear-Contents "$PS\ILST\30\$WV\GrShaderCache"
Clear-Contents "$PS\ILST\30\$WV\ShaderCache"
Clear-Contents "$PS\PHSPBETA\27\$WV\Default\DawnGraphiteCache"
Clear-Contents "$PS\PHSPBETA\27\$WV\GPUPersistentCache"
Clear-Contents "$PS\PHSP\27\$WV\Default\DawnGraphiteCache"
Clear-Contents "$PS\PHSP\27\$WV\Default\DawnWebGPUCache"
Clear-Contents "$PS\PHSP\27\$WV\Default\GPUCache"
Clear-Contents "$PS\PHSP\27\$WV\GPUPersistentCache"
Clear-Contents "$PS\PHSP\27\$WV\GrShaderCache"
Clear-Contents "$PS\PHSP\27\$WV\ShaderCache"
Clear-Contents "$L\Acrobat\AVWebview2\DC\EBWebView\Default\DawnGraphiteCache"
Clear-Contents "$L\Acrobat\AVWebview2\DC\EBWebView\Default\DawnWebGPUCache"
Clear-Contents "$L\Acrobat\AVWebview2\DC\EBWebView\Default\GPUCache"
Clear-Contents "$L\Acrobat\AVWebview2\DC\EBWebView\GrShaderCache"
Clear-Contents "$L\Acrobat\AVWebview2\DC\EBWebView\ShaderCache"
Clear-Contents "$L\webview2\Creative_Cloud_Set-Up.exe\EBWebView\Default\DawnGraphiteCache"
Clear-Contents "$L\webview2\Creative_Cloud_Set-Up.exe\EBWebView\Default\DawnWebGPUCache"
Clear-Contents "$L\webview2\Creative_Cloud_Set-Up.exe\EBWebView\Default\GPUCache"
Clear-Contents "$L\webview2\Creative_Cloud_Set-Up.exe\EBWebView\GrShaderCache"
Clear-Contents "$L\webview2\Creative_Cloud_Set-Up.exe\EBWebView\ShaderCache"

Write-Host "== WebView2 / Electron caches ==" -ForegroundColor Cyan
Clear-Contents "$L\Acrobat\AVWebview2\DC\EBWebView\Default\Cache"
Clear-Contents "$L\Acrobat\AVWebview2\DC\EBWebView\Default\Code Cache"
Clear-Contents "$L\Acrobat\AVWebview2\DC\EBWebView\Default\Service Worker\ScriptCache"
Clear-Contents "$L\Acrobat\AVWebview2\DC\EBWebView\Default\WebStorage\1\CacheStorage"
Clear-Contents "$L\webview2\Creative_Cloud_Set-Up.exe\EBWebView\Default\Cache"
Clear-Contents "$L\webview2\Creative_Cloud_Set-Up.exe\EBWebView\Default\Code Cache"
Clear-Contents "$R\Antigravity IDE\Cache"
Clear-Contents "$R\Antigravity IDE\Code Cache"
Clear-Contents "$R\Antigravity IDE\Service Worker\ScriptCache"
Clear-Contents "$R\Antigravity IDE\WebStorage\10\CacheStorage"
Clear-Contents "$R\Antigravity IDE\WebStorage\1\CacheStorage"
Clear-Contents "$R\Antigravity IDE\WebStorage\2\CacheStorage"
Clear-Contents "$R\Antigravity IDE\WebStorage\3\CacheStorage"
Clear-Contents "$R\Antigravity IDE\WebStorage\4\CacheStorage"
Clear-Contents "$R\Antigravity IDE\WebStorage\5\CacheStorage"
Clear-Contents "$R\Antigravity IDE\WebStorage\6\CacheStorage"
Clear-Contents "$R\Antigravity IDE\WebStorage\7\CacheStorage"
Clear-Contents "$R\Antigravity IDE\WebStorage\8\CacheStorage"
Clear-Contents "$R\Antigravity IDE\WebStorage\9\CacheStorage"
Clear-Contents "$R\Premiere Pro (Beta)\26.0\UXP\$WV\Default\Cache"
Clear-Contents "$R\Premiere Pro (Beta)\26.0\UXP\$WV\Default\Code Cache"
Clear-Contents "$R\Premiere Pro (Beta)\26.0\UXP\$WV\component_crx_cache"
Clear-Contents "$R\Premiere Pro (Beta)\26.0\UXP\$WV\extensions_crx_cache"
Clear-Contents "$R\Premiere Pro\26.0\UXP\Shared\EBWebView\component_crx_cache"
Clear-Contents "$R\Premiere Pro\26.0\UXP\Shared\EBWebView\extensions_crx_cache"
Clear-Contents "$R\Premiere Pro\26.0\UXP\$WV\Default\Cache"
Clear-Contents "$R\Premiere Pro\26.0\UXP\$WV\Default\Code Cache"
Clear-Contents "$R\Premiere Pro\26.0\UXP\$WV\component_crx_cache"
Clear-Contents "$R\Premiere Pro\26.0\UXP\$WV\extensions_crx_cache"
Clear-Contents "$PS\ILST\30\$WV\Default\Cache"
Clear-Contents "$PS\ILST\30\$WV\Default\Code Cache"
Clear-Contents "$PS\ILST\30\$WV\component_crx_cache"
Clear-Contents "$PS\ILST\30\$WV\extensions_crx_cache"
Clear-Contents "$PS\PHSPBETA\27\$WV\Default\Cache"
Clear-Contents "$PS\PHSPBETA\27\$WV\component_crx_cache"
Clear-Contents "$PS\PHSPBETA\27\$WV\extensions_crx_cache"
Clear-Contents "$PS\PHSP\27\$WV\Default\Cache"
Clear-Contents "$PS\PHSP\27\$WV\Default\Code Cache"
Clear-Contents "$PS\PHSP\27\$WV\component_crx_cache"
Clear-Contents "$PS\PHSP\27\$WV\extensions_crx_cache"
Clear-Contents "$L\Acrobat\AVWebview2\DC\EBWebView\component_crx_cache"
Clear-Contents "$L\Acrobat\AVWebview2\DC\EBWebView\extensions_crx_cache"
Clear-Contents "$L\webview2\Creative_Cloud_Set-Up.exe\EBWebView\component_crx_cache"

Write-Host "== App caches (thumbs, fonts, Bridge, Acrobat) ==" -ForegroundColor Cyan
Clear-Contents "$L\Acrobat\DC\ThumbCache"
Clear-Contents "$R\Acrobat\DC\JSCache"
Clear-Contents "$R\Acrobat\DC\Security\CRLCache"
Clear-Contents "$R\Adobe Photoshop (Beta)\CT Font Cache"
Clear-Contents "$R\Adobe Photoshop (Beta)\FontFeatureCache"
Clear-Contents "$R\Adobe Photoshop 2021\CT Font Cache"
Clear-Contents "$R\Adobe Photoshop 2026\CT Font Cache"
Clear-Contents "$R\Adobe Photoshop 2026\FontFeatureCache"
Clear-Contents "$R\Antigravity IDE\CachedData"
Clear-Contents "$R\Antigravity IDE\CachedExtensionVSIXs"
Clear-Contents "$R\Antigravity IDE\CachedProfilesData"
Clear-Contents "$R\Bridge 2026\CT Font Cache"
Clear-Contents "$R\Bridge\Cache"
Clear-Contents "$R\PseudoFontsCache"
Clear-Contents "$L\Acrobat\DC\Cache"
Clear-Contents "$L\Acrobat\DC\ToolsSearchCacheAcro"
Clear-Contents "$L\Acrobat\Distiller DC\Cache"

Write-Host "== Leftover renamed-out backups (deleted whole) ==" -ForegroundColor Cyan
Remove-Whole "$R\Common\Media Cache Files_old_0723_2252"
Remove-Whole "$R\CCX Welcome\discover_panel.bak_20260728_174112"

if ($IncludeLogs) {

    Write-Host "== Logs ==" -ForegroundColor Cyan
    Clear-Contents "$R\Adobe Media Encoder\Logs"
    Clear-Contents "$R\Adobe Photoshop 2026\Logs"
    Clear-Contents "$R\After Effects (Beta)\Logs"
    Clear-Contents "$R\After Effects\Logs"
    Clear-Contents "$R\Antigravity IDE\logs"
    Clear-Contents "$R\Audition (Beta)\26.0\logs"
    Clear-Contents "$R\Audition\26.0\logs"
    Clear-Contents "$R\Bridge\16.0\logs"
    Clear-Contents "$R\Bridge\Logs"
    Clear-Contents "$R\CCX Welcome\avatar\clientLogs"
    Clear-Contents "$R\CCX Welcome\data\clientLogs"
    Clear-Contents "$R\CCX Welcome\discover_panel.bak_20260728_174112\clientLogs"
    Clear-Contents "$R\CCX Welcome\discover_panel\clientLogs"
    Clear-Contents "$R\CCX Welcome\learn\clientLogs"
    Clear-Contents "$R\CCX Welcome\survey\clientLogs"
    Clear-Contents "$R\CRLogs"
    Clear-Contents "$R\CameraRaw\Logs"
    Clear-Contents "$R\ExtensibilityLibrary\Log"
    Clear-Contents "$R\Illustrator\30.5.1\logs"
    Clear-Contents "$R\Illustrator\30.6.0\logs"
    Clear-Contents "$R\LogTransport2CC\Logs"
    Clear-Contents "$R\Logs"
    Clear-Contents "$R\Premiere Pro (Beta)\Logs"
    Clear-Contents "$R\Premiere Pro\Logs"
    Clear-Contents "$R\RTTransfer\Logs"
    Clear-Contents "$R\Team Projects Local Hub\2.0\logs"
    Clear-Contents "$R\UPI\Log"
    Clear-Contents "$R\dynamiclinkmanager\25.0\logs"
    Clear-Contents "$R\dynamiclinkmanager\26.0\logs"
}

# -- DELIBERATELY NOT TOUCHED --
# 1) Illustrator DataRecovery, 1.47 GB:
#    $R\Adobe Illustrator 30 Settings\en_US\x64\DataRecovery
#    (AIDBTemp*, AIRecTemp*) = crash-recovery data, NOT cache.
#    Open Illustrator, confirm no recovery prompt, clear manually.
# 2) $R\CameraRaw\ModelZoo, 356 MB: AI models, re-download if removed.
# 3) $R\CCX Welcome learn/discover/stock: CC Home content cache.
# 4) $R\Creative Cloud Libraries\LIBS: synced content. Hands off.
# 5) $PS PluginData: plugin + neural-filter models, 150 MB.
Write-Host ""
Write-Host "Done." -ForegroundColor Green
