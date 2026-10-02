<#
 clear_adobe_caches.ps1  clears CONTENTS of every shader/GPU cache and
 regenerable app/webview cache found in the July 30 scan.
 The folders themselves are KEPT (contents-only wipe), so nothing chokes
 on a missing cache directory. Everything here is rebuilt automatically.

 Usage:
   .\clear_adobe_caches.ps1 -DryRun     # show what would be removed
   .\clear_adobe_caches.ps1             # do it
   .\clear_adobe_caches.ps1 -IncludeLogs
 Close all Adobe apps + Creative Cloud first.
#>
param([switch]$DryRun, [switch]$IncludeLogs)

function Clear-Contents {
    param([string]$Dir)
    if (-not (Test-Path -LiteralPath $Dir)) { return }
    $items = Get-ChildItem -LiteralPath $Dir -Force -ErrorAction SilentlyContinue
    if (-not $items) { return }
    $size = (Get-ChildItem -LiteralPath $Dir -Recurse -Force -File -ErrorAction SilentlyContinue | 
Measure-Object Length -Sum).Sum
    if ($DryRun) { "{0,10:N1} MB  would clear  {1}" -f ($size/1MB), $Dir }
    else {
        $items | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
        "{0,10:N1} MB  cleared      {1}" -f ($size/1MB), $Dir
    }
}
function Remove-Whole {
    param([string]$Dir)
    if (-not (Test-Path -LiteralPath $Dir)) { return }
    if ($DryRun) { "  would DELETE folder  $Dir" }
    else { Remove-Item -LiteralPath $Dir -Recurse -Force -ErrorAction SilentlyContinue; "  deleted folder  $Dir" 
}
}

Write-Host "== Shader / GPU caches ==" -ForegroundColor Cyan
Clear-Contents 'C:\Users\caleb\AppData\Local\Adobe\Acrobat\AVWebview2\DC\EBWebView\Default\DawnGraphiteCache'
Clear-Contents 'C:\Users\caleb\AppData\Local\Adobe\Acrobat\AVWebview2\DC\EBWebView\Default\DawnWebGPUCache'
Clear-Contents 'C:\Users\caleb\AppData\Local\Adobe\Acrobat\AVWebview2\DC\EBWebView\Default\GPUCache'
Clear-Contents 'C:\Users\caleb\AppData\Local\Adobe\Acrobat\AVWebview2\DC\EBWebView\GPUPersistentCache'
Clear-Contents 'C:\Users\caleb\AppData\Local\Adobe\Acrobat\AVWebview2\DC\EBWebView\GrShaderCache'
Clear-Contents 'C:\Users\caleb\AppData\Local\Adobe\Acrobat\AVWebview2\DC\EBWebView\ShaderCache'
Clear-Contents 
'C:\Users\caleb\AppData\Local\Adobe\webview2\Creative_Cloud_Set-Up.exe\EBWebView\Default\DawnGraphiteCache'
Clear-Contents 
'C:\Users\caleb\AppData\Local\Adobe\webview2\Creative_Cloud_Set-Up.exe\EBWebView\Default\DawnWebGPUCache'
Clear-Contents 
'C:\Users\caleb\AppData\Local\Adobe\webview2\Creative_Cloud_Set-Up.exe\EBWebView\Default\GPUCache'
Clear-Contents 
'C:\Users\caleb\AppData\Local\Adobe\webview2\Creative_Cloud_Set-Up.exe\EBWebView\GPUPersistentCache'
Clear-Contents 'C:\Users\caleb\AppData\Local\Adobe\webview2\Creative_Cloud_Set-Up.exe\EBWebView\GrShaderCache'
Clear-Contents 'C:\Users\caleb\AppData\Local\Adobe\webview2\Creative_Cloud_Set-Up.exe\EBWebView\ShaderCache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Antigravity IDE\DawnGraphiteCache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Antigravity IDE\DawnWebGPUCache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Antigravity IDE\GPUCache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere Pro 
(Beta)\26.0\UXP\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\DawnGraphiteCache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere Pro 
(Beta)\26.0\UXP\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\DawnWebGPUCache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere Pro 
(Beta)\26.0\UXP\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\GPUCache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere Pro 
(Beta)\26.0\UXP\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\GPUPersistentCache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere Pro 
(Beta)\26.0\UXP\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\GrShaderCache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere Pro 
(Beta)\26.0\UXP\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\ShaderCache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere Pro\26.0\UXP\Shared\EBWebView\GPUPersistentCache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere 
Pro\26.0\UXP\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\DawnGraphiteCache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere 
Pro\26.0\UXP\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\DawnWebGPUCache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere 
Pro\26.0\UXP\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\GPUCache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere 
Pro\26.0\UXP\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\GPUPersistentCache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere 
Pro\26.0\UXP\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\GrShaderCache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere 
Pro\26.0\UXP\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\ShaderCache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\ILST\30\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\DawnGraphiteCache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\ILST\30\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\DawnWebGPUCache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\ILST\30\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\GPUCache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\ILST\30\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\GPUPersistentCache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\ILST\30\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\GrShaderCache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\ILST\30\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\ShaderCache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\PHSP\27\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\DawnGraphiteCache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\PHSP\27\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\DawnWebGPUCache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\PHSP\27\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\GPUCache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\PHSP\27\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\GPUPersistentCache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\PHSP\27\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\GrShaderCache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\PHSP\27\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\ShaderCache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\PHSPBETA\27\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\DawnGraphiteCache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\PHSPBETA\27\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\GPUPersistentCache'

Write-Host "== WebView2 / Electron caches ==" -ForegroundColor Cyan
Clear-Contents 'C:\Users\caleb\AppData\Local\Adobe\Acrobat\AVWebview2\DC\EBWebView\component_crx_cache'
Clear-Contents 'C:\Users\caleb\AppData\Local\Adobe\Acrobat\AVWebview2\DC\EBWebView\Default\Cache'
Clear-Contents 'C:\Users\caleb\AppData\Local\Adobe\Acrobat\AVWebview2\DC\EBWebView\Default\Code Cache'
Clear-Contents 'C:\Users\caleb\AppData\Local\Adobe\Acrobat\AVWebview2\DC\EBWebView\Default\Service 
Worker\ScriptCache'
Clear-Contents 
'C:\Users\caleb\AppData\Local\Adobe\Acrobat\AVWebview2\DC\EBWebView\Default\WebStorage\1\CacheStorage'
Clear-Contents 'C:\Users\caleb\AppData\Local\Adobe\Acrobat\AVWebview2\DC\EBWebView\extensions_crx_cache'
Clear-Contents 
'C:\Users\caleb\AppData\Local\Adobe\webview2\Creative_Cloud_Set-Up.exe\EBWebView\component_crx_cache'
Clear-Contents 'C:\Users\caleb\AppData\Local\Adobe\webview2\Creative_Cloud_Set-Up.exe\EBWebView\Default\Cache'
Clear-Contents 'C:\Users\caleb\AppData\Local\Adobe\webview2\Creative_Cloud_Set-Up.exe\EBWebView\Default\Code 
Cache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Antigravity IDE\Cache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Antigravity IDE\Code Cache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Antigravity IDE\Service Worker\ScriptCache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Antigravity IDE\WebStorage\10\CacheStorage'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Antigravity IDE\WebStorage\1\CacheStorage'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Antigravity IDE\WebStorage\2\CacheStorage'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Antigravity IDE\WebStorage\3\CacheStorage'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Antigravity IDE\WebStorage\4\CacheStorage'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Antigravity IDE\WebStorage\5\CacheStorage'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Antigravity IDE\WebStorage\6\CacheStorage'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Antigravity IDE\WebStorage\7\CacheStorage'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Antigravity IDE\WebStorage\8\CacheStorage'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Antigravity IDE\WebStorage\9\CacheStorage'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere Pro 
(Beta)\26.0\UXP\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\component_crx_cache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere Pro 
(Beta)\26.0\UXP\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\Cache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere Pro 
(Beta)\26.0\UXP\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\Code Cache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere Pro 
(Beta)\26.0\UXP\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\extensions_crx_cache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere Pro\26.0\UXP\Shared\EBWebView\component_crx_cache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere 
Pro\26.0\UXP\Shared\EBWebView\extensions_crx_cache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere 
Pro\26.0\UXP\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\component_crx_cache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere 
Pro\26.0\UXP\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\Cache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere 
Pro\26.0\UXP\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\Code Cache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere 
Pro\26.0\UXP\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\extensions_crx_cache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\ILST\30\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\component_crx_cache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\ILST\30\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\Cache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\ILST\30\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\Code 
Cache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\ILST\30\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\extensions_crx_cache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\PHSP\27\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\component_crx_cache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\PHSP\27\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\Cache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\PHSP\27\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\Code 
Cache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\PHSP\27\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\extensions_crx_cache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\PHSPBETA\27\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\component_crx_cache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\PHSPBETA\27\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\Default\Cache'
Clear-Contents 
'C:\Users\caleb\AppData\Roaming\Adobe\UXP\PluginsStorage\PHSPBETA\27\WebView\6394876a-23a5-21ad-92e7-1416ceda9c14\1P\EBWebView\extensions_crx_cache'

Write-Host "== App caches (thumbnails, fonts, Bridge, Acrobat) ==" -ForegroundColor Cyan
Clear-Contents 'C:\Users\caleb\AppData\Local\Adobe\Acrobat\DC\Cache'
Clear-Contents 'C:\Users\caleb\AppData\Local\Adobe\Acrobat\DC\ThumbCache'
Clear-Contents 'C:\Users\caleb\AppData\Local\Adobe\Acrobat\DC\ToolsSearchCacheAcro'
Clear-Contents 'C:\Users\caleb\AppData\Local\Adobe\Acrobat\Distiller DC\Cache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Acrobat\DC\JSCache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Acrobat\DC\Security\CRLCache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Adobe Photoshop (Beta)\CT Font Cache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Adobe Photoshop (Beta)\FontFeatureCache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Adobe Photoshop 2021\CT Font Cache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Adobe Photoshop 2026\CT Font Cache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Adobe Photoshop 2026\FontFeatureCache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Antigravity IDE\CachedData'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Antigravity IDE\CachedExtensionVSIXs'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Antigravity IDE\CachedProfilesData'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Bridge 2026\CT Font Cache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Bridge\Cache'
Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\PseudoFontsCache'

Write-Host "== Leftover backup folders (deleted entirely  they are renamed-out copies) ==" -ForegroundColor Cyan
Remove-Whole 'C:\Users\caleb\AppData\Roaming\Adobe\Common\Media Cache Files_old_0723_2252'
Remove-Whole 'C:\Users\caleb\AppData\Roaming\Adobe\CCX Welcome\discover_panel.bak_20260728_174112'

if ($IncludeLogs) {
    Write-Host "== Logs ==" -ForegroundColor Cyan
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Adobe Media Encoder\Logs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Adobe Photoshop 2026\Logs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\After Effects (Beta)\Logs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\After Effects\Logs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Antigravity IDE\logs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Audition (Beta)\26.0\logs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Audition\26.0\logs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Bridge\16.0\logs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Bridge\Logs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\CameraRaw\Logs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\CCX Welcome\avatar\clientLogs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\CCX Welcome\data\clientLogs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\CCX 
Welcome\discover_panel.bak_20260728_174112\clientLogs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\CCX Welcome\discover_panel\clientLogs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\CCX Welcome\learn\clientLogs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\CCX Welcome\survey\clientLogs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\CRLogs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\dynamiclinkmanager\25.0\logs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\dynamiclinkmanager\26.0\logs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\ExtensibilityLibrary\Log'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Illustrator\30.5.1\logs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Illustrator\30.6.0\logs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Logs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\LogTransport2CC\Logs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere Pro (Beta)\Logs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Premiere Pro\Logs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\RTTransfer\Logs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\Team Projects Local Hub\2.0\logs'
    Clear-Contents 'C:\Users\caleb\AppData\Roaming\Adobe\UPI\Log'
}

#  DELIBERATELY NOT TOUCHED 
# Adobe Illustrator 30 Settings\...\DataRecovery\AIDBTemp* / AIRecTemp*  (1.47 GB)
#   -> Illustrator CRASH-RECOVERY data, not cache. Open AI once, confirm no
#      recovery prompt / all work saved, then clear it yourself if you want the 1.4 GB back.
# CameraRaw\ModelZoo (356 MB)         -> AI models; deleting forces a re-download.
# CCX Welcome\learn|discover|stock    -> CC Home content cache; harmless but re-downloads on launch.
# Creative Cloud Libraries\LIBS       -> synced library content. Hands off.
# UXP\PluginsStorage\...\PluginData   -> plugin data & neural-filter models, incl. old-photo-scratch-removal 
(150 MB).
Write-Host "`nDone." -ForegroundColor Green
