param([string]$Folder='提交文件')
$ErrorActionPreference='Stop'
$w=New-Object -ComObject Word.Application
$w.Visible=$false
$w.AutomationSecurity=3
$w.DisplayAlerts=0
try {
$here=(Resolve-Path $Folder).Path
$path=Join-Path $here '口算作业识别_完整报告'
$fileName=$path+'.docx'
$d=$w.Documents.OpenNoRepairDialog($fileName,$false,$true,$false,'','',$false,'','',0,0,$false,$true)
$d.Repaginate()
$d.ExportAsFixedFormat($path+'.pdf',17)
$d.ExportAsFixedFormat((Join-Path $here '口算作业识别_评分首页.pdf'),17,$false,0,3,1,1)
$d.SaveAs2($path+'.doc',0)
$d.Close(0)
} finally {$w.Quit()}
