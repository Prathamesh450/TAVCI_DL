param(
    [string]$MarkdownPath = "research/TAVCI_Deep_Learning/phase31_benchmark_supervised/PHASE31_RESEARCH_REPORT.md",
    [string]$OutputDocx = "research/TAVCI_Deep_Learning/phase31_benchmark_supervised/TAVCI_Phase31_Benchmark_Supervised_Research_Report.docx",
    [string]$OutputPdf = "research/TAVCI_Deep_Learning/phase31_benchmark_supervised/TAVCI_Phase31_Benchmark_Supervised_Research_Report.pdf"
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Drawing
Add-Type -AssemblyName System.IO.Compression
$markdownFull = (Resolve-Path -LiteralPath $MarkdownPath).Path
$docxFull = [System.IO.Path]::GetFullPath($OutputDocx)
$pdfFull = [System.IO.Path]::GetFullPath($OutputPdf)
$phaseRoot = Split-Path -Parent $markdownFull
$htmlPath = Join-Path $env:TEMP "tavci_phase31_report_source.html"

function Convert-InlineMarkdown([string]$Text) {
    $safe = [System.Net.WebUtility]::HtmlEncode($Text)
    $safe = [regex]::Replace($safe, '\[([^\]]+)\]\(([^)]+)\)', '<a href="$2">$1</a>')
    $safe = [regex]::Replace($safe, '\*\*(.+?)\*\*', '<strong>$1</strong>')
    $safe = [regex]::Replace($safe, '`([^`]+)`', '<code>$1</code>')
    return $safe
}

function Convert-MarkdownRow([string]$Line, [bool]$Header) {
    $parts = $Line.Trim().Trim('|').Split('|')
    $cells = foreach ($part in $parts) {
        $content = Convert-InlineMarkdown $part.Trim()
        if ($Header) { "<th>$content</th>" } else { "<td>$content</td>" }
    }
    if ($Header) { return "<tr class='table-head'>" + ($cells -join '') + "</tr>" }
    return "<tr>" + ($cells -join '') + "</tr>"
}

$lines = [System.IO.File]::ReadAllLines($markdownFull, [System.Text.Encoding]::UTF8)
$html = [System.Collections.Generic.List[string]]::new()
$html.Add(@'
<!doctype html>
<html><head><meta charset="utf-8" /><style>
@page { size: A4; margin: 0.62in 0.58in 0.62in 0.58in; }
body { font-family: Aptos, Calibri, Arial, sans-serif; font-size: 9pt; line-height: 1.18; color: #1f2937; }
h1 { font-family: Aptos Display, Calibri, sans-serif; font-size: 25pt; color: #173b57; margin: 0 0 16pt 0; page-break-after: avoid; }
h2 { font-size: 15pt; color: #1e5578; margin: 19pt 0 7pt 0; page-break-after: avoid; }
h3 { font-size: 11pt; color: #245c7c; margin: 13pt 0 5pt 0; page-break-after: avoid; }
p { margin: 0 0 7pt 0; }
ul, ol { margin: 3pt 0 8pt 18pt; padding-left: 12pt; }
li { margin: 0 0 3pt 0; }
table { width: 100%; border-collapse: collapse; margin: 8pt 0 12pt 0; font-size: 7.1pt; table-layout: auto; }
th { background: #e7eff5; color: #173b57; font-weight: bold; }
th, td { border: 0.5pt solid #9db0be; padding: 3pt 3.5pt; vertical-align: top; }
tr { page-break-inside: avoid; }
code { font-family: Consolas, monospace; font-size: 8pt; color: #70451d; }
pre { font-family: Consolas, monospace; font-size: 7.5pt; background: #f2f5f7; border: 0.5pt solid #d4dce2; padding: 8pt; white-space: pre-wrap; }
a { color: #12618a; }
figure { margin: 12pt 0 16pt 0; page-break-inside: avoid; text-align: center; }
figure img { max-width: 100%; height: auto; }
figcaption { color: #526473; font-size: 8pt; margin-top: 4pt; }
</style></head><body>
'@)

$inCode = $false
$inList = $false
$i = 0
while ($i -lt $lines.Length) {
    $line = $lines[$i]
    $trimmed = $line.Trim()
    if ($trimmed.StartsWith('```')) {
        if ($inList) { $html.Add('</ul>'); $inList = $false }
        if ($inCode) { $html.Add('</pre>'); $inCode = $false } else { $html.Add('<pre>'); $inCode = $true }
        $i++; continue
    }
    if ($inCode) { $html.Add([System.Net.WebUtility]::HtmlEncode($line)); $i++; continue }
    if ([string]::IsNullOrWhiteSpace($trimmed)) {
        if ($inList) { $html.Add('</ul>'); $inList = $false }
        $i++; continue
    }
    if ($trimmed.StartsWith('|') -and $trimmed.EndsWith('|')) {
        if ($inList) { $html.Add('</ul>'); $inList = $false }
        $html.Add('<table>')
        $firstRow = $true
        while ($i -lt $lines.Length -and $lines[$i].Trim().StartsWith('|') -and $lines[$i].Trim().EndsWith('|')) {
            $row = $lines[$i].Trim()
            if ($row -match '^\|[\s:\-|]+\|$') { $i++; continue }
            $html.Add((Convert-MarkdownRow $row $firstRow))
            $firstRow = $false
            $i++
        }
        $html.Add('</table>')
        continue
    }
    if ($trimmed -match '^(#{1,3})\s+(.+)$') {
        if ($inList) { $html.Add('</ul>'); $inList = $false }
        $level = $Matches[1].Length
        $heading = Convert-InlineMarkdown $Matches[2]
        $html.Add("<h$level>$heading</h$level>")
        if ($Matches[2] -eq 'Figure and result files') {
            foreach ($figure in @(
                @{ Name='crn_ablation_comparison.png'; Caption='Held-out average precision across CRN feature ablations.' },
                @{ Name='crn_architecture.png'; Caption='CRN input, hidden layers, training procedure and intended prioritization output.' },
                @{ Name='mhal_parser_category_results.png'; Caption='Parser-derived M-HalDetect category results; small groups are descriptive only.' }
            )) {
                $imagePath = Join-Path $phaseRoot (Join-Path 'results/figures' $figure.Name)
                if (Test-Path -LiteralPath $imagePath) {
                    $uri = ([System.Uri]::new((Resolve-Path -LiteralPath $imagePath).Path)).AbsoluteUri
                    $html.Add("<figure><img src='$uri' /><figcaption>$($figure.Caption)</figcaption></figure>")
                }
            }
        }
        $i++; continue
    }
    if ($trimmed -match '^-\s+(.+)$') {
        if (-not $inList) { $html.Add('<ul>'); $inList = $true }
        $html.Add('<li>' + (Convert-InlineMarkdown $Matches[1]) + '</li>')
        $i++; continue
    }
    if ($inList) { $html.Add('</ul>'); $inList = $false }
    $html.Add('<p>' + (Convert-InlineMarkdown $trimmed) + '</p>')
    $i++
}
if ($inList) { $html.Add('</ul>') }
if ($inCode) { $html.Add('</pre>') }
$html.Add('</body></html>')
[System.IO.File]::WriteAllText($htmlPath, ($html -join "`r`n"), [System.Text.UTF8Encoding]::new($false))

$sourceHtml = [System.IO.File]::ReadAllText($htmlPath, [System.Text.Encoding]::UTF8)
$sourceHtml = $sourceHtml.Replace('<!doctype html>', '<!DOCTYPE html>')
$htmlDocument = [System.Xml.XmlDocument]::new()
$htmlDocument.XmlResolver = $null
$htmlDocument.LoadXml($sourceHtml)
$bodyNode = $htmlDocument.SelectSingleNode('/html/body')

$script:linkIds = [System.Collections.Generic.Dictionary[string,string]]::new()
$script:relationships = [System.Collections.Generic.List[string]]::new()
$script:imageCount = 0

function Escape-Xml([string]$Text) {
    if ($null -eq $Text) { return '' }
    return [System.Security.SecurityElement]::Escape($Text)
}

function Get-HyperlinkId([string]$Url) {
    if (-not $script:linkIds.ContainsKey($Url)) {
        $id = 'rIdLink' + ($script:linkIds.Count + 1)
        $script:linkIds.Add($Url, $id)
        $urlSafe = Escape-Xml $Url
        $script:relationships.Add("<Relationship Id='$id' Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink' Target='$urlSafe' TargetMode='External'/>")
    }
    return $script:linkIds[$Url]
}

function New-WordRun([string]$Text, [bool]$Bold=$false, [bool]$Code=$false, [bool]$Hyperlink=$false) {
    if ([string]::IsNullOrEmpty($Text)) { return '' }
    $properties = [System.Text.StringBuilder]::new()
    if ($Bold) { [void]$properties.Append('<w:b/>') }
    if ($Code) { [void]$properties.Append('<w:rStyle w:val="CodeChar"/>') }
    if ($Hyperlink) { [void]$properties.Append('<w:rStyle w:val="Hyperlink"/>') }
    $rPr = if ($properties.Length -gt 0) { '<w:rPr>' + $properties.ToString() + '</w:rPr>' } else { '' }
    $safe = Escape-Xml $Text
    return '<w:r>' + $rPr + '<w:t xml:space="preserve">' + $safe + '</w:t></w:r>'
}

function Convert-InlineNodes($Node, [bool]$Bold=$false, [bool]$Code=$false, [string]$Url='') {
    $result = [System.Text.StringBuilder]::new()
    if ($Node.NodeType -eq [System.Xml.XmlNodeType]::Text) {
        $hasUrl = -not [string]::IsNullOrEmpty($Url)
        $run = New-WordRun $Node.Value $Bold $Code $hasUrl
        if ($hasUrl -and $run) {
            $linkId = Get-HyperlinkId $Url
            [void]$result.Append("<w:hyperlink r:id='$linkId'>$run</w:hyperlink>")
        } else { [void]$result.Append($run) }
        return $result.ToString()
    }
    if ($Node.NodeType -eq [System.Xml.XmlNodeType]::Element) {
        $nextBold = $Bold -or $Node.LocalName -eq 'strong' -or $Node.LocalName -eq 'b'
        $nextCode = $Code -or $Node.LocalName -eq 'code'
        $nextUrl = $Url
        if ($Node.LocalName -eq 'a' -and $Node.Attributes['href']) { $nextUrl = $Node.Attributes['href'].Value }
        foreach ($child in $Node.ChildNodes) {
            [void]$result.Append((Convert-InlineNodes $child $nextBold $nextCode $nextUrl))
        }
    }
    return $result.ToString()
}

function New-WordParagraph($Node, [string]$Style='Normal', [string]$ExtraPr='') {
    $inner = [System.Text.StringBuilder]::new()
    if ($Node -is [string]) {
        [void]$inner.Append((New-WordRun $Node))
    } else {
        foreach ($child in $Node.ChildNodes) { [void]$inner.Append((Convert-InlineNodes $child)) }
    }
    $pPr = '<w:pPr><w:pStyle w:val="' + $Style + '"/>' + $ExtraPr + '</w:pPr>'
    return '<w:p>' + $pPr + $inner.ToString() + '</w:p>'
}

function New-ImageParagraph([string]$ImagePath, [string]$Name) {
    if (-not (Test-Path -LiteralPath $ImagePath)) { return '' }
    $script:imageCount++
    $relId = 'rIdImage' + $script:imageCount
    $mediaName = 'image' + $script:imageCount + '.png'
    $script:relationships.Add("<Relationship Id='$relId' Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/image' Target='media/$mediaName'/>")
    $image = [System.Drawing.Image]::FromFile($ImagePath)
    try {
        $widthIn = [Math]::Min(6.25, $image.Width / 96.0)
        $heightIn = $widthIn * $image.Height / $image.Width
        if ($heightIn -gt 5.7) { $heightIn = 5.7; $widthIn = $heightIn * $image.Width / $image.Height }
        $cx = [long][Math]::Round($widthIn * 914400)
        $cy = [long][Math]::Round($heightIn * 914400)
    } finally { $image.Dispose() }
    $safeName = Escape-Xml $Name
    return "<w:p><w:pPr><w:pStyle w:val='Figure'/><w:jc w:val='center'/></w:pPr><w:r><w:drawing><wp:inline distT='0' distB='0' distL='0' distR='0'><wp:extent cx='$cx' cy='$cy'/><wp:docPr id='$script:imageCount' name='$safeName'/><wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a='http://schemas.openxmlformats.org/drawingml/2006/main' noChangeAspect='1'/></wp:cNvGraphicFramePr><a:graphic xmlns:a='http://schemas.openxmlformats.org/drawingml/2006/main'><a:graphicData uri='http://schemas.openxmlformats.org/drawingml/2006/picture'><pic:pic xmlns:pic='http://schemas.openxmlformats.org/drawingml/2006/picture'><pic:nvPicPr><pic:cNvPr id='$script:imageCount' name='$safeName'/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed='$relId'/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x='0' y='0'/><a:ext cx='$cx' cy='$cy'/></a:xfrm><a:prstGeom prst='rect'><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>"
}

function New-WordTable($TableNode) {
    $rows = @($TableNode.SelectNodes('./tr'))
    if ($rows.Count -eq 0) { return '' }
    $columnCount = $rows[0].SelectNodes('./th|./td').Count
    if ($columnCount -eq 0) { return '' }
    $totalWidth = 9360
    $firstWidth = if ($columnCount -ge 6) { 2450 } else { [int]($totalWidth / $columnCount) }
    $otherWidth = if ($columnCount -gt 1) { [int](($totalWidth - $firstWidth) / ($columnCount - 1)) } else { $totalWidth }
    $builder = [System.Text.StringBuilder]::new()
    [void]$builder.Append("<w:tbl><w:tblPr><w:tblW w:w='$totalWidth' w:type='dxa'/><w:tblBorders><w:top w:val='single' w:sz='4' w:color='A2B3C0'/><w:left w:val='single' w:sz='4' w:color='A2B3C0'/><w:bottom w:val='single' w:sz='4' w:color='A2B3C0'/><w:right w:val='single' w:sz='4' w:color='A2B3C0'/><w:insideH w:val='single' w:sz='3' w:color='C2CDD5'/><w:insideV w:val='single' w:sz='3' w:color='C2CDD5'/></w:tblBorders><w:tblLayout w:type='fixed'/><w:tblCellMar><w:top w:w='50' w:type='dxa'/><w:left w:w='55' w:type='dxa'/><w:bottom w:w='50' w:type='dxa'/><w:right w:w='55' w:type='dxa'/></w:tblCellMar></w:tblPr><w:tblGrid>")
    for ($col=0; $col -lt $columnCount; $col++) { $w = if ($col -eq 0) { $firstWidth } else { $otherWidth }; [void]$builder.Append("<w:gridCol w:w='$w'/>") }
    [void]$builder.Append('</w:tblGrid>')
    foreach ($row in $rows) {
        $cells = @($row.SelectNodes('./th|./td'))
        $isHeader = $row.SelectSingleNode('./th') -ne $null
        if ($isHeader) { [void]$builder.Append('<w:tr><w:trPr><w:tblHeader/></w:trPr>') } else { [void]$builder.Append('<w:tr>') }
        for ($col=0; $col -lt $columnCount; $col++) {
            $w = if ($col -eq 0) { $firstWidth } else { $otherWidth }
            $fill = if ($isHeader) { "<w:shd w:val='clear' w:fill='E7EFF5'/>" } else { '' }
            $inner = [System.Text.StringBuilder]::new()
            if ($col -lt $cells.Count) { foreach ($child in $cells[$col].ChildNodes) { [void]$inner.Append((Convert-InlineNodes $child)) } }
            $style = if ($isHeader) { 'TableHeader' } else { 'TableText' }
            [void]$builder.Append("<w:tc><w:tcPr><w:tcW w:w='$w' w:type='dxa'/>$fill</w:tcPr><w:p><w:pPr><w:pStyle w:val='$style'/></w:pPr>$($inner.ToString())</w:p></w:tc>")
        }
        [void]$builder.Append('</w:tr>')
    }
    [void]$builder.Append('</w:tbl>')
    return $builder.ToString()
}

$body = [System.Text.StringBuilder]::new()
foreach ($node in $bodyNode.ChildNodes) {
    if ($node.NodeType -ne [System.Xml.XmlNodeType]::Element) { continue }
    switch ($node.LocalName) {
        'h1' { [void]$body.Append((New-WordParagraph $node 'Title')); break }
        'h2' { [void]$body.Append((New-WordParagraph $node 'Heading1')); break }
        'h3' { [void]$body.Append((New-WordParagraph $node 'Heading2')); break }
        'p' { [void]$body.Append((New-WordParagraph $node 'Normal')); break }
        'pre' {
            $codeText = $node.InnerText -split "`r?`n"
            foreach ($codeLine in $codeText) { [void]$body.Append((New-WordParagraph $codeLine 'CodeBlock')) }
            break
        }
        'ul' {
            foreach ($item in $node.SelectNodes('./li')) {
                $inner = [System.Text.StringBuilder]::new()
                [void]$inner.Append((New-WordRun '• ' $true))
                foreach ($child in $item.ChildNodes) { [void]$inner.Append((Convert-InlineNodes $child)) }
                [void]$body.Append("<w:p><w:pPr><w:pStyle w:val='ListParagraph'/></w:pPr>$($inner.ToString())</w:p>")
            }
            break
        }
        'table' { [void]$body.Append((New-WordTable $node)); break }
        'figure' {
            $imgNode = $node.SelectSingleNode('./img')
            if ($imgNode) {
                $uri = [System.Uri]$imgNode.Attributes['src'].Value
                $imgPath = $uri.LocalPath
                [void]$body.Append((New-ImageParagraph $imgPath ([System.IO.Path]::GetFileName($imgPath))))
            }
            $captionNode = $node.SelectSingleNode('./figcaption')
            if ($captionNode) { [void]$body.Append((New-WordParagraph $captionNode 'Caption')) }
            break
        }
    }
}
$sectPr = "<w:sectPr><w:pgSz w:w='11906' w:h='16838'/><w:pgMar w:top='893' w:right='835' w:bottom='893' w:left='835' w:header='425' w:footer='425' w:gutter='0'/></w:sectPr>"
$documentXml = "<?xml version='1.0' encoding='UTF-8' standalone='yes'?><w:document xmlns:w='http://schemas.openxmlformats.org/wordprocessingml/2006/main' xmlns:r='http://schemas.openxmlformats.org/officeDocument/2006/relationships' xmlns:wp='http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing' xmlns:a='http://schemas.openxmlformats.org/drawingml/2006/main'><w:body>$($body.ToString())$sectPr</w:body></w:document>"
$stylesXml = @'
<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
 <w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:pPr><w:spacing w:after="140" w:line="276" w:lineRule="auto"/></w:pPr><w:rPr><w:rFonts w:ascii="Aptos" w:hAnsi="Aptos"/><w:color w:val="1F2937"/><w:sz w:val="18"/></w:rPr></w:style>
 <w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:qFormat/><w:pPr><w:spacing w:after="280"/></w:pPr><w:rPr><w:rFonts w:ascii="Aptos Display" w:hAnsi="Aptos Display"/><w:b/><w:color w:val="000000"/><w:sz w:val="48"/></w:rPr></w:style>
 <w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:spacing w:before="360" w:after="140"/><w:outlineLvl w:val="0"/></w:pPr><w:rPr><w:rFonts w:ascii="Aptos Display" w:hAnsi="Aptos Display"/><w:b/><w:color w:val="1E5578"/><w:sz w:val="30"/></w:rPr></w:style>
 <w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:spacing w:before="260" w:after="100"/><w:outlineLvl w:val="1"/></w:pPr><w:rPr><w:rFonts w:ascii="Aptos Display" w:hAnsi="Aptos Display"/><w:b/><w:color w:val="245C7C"/><w:sz w:val="22"/></w:rPr></w:style>
 <w:style w:type="paragraph" w:styleId="ListParagraph"><w:name w:val="List Paragraph"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:after="70"/><w:ind w:left="360"/></w:pPr></w:style>
 <w:style w:type="paragraph" w:styleId="CodeBlock"><w:name w:val="Code Block"/><w:basedOn w:val="Normal"/><w:pPr><w:shd w:val="clear" w:fill="F2F5F7"/><w:spacing w:after="0"/><w:ind w:left="120"/></w:pPr><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/><w:color w:val="70451D"/><w:sz w:val="15"/></w:rPr></w:style>
 <w:style w:type="paragraph" w:styleId="TableText"><w:name w:val="Table Text"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:after="0" w:line="220" w:lineRule="auto"/></w:pPr><w:rPr><w:rFonts w:ascii="Aptos" w:hAnsi="Aptos"/><w:sz w:val="15"/></w:rPr></w:style>
 <w:style w:type="paragraph" w:styleId="TableHeader"><w:name w:val="Table Header"/><w:basedOn w:val="TableText"/><w:rPr><w:b/><w:color w:val="173B57"/></w:rPr></w:style>
 <w:style w:type="paragraph" w:styleId="Caption"><w:name w:val="Caption"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:after="200"/><w:jc w:val="center"/></w:pPr><w:rPr><w:i/><w:color w:val="526473"/><w:sz w:val="16"/></w:rPr></w:style>
 <w:style w:type="character" w:styleId="CodeChar"><w:name w:val="Code Char"/><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/><w:color w:val="70451D"/><w:sz w:val="16"/></w:rPr></w:style>
 <w:style w:type="character" w:styleId="Hyperlink"><w:name w:val="Hyperlink"/><w:rPr><w:color w:val="12618A"/><w:u w:val="single"/></w:rPr></w:style>
</w:styles>
'@
$documentRels = "<?xml version='1.0' encoding='UTF-8' standalone='yes'?><Relationships xmlns='http://schemas.openxmlformats.org/package/2006/relationships'><Relationship Id='rIdStyles' Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles' Target='styles.xml'/>$($script:relationships -join '')</Relationships>"
$rootRels = "<?xml version='1.0' encoding='UTF-8' standalone='yes'?><Relationships xmlns='http://schemas.openxmlformats.org/package/2006/relationships'><Relationship Id='rIdOffice' Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument' Target='word/document.xml'/></Relationships>"
$contentTypes = "<?xml version='1.0' encoding='UTF-8' standalone='yes'?><Types xmlns='http://schemas.openxmlformats.org/package/2006/content-types'><Default Extension='rels' ContentType='application/vnd.openxmlformats-package.relationships+xml'/><Default Extension='xml' ContentType='application/xml'/><Default Extension='png' ContentType='image/png'/><Override PartName='/word/document.xml' ContentType='application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml'/><Override PartName='/word/styles.xml' ContentType='application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml'/></Types>"

Add-Type -AssemblyName System.IO.Compression.FileSystem
if (Test-Path -LiteralPath $docxFull) { Remove-Item -LiteralPath $docxFull -Force }
$archive = [System.IO.Compression.ZipFile]::Open($docxFull, [System.IO.Compression.ZipArchiveMode]::Create)
function Add-ZipText($Archive, [string]$Name, [string]$Text) {
    $entry = $Archive.CreateEntry($Name, [System.IO.Compression.CompressionLevel]::Optimal)
    $stream = $entry.Open()
    try { $writer = [System.IO.StreamWriter]::new($stream, [System.Text.UTF8Encoding]::new($false)); $writer.Write($Text); $writer.Dispose() } finally { $stream.Dispose() }
}
function Add-ZipFile($Archive, [string]$Name, [string]$Source) {
    $entry = $Archive.CreateEntry($Name, [System.IO.Compression.CompressionLevel]::Optimal)
    $sourceStream = [System.IO.File]::OpenRead($Source)
    $targetStream = $entry.Open()
    try { $sourceStream.CopyTo($targetStream) } finally { $targetStream.Dispose(); $sourceStream.Dispose() }
}
try {
    Add-ZipText $archive '[Content_Types].xml' $contentTypes
    Add-ZipText $archive '_rels/.rels' $rootRels
    Add-ZipText $archive 'word/document.xml' $documentXml
    Add-ZipText $archive 'word/styles.xml' $stylesXml
    Add-ZipText $archive 'word/_rels/document.xml.rels' $documentRels
    for ($index=1; $index -le $script:imageCount; $index++) {
        $figureName = @('crn_ablation_comparison.png','crn_architecture.png','mhal_parser_category_results.png')[$index-1]
        Add-ZipFile $archive ('word/media/image' + $index + '.png') (Join-Path $phaseRoot (Join-Path 'results/figures' $figureName))
    }
} finally { $archive.Dispose() }

$edge = 'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
if (-not (Test-Path -LiteralPath $edge)) { throw 'Microsoft Edge headless renderer was not found; editable DOCX was created but PDF export is unavailable.' }
if (Test-Path -LiteralPath $pdfFull) { Remove-Item -LiteralPath $pdfFull -Force }
$edgeProfile = Join-Path $env:TEMP 'tavci_phase31_edge_profile'
$sourceUri = ([System.Uri]::new($htmlPath)).AbsoluteUri
$edgeArgs = @('--headless=old','--disable-gpu','--disable-gpu-rasterization','--disable-software-rasterizer','--disable-features=UseSkiaRenderer,RendererCodeIntegrity','--no-sandbox','--disable-dev-shm-usage','--no-pdf-header-footer',"--user-data-dir=`"$edgeProfile`"", "--print-to-pdf=`"$pdfFull`"", $sourceUri)
$edgeProcess = Start-Process -FilePath $edge -ArgumentList $edgeArgs -WindowStyle Hidden -Wait -PassThru
if (-not (Test-Path -LiteralPath $pdfFull) -or (Get-Item -LiteralPath $pdfFull).Length -lt 1000) { throw "Edge PDF output missing or empty (exit $($edgeProcess.ExitCode))." }
Write-Output (ConvertTo-Json -Compress @{ docx=$docxFull; pdf=$pdfFull; pages='use render_docx.py or PDF page QA'; embeddedFigures=$script:imageCount; edgeExit=$edgeProcess.ExitCode })
