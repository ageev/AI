# Publish-RuleRemovalRequest.ps1 - order ONE access-rule removal request for ONE site.
#
# Worked example of a thin, opinionated wrapper over New-SnowCatalogRequest.ps1. It fills the
# variables of one catalog item with values that were proven to work on one instance. The variable
# names and the non-obvious constants (type / domain / category / u_category / the template
# variable) were read back off an earlier RITM, not guessed - see SERVICENOW.md section 9.
# Replace every <placeholder> with the values of your own catalog item before use.
#
# One request per site. Never bundle two sites: one rule that is still in use at one site gets
# the whole change rejected.
#
# WRITING RULES for the request text:
#   - first person singular: "I replaced", "I checked" - NEVER "we".
#   - ASD-STE100: short active sentences, one idea per sentence, no contractions.
#   - keep the numbered instructions stable. The fulfilment team reads many of these requests,
#     and a familiar text gets handled faster. Do not reword them without the owner's go.
#
# DRY RUN BY DEFAULT. Requires the user's explicit go in the current conversation before -Submit
# (SERVICENOW.md section 9).
#
#   .\Publish-RuleRemovalRequest.ps1 -ShortDescription '...' -Body '...' -Approver '...' `
#       -AttachmentPath '...xls' [-Submit]

[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$ShortDescription,
    [Parameter(Mandatory)][string]$Body,          # everything between the greeting and item 1
    [string]$Approver,
    [Parameter(Mandatory)][string]$AttachmentPath,
    [string]$ItemSysId = '<catalog-item-sys-id>',
    # A clean-up of rules that are already disabled needs no approver.
    # Drops item 1 and numbers the other items from 1.
    [switch]$NoApproval,
    [switch]$Submit
)

$ErrorActionPreference = 'Stop'
if (-not $NoApproval -and -not $Approver) { throw "REFUSED: -Approver is required (or -NoApproval for a clean-up of disabled rules)" }

$steps = @(
    'please check that each item in the attached list is still in scope before the implementation.',
    'if an item is still in use, remove it from scope, inform me, and continue with the other items.',
    'please implement during the agreed maintenance window at the impacted site.',
    'before you start, please tell me and the site approver the planned implementation steps.',
    'after the implementation, please update this ticket with the result for each item.'
)
if ($NoApproval) {
    $items = (0..4 | ForEach-Object { "$($_ + 1). $($steps[$_])" }) -join "`n"
} else {
    $items = "1. add the site approver for approval: $Approver`n`n" + ((0..4 | ForEach-Object { "$($_ + 2). $($steps[$_])" }) -join "`n")
}

$description = @"
Hi,

$Body

$items

Regards,
<user>
"@

# Guard: the first-person rule is easy to regress, so fail loudly rather than ship "we".
$hits = [regex]::Matches($description, '(?i)\b(we|our|us)\b') | ForEach-Object { $_.Value }
if ($hits) { throw "REFUSED: first-person plural found in the description ($($hits -join ', ')). The standing rule is 'I', never 'we'." }

$vars = @{
    requestor                = '<user-sys-id>'
    type                     = '<sys-id>'
    domain                   = '<domain>'
    category                 = 'Provide'
    u_category               = 'Request'
    '<template-variable>'    = '<template-name>'
    justifications           = '<justification>'
    what_benefits_will_the_business_see_from_implementing_this_change = '<expected-benefit>'
    what_impact_could_result_from_not_implementing_this_change        = '<impact-if-not-done>'
    short_description        = $ShortDescription
    description              = $description
}

$a = @{ ItemSysId = $ItemSysId; Variables = $vars; AttachmentPath = $AttachmentPath }
if ($Submit) { $a['Submit'] = $true }
& (Join-Path $PSScriptRoot 'New-SnowCatalogRequest.ps1') @a
