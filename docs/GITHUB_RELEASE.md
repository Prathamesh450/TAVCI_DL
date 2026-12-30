# GitHub release preparation

The submission is a source tree. No Git repository was initialized and no remote, commit, tag, or push was created during preparation.

## Review before publishing

1. Add the final academic report and presentation under submission/.
2. Read the third-party notices and license recommendation. This folder has no top-level LICENSE.
3. Review .gitignore and run git status --ignored --short after initializing Git. Dataset rows, downloaded model weights, secrets, and local runtime output must stay out of the public repository.
4. Review the complete staged diff and confirm that each report is approved for public distribution.

## Commands to publish manually

Run these only after choosing a repository you control:

~~~powershell
Set-Location '<path-to-TAVCI_Submission>'
git init
git branch -M main
git add -A
git status --short
git diff --cached --stat
git commit -m "Prepare TAVCI academic submission"
git remote add origin https://github.com/Prathamesh450/TAVCI_DL.git
git push -u origin main
~~~

git add -A stages every nonignored release file, including requirements.txt, requirements/, assets/, pytest.ini, the application code, tests, documentation, curated research results, figures, training histories, and all 20 included custom-trained checkpoints. The root-level generated results/ directory and local third-party model files are ignored. Review the staged diff before committing. Replace the remote placeholder with the destination you control; do not force-push.

## Public release boundary

Aggregate reports, comparison tables, training histories, figures, and all 20 small custom-trained checkpoints are trackable. Per-example dataset rows stay ignored; benchmark images and large pretrained weights are not bundled. The 20 included checkpoints are at most 2.8 MB each and are not subject to GitHub's per-file size limit. Follow source dataset terms before redistributing derived records. Keep negative results and limitations visible in the README.