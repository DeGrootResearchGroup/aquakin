#!/usr/bin/env bash
#
# Print the labels a pull request carries now, one per line.
#
# The jobs of .github/workflows/ci.yml that a label changes read it here, not
# from the event: the event holds the labels as they were when the run was
# triggered, so of two labels applied together a run could see one, and fail for
# want of the other.
#
# Usage: labels=$(scripts/pr_labels.sh)
# with REPO (owner/name), PR (the number) and GH_TOKEN in the environment. Assign
# the output before searching it, so a failed request stops a `bash -e` step
# instead of reading as "no label".
set -euo pipefail

gh api "repos/$REPO/pulls/$PR" --jq '.labels[].name'
