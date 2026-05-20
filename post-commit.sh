#!/bin/bash
# post-commit hook for RAG auto-update
# Copy this file to .git/hooks/post-commit and make it executable

FILES=$(git diff-tree --no-commit-id --name-only --diff-filter=ACMRT -r HEAD | grep "\.md$")

if [ -n "$FILES" ]; then
  echo "Updating RAG index for changed files..."
  bun run "$(git rev-parse --show-toplevel)/rag.ts" update --path "$(git rev-parse --show-toplevel)" --files $FILES
fi
