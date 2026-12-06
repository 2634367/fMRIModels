#!/bin/bash
Remote="git@github-2634367:2634367/fMRIModels.git"
Key="$HOME/.ssh/github-wsu-m1-2634367"
ssh-add -D
git init
git config --global --unset user.name 2>/dev/null
git config --global --unset user.email 2>/dev/null
git config user.name "2634367"
git config user.email "cerbus.2@wright.edu"
ssh-add "$Key"

LastCommit=$(git log --pretty=%s 2>/dev/null | grep -E '^[0-9]+$' | sort -n | tail -1)
NextCommitNumber=$((${LastCommit:-0}+1))

git add .
if git diff --cached --quiet; then
	echo "Nothing new to commit, pushing what is already here"
elif [ -n "$1" ]; then
	git commit -m "$1"
else
	git commit -m "$NextCommitNumber"
fi

if git remote get-url origin >/dev/null 2>&1; then
	git remote set-url origin "$Remote"
else
	git remote add origin "$Remote"
fi
git push origin "$(git branch --show-current)"
