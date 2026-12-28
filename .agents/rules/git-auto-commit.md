# Automatic Git Commit Policy

After completing each implementation task:

1. Run all relevant tests.
2. Verify that tests pass.
3. Review the Git diff.
4. Stage only files belonging to the completed task.
5. Automatically commit verified changes.

Commit message convention:
- feat: for new features
- fix: for bug fixes
- test: for tests
- refactor: for refactoring

Never:
- Commit code with failing tests.
- Use git add .
- Commit API keys, secrets or model weights.
- Amend previous commits.
- Force push.
- Push without my permission.

After each commit, report the commit hash and test results.